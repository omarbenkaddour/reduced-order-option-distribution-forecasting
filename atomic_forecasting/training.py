"""Training for atomic option-distribution forecasting."""
from __future__ import annotations
import numpy as np
from .config import DT
from .metrics import _rmse, call_curve, project_calendar_l2
from .models import Adam, add_params_, certify_mode_b_state, clip_block_, decode_loss, init_params, kernel_chain_backward, kernel_chain_forward, model_forecast, step_backward, step_forward, zeros_like_params


def pretrain_mode_b_kernel(
    params,
    train_paths,
    cfg,
    rng,
    verbose=True,
):
    if cfg.kernel_pretrain_epochs <= 0:
        return params

    L = len(cfg.taus)
    tau_years = np.asarray(cfg.taus, dtype=float) * DT
    kappa = train_paths[0]["kappa"]

    XI = np.stack([p["xi_tgt"] for p in train_paths])
    W = np.stack([p["w_tgt"] for p in train_paths])
    M = np.stack([p["m_tgt"] for p in train_paths])
    C = np.stack([p["c_tgt"] for p in train_paths])

    m_sc_LP, c_sc_LR = _loss_scales(train_paths, cfg)

    n_paths, T = XI.shape[:2]
    opt = Adam(cfg.kernel_pretrain_lr)

    for epoch in range(cfg.kernel_pretrain_epochs):
        pi = rng.integers(
            0, n_paths, size=cfg.mb_pairs
        )
        ti = rng.integers(
            0, T, size=cfg.mb_pairs
        )

        xi1 = XI[pi, ti, 0]
        w1 = W[pi, ti, 0]

        xi_all, w_all, caches = kernel_chain_forward(
            xi1,
            w1,
            tau_years,
            params["pk"],
            cfg,
        )

        # Only generated maturities 2,...,L enter pretraining.
        XI_hat = np.stack(xi_all[1:], axis=1)
        W_hat = np.stack(w_all[1:], axis=1)

        m_t = M[pi, ti, 1:].reshape(
            -1, cfg.P
        )
        c_t = C[pi, ti, 1:].reshape(
            -1, cfg.n_strikes
        )

        m_sc = np.tile(
            m_sc_LP[1:],
            (cfg.mb_pairs, 1),
        )
        c_sc = np.tile(
            c_sc_LR[1:],
            (cfg.mb_pairs, 1),
        )

        loss, _, _, d_xi, d_w = decode_loss(
            XI_hat.reshape(-1, cfg.J),
            W_hat.reshape(-1, cfg.J),
            m_t,
            c_t,
            m_sc,
            c_sc,
            kappa,
            cfg.lam_m,
            cfg.lam_c,
        )

        d_xi = d_xi.reshape(
            cfg.mb_pairs, L - 1, cfg.J
        )
        d_w = d_w.reshape(
            cfg.mb_pairs, L - 1, cfg.J
        )

        d_xi_list = [
            np.zeros((cfg.mb_pairs, cfg.J))
        ] + [
            d_xi[:, l]
            for l in range(L - 1)
        ]

        d_w_list = [
            np.zeros((cfg.mb_pairs, cfg.J))
        ] + [
            d_w[:, l]
            for l in range(L - 1)
        ]

        _, _, gk = kernel_chain_backward(
            caches,
            d_xi_list,
            d_w_list,
            params["pk"],
        )

        clip_block_(gk, cfg.clip)
        opt.bump()

        for key in params["pk"]:
            params["pk"][key] = opt.step(
                f"pk/{key}",
                params["pk"][key],
                gk[key],
            )

        if verbose and (
            epoch == 0
            or (epoch + 1) % 250 == 0
        ):
            print(
                f"  kernel pretrain {epoch + 1:5d} "
                f"loss={loss:.4e}"
            )

    return params



def _loss_scales(train_paths, cfg):
    M = np.concatenate([p["m_tgt"] for p in train_paths], axis=0)
    C = np.concatenate([p["c_tgt"] for p in train_paths], axis=0)
    m_sc = np.maximum(np.maximum(M.std(0), 0.05 * np.abs(M).mean(0)), 1e-8)
    c_sc = np.maximum(np.maximum(C.std(0), 0.05 * np.abs(C).mean(0)), 1e-8)
    return m_sc, c_sc                                     # (L,P), (L,R)



def _rollout_losses_A(xi, eta, tau_feat, params, tgt, m_sc, c_sc, kappa,
                      cfg, k):
    """k-step teacher-target unroll, mode A; returns loss and grads."""
    B, L, J = xi.shape
    caches, dxis, dws = [], [], []
    tot = Lm_tot = Lc_tot = 0.0
    for s in range(k):
        xi, eta, w, cache = step_forward(xi, eta, tau_feat,
                                         params["pg"], params["ph"])
        m_t, c_t = tgt[s]
        Ls_, Lm, Lc, d_xi, d_w = decode_loss(
            xi.reshape(B * L, J), w.reshape(B * L, J), m_t, c_t,
            m_sc, c_sc, kappa, cfg.lam_m / k, cfg.lam_c / k)
        tot += Ls_; Lm_tot += Lm / k; Lc_tot += Lc / k
        caches.append(cache)
        dxis.append(d_xi.reshape(B, L, J))
        dws.append(d_w.reshape(B, L, J))
    g_acc = zeros_like_params(params["pg"])
    h_acc = zeros_like_params(params["ph"])
    cdx = np.zeros((B, L, J)); cde = np.zeros((B, L, J))
    for s in reversed(range(k)):
        cdx, cde, gg, gh = step_backward(caches[s], cdx + dxis[s], cde,
                                         dws[s], params["pg"], params["ph"])
        add_params_(g_acc, gg); add_params_(h_acc, gh)
    return tot, Lm_tot, Lc_tot, dict(pg=g_acc, ph=h_acc)



def _rollout_losses_B(xi1, eta1, tau_years, params, tgt, m_sc, c_sc, kappa,
                      cfg, k):
    """k-step unroll, mode B: slice 1 evolves; slices 2..L via kernels."""
    B, _, J = xi1.shape
    L = len(tau_years)
    tau1 = np.array([tau_years[0]])
    step_caches, chain_caches = [], []
    dec = []                                              # per step grads
    tot = Lm_tot = Lc_tot = 0.0
    xi, eta = xi1, eta1
    for s in range(k):
        xi, eta, w1, sc = step_forward(xi, eta, tau1,
                                       params["pg"], params["ph"])
        xi_all, w_all, cc = kernel_chain_forward(
            xi[:, 0], w1[:, 0], tau_years, params["pk"], cfg)
        XI = np.stack(xi_all, axis=1)                     # (B, L, J)
        W = np.stack(w_all, axis=1)
        m_t, c_t = tgt[s]
        Ls_, Lm, Lc, d_xi, d_w = decode_loss(
            XI.reshape(B * L, J), W.reshape(B * L, J), m_t, c_t,
            m_sc, c_sc, kappa, cfg.lam_m / k, cfg.lam_c / k)
        tot += Ls_; Lm_tot += Lm / k; Lc_tot += Lc / k
        step_caches.append(sc); chain_caches.append(cc)
        dec.append((d_xi.reshape(B, L, J), d_w.reshape(B, L, J)))
    g_acc = zeros_like_params(params["pg"])
    h_acc = zeros_like_params(params["ph"])
    k_acc = zeros_like_params(params["pk"])
    cdx = np.zeros((B, 1, J)); cde = np.zeros((B, 1, J))
    for s in reversed(range(k)):
        d_xi, d_w = dec[s]
        dx0, dw0, gk = kernel_chain_backward(
            chain_caches[s], [d_xi[:, l] for l in range(L)],
            [d_w[:, l] for l in range(L)], params["pk"])
        add_params_(k_acc, gk)
        cdx2, cde2, gg, gh = step_backward(
            step_caches[s], cdx + dx0[:, None, :], cde, dw0[:, None, :],
            params["pg"], params["ph"])
        add_params_(g_acc, gg); add_params_(h_acc, gh)
        cdx, cde = cdx2, cde2
    return tot, Lm_tot, Lc_tot, dict(pg=g_acc, ph=h_acc, pk=k_acc)



def train_panel(
    train_paths,
    val_paths,
    cfg,
    rng,
    mode="A",
    verbose=True,
):
    import copy

    # ---------------------------------------------------------
    # Basic setup
    # ---------------------------------------------------------

    if mode not in ("A", "B"):
        raise ValueError(
            f"mode must be 'A' or 'B', received {mode!r}"
        )

    if len(train_paths) == 0:
        raise ValueError("train_paths cannot be empty.")

    if len(cfg.curriculum_k) != len(cfg.curriculum_frac):
        raise ValueError(
            "curriculum_k and curriculum_frac must have equal length."
        )

    frac_sum = float(np.sum(cfg.curriculum_frac))

    if not np.isclose(frac_sum, 1.0):
        raise ValueError(
            f"curriculum_frac must sum to 1; got {frac_sum:.6f}."
        )

    L = len(cfg.taus)
    tau_years = np.asarray(
        cfg.taus,
        dtype=float,
    ) * DT

    kappa = train_paths[0]["kappa"]

    m_sc_LP, c_sc_LR = _loss_scales(
        train_paths,
        cfg,
    )

    # ---------------------------------------------------------
    # Initialize model exactly once
    # ---------------------------------------------------------

    params = init_params(
        cfg,
        rng,
        mode,
    )

    # ---------------------------------------------------------
    # Mode B architecture-specific stabilization
    # ---------------------------------------------------------

    if mode == "B":
        if verbose:
            print(
                f"pretraining Mode B maturity kernel for "
                f"{cfg.kernel_pretrain_epochs} epochs ..."
            )

        params = pretrain_mode_b_kernel(
            params=params,
            train_paths=train_paths,
            cfg=cfg,
            rng=rng,
            verbose=verbose,
        )

    # The joint-training Adam state starts from zero for both modes.
    # Mode B does not retain its pretraining optimizer moments.
    opts = {
        key: Adam(cfg.lr)
        for key in params
    }

    # ---------------------------------------------------------
    # Scheduled sampling and curriculum boundaries
    # ---------------------------------------------------------

    e0 = int(
        cfg.ss_start_frac * cfg.n_epochs
    )

    e1 = max(
        e0 + 1,
        int(cfg.ss_end_frac * cfg.n_epochs),
    )

    curriculum_frac = np.asarray(
        cfg.curriculum_frac,
        dtype=float,
    )

    bounds = np.cumsum(
        curriculum_frac * cfg.n_epochs
    )

    # Beginning of the final curriculum phase.
    # Example:
    # fractions=(.15,.20,.25,.40) -> final phase begins at epoch 2400.
    final_phase_start = int(
        np.sum(curriculum_frac[:-1])
        * cfg.n_epochs
    )

    # Validation cannot begin before the model has entered the final
    # curriculum phase.
    val_start_epoch = max(
        final_phase_start + cfg.val_every,
        int(cfg.val_start_frac * cfg.n_epochs),
    )

    # ---------------------------------------------------------
    # Stack complete training paths
    # ---------------------------------------------------------

    XI = np.stack([
        path["xi_tgt"]
        for path in train_paths
    ])

    ET = np.log(
        np.maximum(
            np.stack([
                path["w_tgt"]
                for path in train_paths
            ]),
            1e-300,
        )
    )

    M = np.stack([
        path["m_tgt"]
        for path in train_paths
    ])

    C = np.stack([
        path["c_tgt"]
        for path in train_paths
    ])

    Np, T = XI.shape[:2]

    max_train_horizon = max(
        cfg.curriculum_k
    )

    if T <= max_train_horizon + 1:
        raise ValueError(
            f"T_days={T} is too short for maximum curriculum "
            f"horizon {max_train_horizon}."
        )

    # ---------------------------------------------------------
    # Checkpoint state
    # ---------------------------------------------------------

    best_params = None
    best_score = np.inf
    best_epoch = None
    bad_checks = 0

    epoch_number = 0

    # ---------------------------------------------------------
    # Joint training
    # ---------------------------------------------------------

    for epoch in range(cfg.n_epochs):
        epoch_number = epoch + 1

        # Robust against floating-point boundary effects.
        curriculum_index = int(
            np.searchsorted(
                bounds,
                epoch,
                side="right",
            )
        )

        curriculum_index = min(
            curriculum_index,
            len(cfg.curriculum_k) - 1,
        )

        k = int(
            cfg.curriculum_k[curriculum_index]
        )

        # -----------------------------------------------------
        # Learning-rate schedule
        # -----------------------------------------------------

        if cfg.cosine_lr:
            lr = max(
                cfg.lr
                * 0.5
                * (
                    1.0
                    + np.cos(
                        np.pi
                        * epoch
                        / cfg.n_epochs
                    )
                ),
                0.02 * cfg.lr,
            )

            for optimizer in opts.values():
                optimizer.lr = lr

        # -----------------------------------------------------
        # Scheduled-sampling probability
        # -----------------------------------------------------

        p_ss = cfg.ss_max * float(
            np.clip(
                (epoch - e0) / (e1 - e0),
                0.0,
                1.0,
            )
        )

        # -----------------------------------------------------
        # Sample path/time minibatch
        # -----------------------------------------------------

        pi = rng.integers(
            0,
            Np,
            size=cfg.mb_pairs,
        )

        ti = rng.integers(
            1,
            T - k,
            size=cfg.mb_pairs,
        )

        Ls = L if mode == "A" else 1

        xi0 = XI[
            pi,
            ti,
            :Ls,
        ].copy()

        eta0 = ET[
            pi,
            ti,
            :Ls,
        ].copy()

        # -----------------------------------------------------
        # Detached scheduled-sampling start state
        # -----------------------------------------------------

        if p_ss > 0.0:
            mask = (
                rng.uniform(size=cfg.mb_pairs)
                < p_ss
            )

            if mask.any():
                xp = XI[
                    pi[mask],
                    ti[mask] - 1,
                    :Ls,
                ]

                ep = ET[
                    pi[mask],
                    ti[mask] - 1,
                    :Ls,
                ]

                tau_f = (
                    tau_years
                    if mode == "A"
                    else tau_years[:1]
                )

                xs, es, _, _ = step_forward(
                    xp,
                    ep,
                    tau_f,
                    params["pg"],
                    params["ph"],
                )

                # Deliberately detached: manual NumPy arrays carry no
                # gradient graph into this initial-state generation.
                xi0[mask] = xs
                eta0[mask] = es

        # -----------------------------------------------------
        # Construct all k future targets
        # -----------------------------------------------------

        tgt = []

        for s in range(k):
            target_day = ti + s + 1

            m_t = M[
                pi,
                target_day,
            ].reshape(
                -1,
                cfg.P,
            )

            c_t = C[
                pi,
                target_day,
            ].reshape(
                -1,
                cfg.n_strikes,
            )

            tgt.append(
                (m_t, c_t)
            )

        # Both modes decode all L maturities in the loss.
        m_sc = np.tile(
            m_sc_LP,
            (cfg.mb_pairs, 1),
        )

        c_sc = np.tile(
            c_sc_LR,
            (cfg.mb_pairs, 1),
        )

        # -----------------------------------------------------
        # Forward and backward rollout
        # -----------------------------------------------------

        if mode == "A":
            tot, Lm, Lc, grads = _rollout_losses_A(
                xi=xi0,
                eta=eta0,
                tau_feat=tau_years,
                params=params,
                tgt=tgt,
                m_sc=m_sc,
                c_sc=c_sc,
                kappa=kappa,
                cfg=cfg,
                k=k,
            )

        else:
            tot, Lm, Lc, grads = _rollout_losses_B(
                xi1=xi0,
                eta1=eta0,
                tau_years=tau_years,
                params=params,
                tgt=tgt,
                m_sc=m_sc,
                c_sc=c_sc,
                kappa=kappa,
                cfg=cfg,
                k=k,
            )

        if not np.isfinite(tot):
            raise FloatingPointError(
                f"Nonfinite training loss at epoch {epoch_number}: "
                f"{tot}"
            )

        # -----------------------------------------------------
        # Gradient clipping and Adam update
        # -----------------------------------------------------

        for block_name in params:
            clip_block_(
                grads[block_name],
                cfg.clip,
            )

            opts[block_name].bump()

            for param_name in params[block_name]:
                params[block_name][param_name] = (
                    opts[block_name].step(
                        f"{block_name}/{param_name}",
                        params[block_name][param_name],
                        grads[block_name][param_name],
                    )
                )

        # -----------------------------------------------------
        # Training log
        # -----------------------------------------------------

        if verbose and (
            epoch == 0
            or epoch_number % cfg.log_every == 0
        ):
            current_lr = opts["pg"].lr

            print(
                f"  ep {epoch_number:5d}  "
                f"k={k:2d}  "
                f"loss {tot:.4e}  "
                f"L_mom {Lm:.4e}  "
                f"L_price {Lc:.4e}  "
                f"p_ss {p_ss:.2f}  "
                f"lr {current_lr:.2e}"
            )

        # -----------------------------------------------------
        # Multi-horizon validation
        # -----------------------------------------------------

        should_validate = (
            len(val_paths) > 0
            and epoch_number >= val_start_epoch
            and epoch_number % cfg.val_every == 0
        )

        if should_validate:
            score = validation_score(
                val_paths=val_paths,
                params=params,
                cfg=cfg,
                mode=mode,
            )

            if not np.isfinite(score):
                raise FloatingPointError(
                    f"Nonfinite validation score at epoch "
                    f"{epoch_number}: {score}"
                )

            if verbose:
                print(
                    f"  validation epoch {epoch_number:5d}: "
                    f"mean log(model/matched persistence) = {score:+.6f}"
                )

            improved = (
                score
                < best_score - cfg.val_min_delta
            )

            if improved:
                best_score = float(score)
                best_epoch = epoch_number
                best_params = copy.deepcopy(params)
                bad_checks = 0

                if verbose:
                    print(
                        f"    new best checkpoint: "
                        f"epoch={best_epoch}, "
                        f"score={best_score:+.6f}"
                    )

            else:
                bad_checks += 1

                if verbose:
                    print(
                        f"    no improvement "
                        f"({bad_checks}/{cfg.val_patience})"
                    )

            if bad_checks >= cfg.val_patience:
                if verbose:
                    print(
                        f"  early stopping at epoch "
                        f"{epoch_number}; restoring epoch "
                        f"{best_epoch}"
                    )

                break

    # ---------------------------------------------------------
    # Fallback when no checkpoint was recorded
    # ---------------------------------------------------------

    if best_params is None:
        best_params = copy.deepcopy(params)
        best_epoch = epoch_number

        if len(val_paths) > 0:
            best_score = validation_score(
                val_paths=val_paths,
                params=best_params,
                cfg=cfg,
                mode=mode,
            )
        else:
            best_score = np.nan

        if verbose:
            print(
                "  no validation checkpoint was recorded; "
                f"using final epoch {best_epoch}"
            )

    metadata = {
        "mode": mode,
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_score),
        "val_start_epoch": int(val_start_epoch),
        "stopped_epoch": int(epoch_number),
        "n_validation_checks_without_improvement": int(
            bad_checks
        ),
    }

    return best_params, metadata



def validation_score(val_paths, params, cfg, mode):
    horizons = [
        h for h in cfg.val_horizons
        if h <= cfg.H
    ]
    H_max = max(horizons)

    tau_years = np.asarray(cfg.taus, dtype=float) * DT
    eps = 1e-12

    path_scores = []

    for path in val_paths:
        max_origin = cfg.T_days - H_max - 1

        origins = np.unique(np.linspace(
            1,
            max_origin,
            min(cfg.val_origins, max_origin),
            dtype=int,
        ))

        model_errors = {h: [] for h in horizons}
        rw_errors = {h: [] for h in horizons}

        for t0 in origins:
            xi0 = path["xi_tgt"][t0]
            eta0 = np.log(path["w_tgt"][t0])

            forecasts = model_forecast(
                xi0,
                eta0,
                tau_years,
                params,
                cfg,
                mode,
                H_max,
            )

            for h in horizons:
                XI, W, diag = forecasts[h - 1]

                y_list = [
                    np.exp(XI[l])
                    for l in range(len(cfg.taus))
                ]
                w_list = [
                    W[l]
                    for l in range(len(cfg.taus))
                ]

                if mode == "A":
                    w_use, _ = project_calendar_l2(
                        w_list,
                        y_list,
                        cfg,
                    )
                else:
                    certify_mode_b_state(XI, W, diag, cfg)
                    w_use = w_list

                for l in range(len(cfg.taus)):
                    truth = path["c_d"][t0 + h, l]

                    model_curve = call_curve(
                        w_use[l],
                        y_list[l],
                        path["kappa_d"],
                    )

                    xj = path["xi_tgt"][t0, l]
                    wj = path["w_tgt"][t0, l]

                    rw_curve = call_curve(
                        wj,
                        np.exp(xj),
                        path["kappa_d"],
                    )

                    model_errors[h].append(
                        _rmse(model_curve, truth)
                    )
                    rw_errors[h].append(
                        _rmse(rw_curve, truth)
                    )

        horizon_scores = []

        for h in horizons:
            lm = np.mean(model_errors[h])
            lb = np.mean(rw_errors[h])
            horizon_scores.append(
                np.log((lm + eps) / (lb + eps))
            )

        path_scores.append(np.mean(horizon_scores))

    return float(np.mean(path_scores))

