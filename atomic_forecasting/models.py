"""Models for atomic option-distribution forecasting."""
from __future__ import annotations
import numpy as np
from .metrics import calendar_margins


def init_mlp(rng, d_in, H, d_out=1, gain=0.3):
    def he(m, n):
        return rng.standard_normal((m, n)) * np.sqrt(2.0 / n) * gain
    return {"W1": he(H, d_in), "b1": np.zeros(H),
            "W2": he(H, H), "b2": np.zeros(H),
            "W3": he(d_out, H), "b3": np.zeros(d_out)}



def mlp_forward(p, x):
    z1 = x @ p["W1"].T + p["b1"]; a1 = np.tanh(z1)
    z2 = a1 @ p["W2"].T + p["b2"]; a2 = np.tanh(z2)
    y = a2 @ p["W3"].T + p["b3"]
    return y, (x, a1, a2)



def mlp_backward(p, cache, dy):
    x, a1, a2 = cache
    gW3 = dy.T @ a2; gb3 = dy.sum(0)
    da2 = dy @ p["W3"]; dz2 = da2 * (1.0 - a2 ** 2)
    gW2 = dz2.T @ a1; gb2 = dz2.sum(0)
    da1 = dz2 @ p["W2"]; dz1 = da1 * (1.0 - a1 ** 2)
    gW1 = dz1.T @ x; gb1 = dz1.sum(0)
    dx = dz1 @ p["W1"]
    return dx, {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2,
                "W3": gW3, "b3": gb3}



def zeros_like_params(p):
    return {k: np.zeros_like(v) for k, v in p.items()}



def add_params_(acc, g):
    for k in acc:
        acc[k] += g[k]



class Adam:
    def __init__(self, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m, self.v, self.t = {}, {}, 0

    def bump(self):
        self.t += 1

    def step(self, key, param, grad):
        if key not in self.m:
            self.m[key] = np.zeros_like(param)
            self.v[key] = np.zeros_like(param)
        self.m[key] = self.b1 * self.m[key] + (1 - self.b1) * grad
        self.v[key] = self.b2 * self.v[key] + (1 - self.b2) * grad ** 2
        mh = self.m[key] / (1 - self.b1 ** self.t)
        vh = self.v[key] / (1 - self.b2 ** self.t)
        return param - self.lr * mh / (np.sqrt(vh) + self.eps)



def clip_block_(grads, budget):
    tot = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
    if tot > budget:
        sc = budget / (tot + 1e-12)
        for k in grads:
            grads[k] *= sc



def softmax_lastdim(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)



def softmax_backward(w, d_w):
    s = (w * d_w).sum(-1, keepdims=True)
    return w * (d_w - s)



def ctx_forward(xi, w):
    """Per-slice decoded moment context.  xi, w: (..., J).
    m1 = sum w xi;  m2 = sum w (xi - m1)^2.  Central-moment stationarity
    (d m2/d m1 = 0) makes the exact total derivatives local -- see
    ctx_backward."""
    m1 = (w * xi).sum(-1)
    d = xi - m1[..., None]
    m2 = (w * d * d).sum(-1)
    return m1, m2



def ctx_backward(xi, w, m1, dm1, dm2):
    d = xi - m1[..., None]
    d_xi = dm1[..., None] * w + 2.0 * dm2[..., None] * w * d
    d_w = dm1[..., None] * xi + dm2[..., None] * d * d
    return d_xi, d_w



def step_forward(xi, eta, tau_feat, pg, ph):
    B, Ls, J = xi.shape
    w_in = softmax_lastdim(eta)
    m1, m2 = ctx_forward(xi, w_in)                      # (B, Ls)
    G = np.concatenate([m1, m2], axis=1)                # (B, 2Ls)
    Gb = np.broadcast_to(G[:, None, None, :], (B, Ls, J, 2 * Ls))
    tb = np.broadcast_to(tau_feat[None, :, None, None], (B, Ls, J, 1))
    xib = xi[..., None]
    etab = eta[..., None]

    xg = np.concatenate([xib, Gb, tb], -1).reshape(B * Ls * J, -1)
    dg, cg = mlp_forward(pg, xg)
    xi_t = xi + dg[:, 0].reshape(B, Ls, J)

    xh = np.concatenate([xib, etab, Gb, tb], -1).reshape(B * Ls * J, -1)
    dh, ch = mlp_forward(ph, xh)
    eta_n = eta + dh[:, 0].reshape(B, Ls, J)

    w = softmax_lastdim(eta_n)
    ey = np.exp(xi_t)
    S = (w * ey).sum(-1, keepdims=True)
    xi_n = xi_t - np.log(S)
    cache = dict(xi=xi, w_in=w_in, m1=m1, cg=cg, ch=ch,
                 w=w, ey=ey, S=S, shape=(B, Ls, J))
    return xi_n, eta_n, w, cache



def step_backward(cache, d_xi_n, d_eta_n, d_w_dec, pg, ph):
    """d_xi_n: grad wrt normalized positions; d_eta_n: carry into eta_n;
    d_w_dec: grad wrt output weights w (decode + downstream kernels)."""
    B, Ls, J = cache["shape"]
    w, ey, S = cache["w"], cache["ey"], cache["S"]
    # retraction: xi_n = xi_t - log S,  S = sum_j w_j e^{xi_t_j}
    srow = d_xi_n.sum(-1, keepdims=True)
    d_xi_t = d_xi_n - srow * (w * ey / S)
    d_w_ret = -srow * (ey / S)
    d_w_tot = d_w_dec + d_w_ret
    d_eta_tot = d_eta_n + softmax_backward(w, d_w_tot)

    # h net (eta_n = eta + dh)
    d_xh, gh = mlp_backward(ph, cache["ch"],
                            d_eta_tot.reshape(B * Ls * J, 1))
    d_xh = d_xh.reshape(B, Ls, J, -1)
    d_xi_in = d_xh[..., 0].copy()
    d_eta_in = d_eta_tot + d_xh[..., 1]
    dG = d_xh[..., 2:2 + 2 * Ls].sum(axis=(1, 2))       # (B, 2Ls)

    # g net (xi_t = xi + dg)
    d_xg, gg = mlp_backward(pg, cache["cg"],
                            d_xi_t.reshape(B * Ls * J, 1))
    d_xg = d_xg.reshape(B, Ls, J, -1)
    d_xi_in += d_xi_t + d_xg[..., 0]
    dG += d_xg[..., 1:1 + 2 * Ls].sum(axis=(1, 2))

    # context
    dm1, dm2 = dG[:, :Ls], dG[:, Ls:]
    d_xi_c, d_w_c = ctx_backward(cache["xi"], cache["w_in"],
                                 cache["m1"], dm1, dm2)
    d_xi_in += d_xi_c
    d_eta_in += softmax_backward(cache["w_in"], d_w_c)
    return d_xi_in, d_eta_in, gg, gh



def _tilted_weights(q, dy, lam):
    log_t = (
        np.log(np.maximum(q, 1e-300))
        + lam[..., None] * dy
    )
    log_t -= np.max(log_t, axis=-1, keepdims=True)

    t = np.exp(log_t)
    K = t / t.sum(axis=-1, keepdims=True)
    residual = np.sum(K * dy, axis=-1)

    return K, residual



def _solve_tilt(q, yc, y_tgt, iters=100, tol=1e-12):
    """Solve E_K[yc] = y_tgt for every parent row.

    The target must lie in the convex hull of the child support. The
    monotone scalar equation is solved by vectorized bracketing and
    bisection. No exponent clipping is used.
    """
    dy = yc[:, None, :] - y_tgt[:, :, None]

    support_lo = dy.min(axis=-1)
    support_hi = dy.max(axis=-1)

    if np.any(support_lo > tol) or np.any(support_hi < -tol):
        raise FloatingPointError(
            "Martingale target lies outside child-support convex hull."
        )

    lo = -np.ones_like(y_tgt)
    hi = np.ones_like(y_tgt)

    # Expand brackets separately for every row.
    for _ in range(80):
        _, f_lo = _tilted_weights(q, dy, lo)
        _, f_hi = _tilted_weights(q, dy, hi)

        need_lo = f_lo > 0.0
        need_hi = f_hi < 0.0

        if not (need_lo.any() or need_hi.any()):
            break

        lo[need_lo] *= 2.0
        hi[need_hi] *= 2.0

    _, f_lo = _tilted_weights(q, dy, lo)
    _, f_hi = _tilted_weights(q, dy, hi)

    if np.any(f_lo > tol) or np.any(f_hi < -tol):
        raise FloatingPointError("Failed to bracket Esscher root.")

    lam = np.zeros_like(y_tgt)

    for n_iter in range(1, iters + 1):
        lam = 0.5 * (lo + hi)
        K, residual = _tilted_weights(q, dy, lam)

        lo = np.where(residual <= 0.0, lam, lo)
        hi = np.where(residual > 0.0, lam, hi)

        if np.max(np.abs(residual)) < tol:
            break

    K, residual = _tilted_weights(q, dy, lam)

    var = np.sum(K * dy * dy, axis=-1) - residual * residual

    diagnostics = {
        "max_resid": float(np.max(np.abs(residual))),
        "max_abs_lambda": float(np.max(np.abs(lam))),
        "max_abs_tilt_arg": float(
            np.max(np.abs(lam[..., None] * dy))
        ),
        "min_tilt_var": float(np.min(var)),
        "n_iter": int(n_iter),
    }

    if diagnostics["max_resid"] > 10.0 * tol:
        raise FloatingPointError(
            "Esscher solve did not satisfy martingale tolerance: "
            f"{diagnostics['max_resid']:.3e}"
        )

    return lam, K, diagnostics



def kernel_forward(xi_p, w_p, tau_pair, pk, cfg):
    """One maturity transition l -> l+1.  Parent (xi_p, w_p): (B, J).
    Returns child (xi_c, w_c) with sum_c w'_c y'_c = sum_j w_j y_j exactly
    and nu_l <=_cx nu_{l+1} by Strassen (K is a martingale coupling)."""
    B, J = xi_p.shape
    m1, m2 = ctx_forward(xi_p, w_p)
    z = np.concatenate([m1[:, None], m2[:, None],
                        np.broadcast_to(tau_pair[None, :], (B, 2))], axis=1)
    out, ck = mlp_forward(pk, z)                         # (B, 1 + J*J)
    s_raw = out[:, 0]
    Z = out[:, 1:].reshape(B, J, J)

    y = np.exp(xi_p)
    mu = (w_p * y).sum(-1)                               # ~1 after retraction
    ymin = y.min(-1)
    # positivity cap on expansion (detached in backprop -- documented):
    gap = mu - ymin
    cap = np.where(gap > 1e-12, 0.9 * mu / np.maximum(gap, 1e-12) - 0.9,
                   cfg.a_max)
    a = np.minimum(cfg.a_max, np.maximum(cap, 1e-6))
    sig = 1.0 / (1.0 + np.exp(-s_raw))
    s = 1.0 + a * sig
    yc = mu[:, None] + s[:, None] * (y - mu[:, None])
    if not np.all(np.isfinite(yc)) or np.any(yc <= 0):
        raise FloatingPointError("Support expansion produced nonpositive child atoms; the documented cap floor was reached.")
    xi_c = np.log(yc)

    q = softmax_lastdim(Z)

    lam, K, tilt_diag = _solve_tilt(
        q,
        yc,
        y,
        tol=cfg.tilt_tol,
    )

    w_c = np.einsum(
        "bj,bjc->bc",
        w_p,
        K,
    )

    cache = dict(
        xi_p=xi_p,
        w_p=w_p,
        y=y,
        mu=mu,
        a=a,
        sig=sig,
        s=s,
        yc=yc,
        q=q,
        lam=lam,
        K=K,
        ck=ck,
        m1=m1,
        tilt_diag=tilt_diag,
    )

    return xi_c, w_c, cache



def kernel_backward(cache, d_xi_c, d_w_c, pk):
    """Exact gradients through the tilt via the implicit function theorem.
    At the root G(lam) = m_tilt - y_j = 0 with dG/dlam = Var_tilt > 0:
        dlam/dtheta = -(dm/dtheta) / Var.
    The support cap `a` is treated as constant (detached)."""
    y, mu, s, yc = cache["y"], cache["mu"], cache["s"], cache["yc"]
    q, lam, K, w_p = cache["q"], cache["lam"], cache["K"], cache["w_p"]
    B, J = y.shape
    dyr = yc[:, None, :] - y[:, :, None]                 # (B,J,J): yc_c - y_j
    V = (K * dyr * dyr).sum(-1)                          # tilted var per row
    V = np.maximum(V, 1e-14)

    # w_c = K^T w_p
    dK = w_p[:, :, None] * d_w_c[:, None, :]
    d_wp = (K * d_w_c[:, None, :]).sum(-1)

    S1 = (dK * K).sum(-1, keepdims=True)                 # (B,J,1)
    dL_dlam = ((dK * K) * dyr).sum(-1)                   # (B,J)
    corr = (-dL_dlam / V)[..., None]                     # IFT multiplier

    # q: explicit + IFT   [dK/dq_a = (K_a/q_a)(delta - K); dm/dq_a = (K_a/q_a) dyr_a]
    Kq = K / np.maximum(q, 1e-300)
    dq = Kq * (dK - S1) + corr * Kq * dyr
    dZ = softmax_backward(q, dq)

    # children yc: explicit + IFT + log chain
    dyc = (lam[..., None] * K * (dK - S1)).sum(1)
    dyc += (corr * K * (1.0 + lam[..., None] * dyr)).sum(1)
    dyc += d_xi_c / yc

    # row targets y_j: dlam/dy_j = 1/V
    d_y = dL_dlam / V

    # yc = mu + s (y - mu)
    ds = (dyc * (y - mu[:, None])).sum(-1)
    d_y += dyc * s[:, None]
    d_mu = (dyc * (1.0 - s[:, None])).sum(-1)
    d_wp += d_mu[:, None] * y
    d_y += d_mu[:, None] * w_p

    # s = 1 + a sigmoid(s_raw), a detached
    d_sraw = ds * cache["a"] * cache["sig"] * (1.0 - cache["sig"])

    # MLP
    dout = np.concatenate([d_sraw[:, None], dZ.reshape(B, J * J)], axis=1)
    d_z, gk = mlp_backward(pk, cache["ck"], dout)
    dm1, dm2 = d_z[:, 0], d_z[:, 1]

    # kernel-input context on the parent (direct: w given, no softmax here)
    d_xi_ctx, d_w_ctx = ctx_backward(cache["xi_p"], w_p, cache["m1"],
                                     dm1, dm2)
    d_wp += d_w_ctx

    # y = e^{xi_p}
    d_xi_p = d_y * y + d_xi_ctx
    return d_xi_p, d_wp, gk



def kernel_chain_forward(xi1, w1, tau_years, pk, cfg):
    """Generate slices 2..L from slice 1.  Returns lists xi_all, w_all
    (index 0 = slice 1) and caches for the transitions."""
    xi_all, w_all, caches = [xi1], [w1], []
    for l in range(len(tau_years) - 1):
        tp = np.array([tau_years[l], tau_years[l + 1]])
        xi_c, w_c, cc = kernel_forward(xi_all[-1], w_all[-1], tp, pk, cfg)
        xi_all.append(xi_c)
        w_all.append(w_c)
        caches.append(cc)
    return xi_all, w_all, caches



def kernel_chain_backward(caches, d_xi_list, d_w_list, pk):
    """d_*_list[l] = decode grads on slice l (0-based).  Returns grads on
    slice 0 and accumulated kernel-net grads."""
    gk_acc = zeros_like_params(pk)
    d_xi = [d.copy() for d in d_xi_list]
    d_w = [d.copy() for d in d_w_list]
    for i in range(len(caches) - 1, -1, -1):
        dxp, dwp, gk = kernel_backward(caches[i], d_xi[i + 1], d_w[i + 1], pk)
        add_params_(gk_acc, gk)
        d_xi[i] += dxp
        d_w[i] += dwp
    return d_xi[0], d_w[0], gk_acc



def decode_loss(xi_n, w, m_t, c_t, m_sc, c_sc, kappa, lam_m, lam_c):
    """Dual loss (moments + training-grid prices) and grads wrt (xi, w).
    Rows: (B, J).  Unchanged from v2 except reuse with flattened shapes."""
    B, J = xi_n.shape
    P = m_t.shape[1]
    pows = np.arange(1, P + 1)
    XP = xi_n[:, :, None] ** pows[None, None, :]
    m_hat = np.sum(w[:, :, None] * XP, axis=1)
    rm = (m_hat - m_t) / m_sc
    L_m = float(np.mean(rm ** 2))
    dm = (2.0 * rm / (m_sc * rm.size)) * lam_m

    y = np.exp(xi_n)
    pay = np.maximum(y[:, :, None] - kappa[None, None, :], 0.0)
    c_hat = np.sum(w[:, :, None] * pay, axis=1)
    rc = (c_hat - c_t) / c_sc
    L_c = float(np.mean(rc ** 2))
    dc = (2.0 * rc / (c_sc * rc.size)) * lam_c

    dXP = w[:, :, None] * pows[None, None, :] \
        * xi_n[:, :, None] ** (pows[None, None, :] - 1)
    d_xi = np.sum(dm[:, None, :] * dXP, axis=2)
    d_w = np.sum(dm[:, None, :] * XP, axis=2)
    ind = (pay > 0.0).astype(float)
    d_xi += np.sum(dc[:, None, :] * w[:, :, None] * y[:, :, None] * ind,
                   axis=2)
    d_w += np.sum(dc[:, None, :] * pay, axis=2)
    return lam_m * L_m + lam_c * L_c, L_m, L_c, d_xi, d_w



def init_params(cfg, rng, mode):
    L = len(cfg.taus)
    Ls = L if mode == "A" else 1
    d_g = 1 + 2 * Ls + 1
    d_h = 2 + 2 * Ls + 1
    pg = init_mlp(rng, d_g, cfg.hidden, 1)
    ph = init_mlp(rng, d_h, cfg.hidden, 1)
    params = dict(pg=pg, ph=ph)
    if mode == "B":
        params["pk"] = init_mlp(rng, 4, cfg.hidden, 1 + cfg.J * cfg.J)
    return params



def model_forecast(xi0, eta0, tau_years, params, cfg, mode, H):
    if mode not in ("A", "B"):
        raise ValueError("mode must be A or B")
    out = []

    if mode == "A":
        xi, eta = xi0[None], eta0[None]

        for _ in range(H):
            xi, eta, w, _ = step_forward(
                xi, eta, tau_years,
                params["pg"], params["ph"]
            )
            out.append((xi[0].copy(), w[0].copy(), None))

    else:
        xi, eta = xi0[None, :1], eta0[None, :1]

        for _ in range(H):
            xi, eta, w1, _ = step_forward(
                xi, eta, tau_years[:1],
                params["pg"], params["ph"]
            )

            xi_all, w_all, caches = kernel_chain_forward(
                xi[:, 0],
                w1[:, 0],
                tau_years,
                params["pk"],
                cfg,
            )

            diagnostics = {
                "tilt_resid": max(
                    c["tilt_diag"]["max_resid"] for c in caches
                ),
                "max_abs_lambda": max(
                    c["tilt_diag"]["max_abs_lambda"] for c in caches
                ),
                "max_abs_tilt_arg": max(
                    c["tilt_diag"]["max_abs_tilt_arg"] for c in caches
                ),
                "max_sigmoid": max(
                    float(np.max(c["sig"])) for c in caches
                ),
            }

            out.append((
                np.stack([x[0] for x in xi_all]),
                np.stack([w[0] for w in w_all]),
                diagnostics,
            ))

    return out



def certify_mode_b_state(XI, W, diagnostics, cfg):
    if not np.all(np.isfinite(XI)):
        raise FloatingPointError("Nonfinite Mode B atom positions.")

    if not np.all(np.isfinite(W)):
        raise FloatingPointError("Nonfinite Mode B weights.")

    weight_sum_resid = float(
        np.max(np.abs(W.sum(axis=1) - 1.0))
    )
    nonneg_min = float(W.min())

    Y = np.exp(XI)
    mart_resid = float(
        np.max(np.abs(np.sum(W * Y, axis=1) - 1.0))
    )

    cal_min = float(
        calendar_margins(
            [W[l] for l in range(len(W))],
            [Y[l] for l in range(len(Y))],
        ).min()
    )

    tilt_resid = float(diagnostics["tilt_resid"])

    failures = []

    if weight_sum_resid > cfg.cert_tol:
        failures.append(f"weight sum residual={weight_sum_resid:.3e}")

    if nonneg_min < -cfg.cert_tol:
        failures.append(f"minimum weight={nonneg_min:.3e}")

    if mart_resid > cfg.cert_tol:
        failures.append(f"martingale residual={mart_resid:.3e}")

    if cal_min < -cfg.cert_tol:
        failures.append(f"calendar margin={cal_min:.3e}")

    if tilt_resid > cfg.cert_tol:
        failures.append(f"tilt residual={tilt_resid:.3e}")

    if failures:
        raise AssertionError(
            "Mode B certification failure: " + "; ".join(failures)
        )

    return {
        "weight_sum_resid": weight_sum_resid,
        "nonneg_min": nonneg_min,
        "mart_resid": mart_resid,
        "cal_min": cal_min,
        "tilt_resid": tilt_resid,
        "max_abs_lambda": diagnostics["max_abs_lambda"],
        "max_abs_tilt_arg": diagnostics["max_abs_tilt_arg"],
        "max_sigmoid": diagnostics["max_sigmoid"],
    }

