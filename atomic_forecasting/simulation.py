"""Simulation for atomic option-distribution forecasting."""
from __future__ import annotations
import numpy as np
from .config import DT


def quantile_atoms(x, J):
    xs = np.sort(x)
    bins = np.array_split(xs, J)
    return np.array([b.mean() for b in bins]), np.full(J, 1.0 / J)



def martingale_shift(xi, w):
    return xi - np.log(np.sum(w * np.exp(xi)))



def day_targets(cfg, v0, sigma_in, seed, kappa, kappa_d, jumps=None):
    """Inner Monte Carlo for one date from one normalized sample.

    Y* = Y / mean(Y) (exact sample martingality), X* = log Y*; moments,
    both price grids, J and J_hi atoms all derive from {X*, Y*}; both atom
    sets are martingale-shifted so their decoded price-means are exactly 1.
    """
    rng = np.random.default_rng(seed)
    n_steps = max(cfg.taus)
    tau_steps = set(cfg.taus)
    N = cfg.N_inner
    logS = np.zeros(N)
    vv = np.full(N, v0)
    s1 = np.sqrt(1.0 - cfg.rho ** 2)
    comp = 0.0
    if jumps is not None:
        lamJ, muJ, sdJ = jumps
        comp = lamJ * (np.exp(muJ + 0.5 * sdJ ** 2) - 1.0)
    out = []
    for step in range(1, n_steps + 1):
        z2 = rng.standard_normal(N)
        zp = rng.standard_normal(N)
        z1 = cfg.rho * z2 + s1 * zp
        vp = np.maximum(vv, 0.0)
        logS += -0.5 * vp * DT + np.sqrt(vp * DT) * z1
        if jumps is not None:
            nj = rng.poisson(lamJ * DT, size=N)
            jz = rng.standard_normal(N)
            logS += nj * muJ + np.sqrt(nj) * sdJ * jz - comp * DT
        vv = vv + cfg.kappa_v * (cfg.theta_v - vp) * DT \
            + sigma_in * np.sqrt(vp * DT) * z2
        if step in tau_steps:
            y_raw = np.exp(logS)
            ys = y_raw / y_raw.mean()          # exact sample martingality
            xs = np.log(ys)
            xi, w = quantile_atoms(xs, cfg.J)
            xi = martingale_shift(xi, w)
            xh, wh = quantile_atoms(xs, cfg.J_hi)
            xh = martingale_shift(xh, wh)
            out.append(dict(
                xi=xi, w=w, xi_hi=xh, w_hi=wh,
                m=np.array([np.mean(xs ** p) for p in range(1, cfg.P + 1)]),
                c=np.array([np.mean(np.maximum(ys - k, 0.0)) for k in kappa]),
                c_d=np.array([np.mean(np.maximum(ys - k, 0.0))
                              for k in kappa_d]),
            ))
    return out



def outer_v_path(cfg, rng, T=None, v_start=None):
    T = cfg.T_days if T is None else T
    v = np.empty(T)
    v[0] = cfg.v0 if v_start is None else v_start
    for t in range(1, T):
        vp = max(v[t - 1], 0.0)
        z = rng.standard_normal()
        v[t] = v[t - 1] + cfg.kappa_v * (cfg.theta_v - vp) * DT \
            + cfg.sigma_v * np.sqrt(vp * DT) * z
    return v



def simulate_path(cfg, outer_seed, inner_seed=None, jumps=None):
    inner_seed = cfg.inner_seed if inner_seed is None else inner_seed
    rng_out = np.random.default_rng(outer_seed)
    v = outer_v_path(cfg, rng_out)
    kappa = np.linspace(cfg.kappa_lo, cfg.kappa_hi, cfg.n_strikes)
    kappa_d = np.linspace(cfg.dense_lo, cfg.dense_hi, cfg.n_dense)
    L, T = len(cfg.taus), cfg.T_days
    d = dict(xi_tgt=np.zeros((T, L, cfg.J)), w_tgt=np.zeros((T, L, cfg.J)),
             xi_hi=np.zeros((T, L, cfg.J_hi)), w_hi=np.zeros((T, L, cfg.J_hi)),
             m_tgt=np.zeros((T, L, cfg.P)), c_tgt=np.zeros((T, L, cfg.n_strikes)),
             c_d=np.zeros((T, L, cfg.n_dense)),
             kappa=kappa, kappa_d=kappa_d, v_path=v)
    for t in range(T):
        seed = inner_seed if cfg.crn else inner_seed + 1000003 * t
        for l, sl in enumerate(day_targets(cfg, v[t], cfg.sigma_v, seed,
                                           kappa, kappa_d, jumps)):
            d["xi_tgt"][t, l], d["w_tgt"][t, l] = sl["xi"], sl["w"]
            d["xi_hi"][t, l], d["w_hi"][t, l] = sl["xi_hi"], sl["w_hi"]
            d["m_tgt"][t, l], d["c_tgt"][t, l] = sl["m"], sl["c"]
            d["c_d"][t, l] = sl["c_d"]
    return d



def simulate_panel(cfg, base_seed=100, inner_seed=None):
    n_total = (
        cfg.n_train_paths
        + cfg.n_val_paths
        + cfg.n_test_paths
    )

    paths = [
        simulate_path(cfg, base_seed + i, inner_seed)
        for i in range(n_total)
    ]

    i1 = cfg.n_train_paths
    i2 = i1 + cfg.n_val_paths

    train_paths = paths[:i1]
    val_paths = paths[i1:i2]
    test_paths = paths[i2:]

    return train_paths, val_paths, test_paths



def heston_call_cf(cfg, v0, tau_years, strikes, n_gl=160, u_max=200.0):
    """European call C(K) with S0=1, r=q=0 via the 'little Heston trap'
    characteristic function and Gauss-Legendre quadrature.  MC cross-check
    only; not used in training."""
    kap, th, sig, rho = cfg.kappa_v, cfg.theta_v, cfg.sigma_v, cfg.rho
    x, wq = np.polynomial.legendre.leggauss(n_gl)
    u = 0.5 * u_max * (x + 1.0)
    wq = 0.5 * u_max * wq

    def phi(uu):
        uu = uu.astype(complex)
        d = np.sqrt((rho * sig * 1j * uu - kap) ** 2
                    + sig ** 2 * (1j * uu + uu ** 2))
        g = (kap - rho * sig * 1j * uu - d) / (kap - rho * sig * 1j * uu + d)
        ed = np.exp(-d * tau_years)
        C = kap * th / sig ** 2 * (
            (kap - rho * sig * 1j * uu - d) * tau_years
            - 2.0 * np.log((1.0 - g * ed) / (1.0 - g)))
        D = (kap - rho * sig * 1j * uu - d) / sig ** 2 \
            * (1.0 - ed) / (1.0 - g * ed)
        return np.exp(C + D * v0)

    p1 = phi(u - 1j)          # phi(u - i) with phi(-i) = 1 (martingale)
    p2 = phi(u)
    out = np.empty(len(strikes))
    for i, K in enumerate(strikes):
        e = np.exp(-1j * u * np.log(K))
        P1 = 0.5 + np.sum(wq * np.real(e * p1 / (1j * u))) / np.pi
        P2 = 0.5 + np.sum(wq * np.real(e * p2 / (1j * u))) / np.pi
        out[i] = P1 - K * P2
    return out

