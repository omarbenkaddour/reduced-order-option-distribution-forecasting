"""Metrics for atomic option-distribution forecasting."""
from __future__ import annotations
import numpy as np


def dp_optimal_atoms(x, w, J):
    """EXACT optimal J-atom W2 quantization of a sorted discrete measure.

    In 1-D under W2 the optimal clusters are contiguous and each cluster's
    atom is its conditional mean; solved by O(n^2 J) dynamic programming.
    Returns (atoms, weights, sqrt(min W2^2)).  This is a true lower bound
    on W2(mu, truth) over |supp(mu)| <= J, relative to this truth."""
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    n = len(x)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cwx = np.concatenate([[0.0], np.cumsum(w * x)])
    cwx2 = np.concatenate([[0.0], np.cumsum(w * x * x)])

    def cost(i, k):  # atoms i..k inclusive -> weighted var * mass
        W = cw[k + 1] - cw[i]
        if W <= 0.0:
            return 0.0
        S = cwx[k + 1] - cwx[i]
        S2 = cwx2[k + 1] - cwx2[i]
        return S2 - S * S / W

    INF = np.inf
    D = np.full((J + 1, n), INF)
    arg = np.zeros((J + 1, n), dtype=int)
    for k in range(n):
        D[1, k] = cost(0, k)
    for j in range(2, J + 1):
        for k in range(j - 1, n):
            best, bi = INF, j - 1
            for i in range(j - 1, k + 1):
                c = D[j - 1, i - 1] + cost(i, k)
                if c < best:
                    best, bi = c, i
            D[j, k], arg[j, k] = best, bi
    # backtrack
    cuts, k = [], n - 1
    for j in range(J, 0, -1):
        i = arg[j, k] if j > 1 else 0
        cuts.append((i, k))
        k = i - 1
    cuts.reverse()
    atoms = np.array([(cwx[k + 1] - cwx[i]) / max(cw[k + 1] - cw[i], 1e-300)
                      for i, k in cuts])
    wts = np.array([cw[k + 1] - cw[i] for i, k in cuts])
    return atoms, wts, float(np.sqrt(max(D[J, n - 1], 0.0)))



def w2_atomic(x1, w1, x2, w2):
    i1 = np.argsort(x1); a1, p1 = x1[i1], w1[i1]
    i2 = np.argsort(x2); a2, p2 = x2[i2], w2[i2]
    c1 = np.cumsum(p1); c1[-1] = 1.0
    c2 = np.cumsum(p2); c2[-1] = 1.0
    t = np.unique(np.concatenate([[0.0], c1, c2]))
    mids = 0.5 * (t[1:] + t[:-1]); dt = np.diff(t)
    q1 = a1[np.minimum(np.searchsorted(c1, mids), len(a1) - 1)]
    q2 = a2[np.minimum(np.searchsorted(c2, mids), len(a2) - 1)]
    return float(np.sqrt(np.sum(dt * (q1 - q2) ** 2)))



def call_curve(w, y, kk):
    return np.sum(w[:, None] * np.maximum(y[:, None] - kk[None, :], 0.0),
                  axis=0)



def decode_moments(xi, w, P):
    pows = np.arange(1, P + 1)
    return np.sum(w[:, None] * xi[:, None] ** pows[None, :], axis=0)



def hankel_min_eig(m):
    H = np.array([[1.0, m[0], m[1]], [m[0], m[1], m[2]], [m[1], m[2], m[3]]])
    return float(np.linalg.eigvalsh(H).min())



def calendar_margins(w_list, y_list):
    """min over shared strikes of C_{l+1}(k) - C_l(k); >= 0 iff convex order
    holds pairwise on the tested grid."""
    ms = []
    for l in range(len(y_list) - 1):
        kk = np.unique(np.concatenate([y_list[l], y_list[l + 1]]))
        ms.append(call_curve(w_list[l + 1], y_list[l + 1], kk)
                  - call_curve(w_list[l], y_list[l], kk))
    return np.concatenate(ms)



def project_calendar_l2(w_list, y_list, cfg):
    """l2-IN-WEIGHTS repair onto the convex-order chain, atoms FIXED.
    This is a restricted surrogate of a W2 projection, not the ACJ
    projection.  OSQP (via cvxpy) when available; diagnosed Uzawa
    fallback otherwise.  Mode A only; mode B needs no repair."""
    m0 = calendar_margins(w_list, y_list)
    if m0.min() >= -cfg.proj_tol:
        return [w.copy() for w in w_list], dict(
            active=False, pre_min=float(m0.min()), post_min=float(m0.min()),
            eq_resid=0.0, nonneg_min=float(min(w.min() for w in w_list)),
            solver="none")
    Lp, J = len(y_list), len(y_list[0])
    n = Lp * J
    A = np.zeros((2 * Lp, n)); b = np.ones(2 * Lp)
    for l in range(Lp):
        A[l, l * J:(l + 1) * J] = 1.0
        A[Lp + l, l * J:(l + 1) * J] = y_list[l]
    rows = [np.eye(n)]
    for l in range(Lp - 1):
        kk = np.unique(np.concatenate([y_list[l], y_list[l + 1]]))
        Gl = np.zeros((len(kk), n))
        Gl[:, l * J:(l + 1) * J] = \
            -np.maximum(y_list[l][None, :] - kk[:, None], 0.0)
        Gl[:, (l + 1) * J:(l + 2) * J] = \
            np.maximum(y_list[l + 1][None, :] - kk[:, None], 0.0)
        rows.append(Gl)
    G = np.vstack(rows)
    w_hat = np.concatenate(w_list)
    solver = "uzawa"
    try:
        import cvxpy as cp
        wv = cp.Variable(n)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(wv - w_hat)),
                          [A @ wv == b, G @ wv >= 0])
        prob.solve(solver=cp.OSQP, eps_abs=1e-9, eps_rel=1e-9,
                   max_iter=50000, verbose=False)
        if wv.value is not None and prob.status in ("optimal",
                                                    "optimal_inaccurate"):
            w = np.asarray(wv.value)
            solver = f"osqp:{prob.status}"
        else:
            raise RuntimeError
    except Exception:
        M = np.vstack([G, A])
        step = 1.0 / float(np.linalg.eigvalsh(M @ M.T).max())
        lam = np.zeros(G.shape[0]); nu = np.zeros(A.shape[0])
        for _ in range(cfg.uzawa_iters):
            w = w_hat + G.T @ lam + A.T @ nu
            lam = np.maximum(0.0, lam - step * (G @ w))
            nu = nu - step * (A @ w - b)
        w = w_hat + G.T @ lam + A.T @ nu
    w_out = [w[l * J:(l + 1) * J] for l in range(Lp)]
    m1 = calendar_margins(w_out, y_list)
    info = dict(active=True, pre_min=float(m0.min()),
                post_min=float(m1.min()),
                eq_resid=float(np.abs(A @ w - b).max()),
                nonneg_min=float(w.min()), solver=solver)
    if (not np.all(np.isfinite(w)) or info["eq_resid"] > cfg.proj_tol
            or info["nonneg_min"] < -cfg.proj_tol
            or info["post_min"] < -cfg.proj_tol):
        raise RuntimeError(
            "Calendar repair is infeasible or did not converge on the fixed "
            f"supports: {info}. No repaired forecast was returned."
        )
    return w_out, info



def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))

