"""Checks for atomic option-distribution forecasting."""
from __future__ import annotations
import numpy as np
from dataclasses import replace
from .config import Config, DT
from .models import init_params, kernel_backward, kernel_forward, softmax_backward, softmax_lastdim
from .training import _rollout_losses_A, _rollout_losses_B


def _fd_check(
    name,
    f,
    params_dict,
    n_probe=8,
    eps=1e-4,
    seed=0,
    rtol=1e-3,
    atol=1e-8,
):
    rng = np.random.default_rng(seed)
    _, grads = f()

    worst_rel = 0.0
    worst_abs = 0.0
    failures = 0

    for key, p in params_dict.items():
        for param_name, arr in p.items():
            analytic_grad = grads[key][param_name]

            for _ in range(n_probe):
                idx = tuple(
                    rng.integers(0, size)
                    for size in arr.shape
                )

                old = arr[idx]

                arr[idx] = old + eps
                L_plus, _ = f()

                arr[idx] = old - eps
                L_minus, _ = f()

                arr[idx] = old

                fd = (L_plus - L_minus) / (2.0 * eps)
                analytic = analytic_grad[idx]

                abs_diff = abs(fd - analytic)
                rel_diff = abs_diff / max(
                    abs(fd),
                    abs(analytic),
                    atol,
                )

                worst_abs = max(worst_abs, abs_diff)
                worst_rel = max(worst_rel, rel_diff)

                if abs_diff > atol and rel_diff > rtol:
                    failures += 1

    status = "PASS" if failures == 0 else "FAIL"

    print(
        f"  {name:<34s}"
        f" worst abs {worst_abs:.2e}"
        f"  worst rel {worst_rel:.2e}"
        f"   {status}"
    )

    return failures == 0



def gradcheck():
    print("gradient checks (central differences, float64):")
    cfg = replace(Config(), J=4, P=4, n_strikes=5, hidden=8,
                  taus=(10, 20, 30))
    rng = np.random.default_rng(3)
    L = len(cfg.taus)
    tau_years = np.array(cfg.taus, float) * DT
    kappa = np.linspace(cfg.kappa_lo, cfg.kappa_hi, cfg.n_strikes)
    B, k = 3, 3
    m_sc = np.ones((B * L, cfg.P))
    c_sc = np.ones((B * L, cfg.n_strikes))
    m_sc1 = np.ones((B * L, cfg.P))
    tgt = [(rng.normal(0, 0.05, (B * L, cfg.P)),
            np.abs(rng.normal(0.05, 0.02, (B * L, cfg.n_strikes))))
           for _ in range(k)]
    xi0 = rng.normal(0, 0.08, (B, L, cfg.J))
    eta0 = rng.normal(0, 0.3, (B, L, cfg.J))

    pa = init_params(cfg, rng, "A")
    ok = _fd_check(
        "mode A: k-step unroll (pg, ph)",
        lambda: _rollout_losses_A(xi0, eta0, tau_years, pa, tgt,
                                  m_sc, c_sc, kappa, cfg, k)[0:4:3],
        pa)
    pb = init_params(cfg, rng, "B")
    ok &= _fd_check(
        "mode B: unroll + kernel chain (pg, ph, pk)",
        lambda: _rollout_losses_B(xi0[:, :1], eta0[:, :1], tau_years, pb,
                                  tgt, m_sc1, c_sc, kappa, cfg, k)[0:4:3],
        pb)

    # kernel input-gradient check (xi_p, w_p paths incl. IFT)
    xi_p = rng.normal(0, 0.1, (B, cfg.J))
    eta_p = rng.normal(0, 0.3, (B, cfg.J))
    pk = pb["pk"]
    tp = np.array([tau_years[0], tau_years[1]])
    dxc = rng.normal(size=(B, cfg.J))
    dwc = rng.normal(size=(B, cfg.J))

    def kf():
        wp = softmax_lastdim(eta_p)
        xc, wc, cc = kernel_forward(xi_p, wp, tp, pk, cfg)
        Lv = float((xc * dxc).sum() + (wc * dwc).sum())
        dxp, dwp, gk = kernel_backward(cc, dxc, dwc, pk)
        return Lv, dict(pk=gk, x=dxp, w=dwp, wp=wp)

    Lv0, g0 = kf()
    worst = 0.0
    for _ in range(10):
        i, j = rng.integers(0, B), rng.integers(0, cfg.J)
        for arr, gkey, post in ((xi_p, "x", None), (eta_p, "w", "sm")):
            old = arr[i, j]
            arr[i, j] = old + 1e-6; Lp, _ = kf()
            arr[i, j] = old - 1e-6; Lm, _ = kf()
            arr[i, j] = old
            fd = (Lp - Lm) / 2e-6
            if post is None:
                an = g0[gkey][i, j]
            else:
                an = softmax_backward(g0["wp"], g0["w"])[i, j]
            worst = max(worst, abs(fd - an) / max(abs(fd), abs(an), 1e-8))
    status = "PASS" if worst < 5e-5 else "FAIL"
    print(f"  {'kernel: input grads (IFT paths)':<34s} worst rel err "
          f"{worst:.2e}   {status}")
    ok &= worst < 5e-5
    print("all gradient checks passed." if ok else "GRADCHECK FAILURE.")
    return ok



def run_checks():
    """Finite differences and numerical invariants on analytically known cases."""
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from .artifacts import save_artifact, load_artifact
    from .metrics import call_curve, calendar_margins, project_calendar_l2, w2_atomic, dp_optimal_atoms
    from .simulation import quantile_atoms, martingale_shift
    from .models import model_forecast, certify_mode_b_state
    assert gradcheck(), 'Gradient checks failed.'
    x = np.array([-1., 1.]); w = np.array([.5, .5])
    assert abs(w2_atomic(x,w,x+2,w)-2) < 1e-12
    assert abs(dp_optimal_atoms(x,w,1)[2]-1) < 1e-12
    assert dp_optimal_atoms(x,w,2)[2] < 1e-12
    atoms, weights = quantile_atoms(np.arange(20000, dtype=float),64)
    assert len(atoms)==64 and np.all(weights==1/64)
    normalized = martingale_shift(np.array([-.2,.1,.3]),np.array([.2,.3,.5]))
    assert abs(np.sum(np.array([.2,.3,.5])*np.exp(normalized))-1)<1e-12
    supports = [np.array([.5, 1., 1.5]), np.array([.4, 1., 1.6])]
    before = [np.array([.45,.1,.45]), np.array([.1,.8,.1])]
    repaired, info = project_calendar_l2(before, supports, Config())
    assert info['active'] and info['post_min'] >= -1e-8, info
    assert max(abs(np.dot(a,b)-1) for a,b in zip(repaired,supports)) < 1e-8
    assert calendar_margins(repaired,supports).min() >= -1e-8
    try:
        project_calendar_l2([np.array([.5,.5])]*2,
            [np.array([.5,1.5]),np.array([.8,1.2])],Config())
    except RuntimeError:
        pass
    else:
        raise AssertionError('An infeasible fixed-support repair was accepted.')
    with TemporaryDirectory() as folder:
        base=Path(folder)/'numeric'
        expected={'a':np.arange(9).reshape(3,3),2:('x',[1.,2.])}
        save_artifact(expected,base)
        restored=load_artifact(base)
        assert np.array_equal(expected['a'],restored['a']) and expected[2]==restored[2]
    cfg=replace(Config(),J=20,hidden=8)
    params=init_params(cfg,np.random.default_rng(14),'B')
    x0=np.broadcast_to(np.linspace(-.2,.2,20),(3,20)).copy()
    e0=np.full_like(x0,-np.log(20))
    forecasts=model_forecast(x0,e0,np.asarray(cfg.taus)*DT,params,cfg,'B',3)
    for xx,ww,diag in forecasts:
        certify_mode_b_state(xx,ww,diag,cfg)
    extreme = np.log(np.array([[1e-10, 2-1e-10]]))
    tiny_cfg = replace(Config(), J=2, hidden=8)
    tiny_params = init_params(tiny_cfg,np.random.default_rng(7),'B')
    try:
        kernel_forward(extreme, np.array([[.5,.5]]), np.array([.1,.2]), tiny_params['pk'], tiny_cfg)
    except FloatingPointError:
        pass
    else:
        raise AssertionError('Nonpositive support from the cap floor was accepted.')
    print('Wasserstein, quantization, encoding, repair failure, support-cap, checkpoint IO and J=20 structural checks passed.')
