"""Paired forecast evaluation at the manuscript's fixed origins."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .config import DT
from .metrics import call_curve, calendar_margins, decode_moments, dp_optimal_atoms, hankel_min_eig, project_calendar_l2, w2_atomic
from .models import model_forecast, certify_mode_b_state


def evaluate_panel(paths, cfg, params, mode, targets=None):
    """Return each path/origin/horizon/maturity comparison and structural audit.

    Inputs always come from ``paths``. Optional independent-seed ``targets``
    change only the future targets. Repairs are evaluation-only and are never
    fed back into the temporal state.
    """
    targets = paths if targets is None else targets
    if mode not in ('A', 'B') or len(paths) != len(targets):
        raise ValueError('Use mode A/B and matching input/target path counts.')
    origins = np.asarray(cfg.eval_origins, dtype=int)
    if len(origins) == 0 or np.any(origins < 0) or np.any(origins + cfg.H >= cfg.T_days):
        raise ValueError('Evaluation origins must leave a complete forecast horizon.')
    records, diagnostics = [], []
    tau = np.asarray(cfg.taus) * DT
    for path_id, (path, truth) in enumerate(zip(paths, targets)):
        floors = {}
        for t in origins:
            forecasts = model_forecast(path['xi_tgt'][t], np.log(path['w_tgt'][t]), tau, params, cfg, mode, cfg.H)
            for horizon, (locations, weights, kernel_diagnostics) in enumerate(forecasts, 1):
                supports = np.exp(locations)
                pre = float(calendar_margins(weights, supports).min())
                if mode == 'A':
                    use, repair = project_calendar_l2(weights, supports, cfg)
                    weights_used = np.asarray(use)
                else:
                    certificate = certify_mode_b_state(locations, weights, kernel_diagnostics, cfg)
                    weights_used = weights
                    repair = dict(active=False, post_min=pre, eq_resid=certificate['mart_resid'], solver='none')
                diagnostic = dict(path=path_id, origin=int(t), horizon=horizon,
                    calendar_pre=pre, calendar_post=float(calendar_margins(weights_used, supports).min()),
                    repair_active=bool(repair['active']), solver=repair['solver'],
                    mass_residual=float(np.max(np.abs(weights_used.sum(-1)-1))),
                    mean_residual=float(np.max(np.abs((weights_used*supports).sum(-1)-1))),
                    minimum_weight=float(weights_used.min()), minimum_support=float(supports.min()))
                if mode == 'B':
                    diagnostic['tilt_residual'] = float(kernel_diagnostics['tilt_resid'])
                diagnostics.append(diagnostic)
                for maturity in range(len(cfg.taus)):
                    future = t + horizon
                    x_ref, w_ref = truth['xi_hi'][future, maturity], truth['w_hi'][future, maturity]
                    x_now, w_now = path['xi_tgt'][t, maturity], path['w_tgt'][t, maturity]
                    x_hi, w_hi = path['xi_hi'][t, maturity], path['w_hi'][t, maturity]
                    x_enc, w_enc = truth['xi_tgt'][future, maturity], truth['w_tgt'][future, maturity]
                    curves = {
                        'model': call_curve(weights_used[maturity], supports[maturity], path['kappa_d']),
                        'matched': call_curve(w_now, np.exp(x_now), path['kappa_d']),
                        'reference': call_curve(w_hi, np.exp(x_hi), path['kappa_d']),
                        'full': path['c_d'][t, maturity],
                    }
                    curve_true = truth['c_d'][future, maturity]
                    row = dict(path=path_id, origin=int(t), horizon=horizon, maturity=int(cfg.taus[maturity]),
                        locations=locations[maturity], weights=weights_used[maturity],
                        target_call=curve_true, strikes=path['kappa_d'])
                    for name, curve in curves.items():
                        row[f'call_{name}'] = curve
                        row[f'pricing_{name}'] = float(np.sqrt(np.mean((curve - curve_true)**2)))
                    for name, x, w in [('model', locations[maturity], weights_used[maturity]),
                            ('matched', x_now, w_now), ('reference', x_hi, w_hi), ('encoder', x_enc, w_enc)]:
                        row[f'w2_{name}'] = w2_atomic(x, w, x_ref, w_ref)
                    key = (int(future), maturity)
                    if key not in floors:
                        floors[key] = dp_optimal_atoms(x_ref, w_ref, cfg.J)[2]
                    row['w2_optimal'] = float(floors[key])
                    moments = decode_moments(locations[maturity], weights_used[maturity], cfg.P)
                    row['moment_abs_error'] = np.abs(moments-truth['m_tgt'][future,maturity])
                    row['hankel_min'] = hankel_min_eig(moments)
                    records.append(row)
    return dict(records=records, diagnostics=diagnostics)


def summarize(results):
    """Average within each path first; uncertainty is SE across test paths."""
    rows = results['records']
    output = []
    for h in sorted({r['horizon'] for r in rows}):
        selected = [r for r in rows if r['horizon'] == h]
        ids = sorted({r['path'] for r in selected})
        means = {}
        for key in selected[0]:
            if key.startswith(('pricing_', 'w2_')):
                means[key] = np.array([np.mean([r[key] for r in selected if r['path']==p]) for p in ids])
        def add(metric, values):
            output.append(dict(horizon=h, metric=metric, mean=float(values.mean()),
                se=float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else 0.0))
        for key, values in means.items():
            add(key, values)
        for metric, baselines in [('pricing', ('matched','reference','full')), ('w2', ('matched','reference'))]:
            for baseline in baselines:
                denominator = means[f'{metric}_{baseline}']
                skill = np.full(denominator.shape, np.nan)
                np.divide(means[f'{metric}_model'], denominator, out=skill, where=denominator>0)
                add(f'{metric}_skill_{baseline}', 100*(1-skill))
    return output


def write_summary(results, path):
    rows = summarize(results)
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('horizon','metric','mean','se'))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_structure(results, path):
    rows=[]
    for h in sorted({r['horizon'] for r in results['diagnostics']}):
        diagnostics=[r for r in results['diagnostics'] if r['horizon']==h]
        forecasts=[r for r in results['records'] if r['horizon']==h]
        rows.append(dict(horizon=h, cases=len(diagnostics), maturity_comparisons=len(forecasts),
            hankel_min=min(r['hankel_min'] for r in forecasts),
            calendar_pre=min(r['calendar_pre'] for r in diagnostics),
            calendar_post=min(r['calendar_post'] for r in diagnostics),
            repair_percent=100*np.mean([r['repair_active'] for r in diagnostics]),
            mass_residual=max(r['mass_residual'] for r in diagnostics),
            mean_residual=max(r['mean_residual'] for r in diagnostics)))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    return rows


def compare_models(repair, kernel, path):
    """Mean within-path relative error reduction of B against A."""
    key=lambda r:(r['path'],r['origin'],r['horizon'],r['maturity'])
    if {key(r) for r in repair['records']} != {key(r) for r in kernel['records']}:
        raise ValueError('Model comparisons require identical forecast cases.')
    rows=[]
    for h in sorted({r['horizon'] for r in repair['records']}):
        ids=sorted({r['path'] for r in repair['records']})
        for metric in ('pricing','w2'):
            a=np.array([np.mean([r[f'{metric}_model'] for r in repair['records'] if r['horizon']==h and r['path']==p]) for p in ids])
            b=np.array([np.mean([r[f'{metric}_model'] for r in kernel['records'] if r['horizon']==h and r['path']==p]) for p in ids])
            ratio=np.full_like(a,np.nan)
            np.divide(b,a,out=ratio,where=a>0)
            skill=100*(1-ratio)
            rows.append(dict(horizon=h,metric=f'{metric}_skill_B_vs_A',mean=float(skill.mean()),
                se=float(skill.std(ddof=1)/np.sqrt(len(skill))) if len(skill)>1 else 0.0))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=('horizon','metric','mean','se'))
        writer.writeheader();writer.writerows(rows)
    return rows
