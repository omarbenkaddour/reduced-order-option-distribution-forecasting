"""Simulate, train, and evaluate the atomic option-distribution models."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from atomic_forecasting.artifacts import save_artifact, load_artifact
from atomic_forecasting.config import Config, quick_config
from atomic_forecasting.simulation import simulate_panel, simulate_path
from atomic_forecasting.training import train_panel
from atomic_forecasting.evaluation import evaluate_panel, write_summary, write_structure, compare_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('simulate','train','evaluate','all','check'))
    parser.add_argument('--output', type=Path, default=Path('outputs/paper'))
    parser.add_argument('--quick', action='store_true', help='Small workflow check, not the paper experiment.')
    parser.add_argument('--mode', choices=('A','B','both'), default='both')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--independent', action='store_true', help='Evaluate against an independent inner simulation seed.')
    args = parser.parse_args()
    if args.stage == 'check':
        from atomic_forecasting.checks import run_checks
        run_checks()
        return
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output/'experiment'
    if args.stage in ('simulate','all'):
        if data_path.with_suffix('.json').exists():
            raise FileExistsError('Experiment exists; choose a new --output or run train/evaluate.')
        cfg = replace(quick_config() if args.quick else Config(), seed=args.seed)
        print(f'Simulating {cfg.n_train_paths}+{cfg.n_val_paths}+{cfg.n_test_paths} paths, J={cfg.J}', flush=True)
        train, val, test = simulate_panel(cfg)
        experiment = dict(cfg=asdict(cfg), train=train, val=val, test=test)
        save_artifact(experiment, data_path)
    else:
        experiment = load_artifact(data_path)
        cfg = Config(**experiment['cfg'])
    modes = ('A','B') if args.mode == 'both' else (args.mode,)
    for mode in modes:
        checkpoint_path = args.output/f'model_{mode}'
        if args.stage in ('train','all'):
            if checkpoint_path.with_suffix('.json').exists():
                raise FileExistsError(f'Model {mode} exists; choose a fresh output directory.')
            params, selection = train_panel(experiment['train'], experiment['val'], cfg,
                np.random.default_rng(cfg.seed), mode=mode)
            save_artifact(dict(cfg=asdict(cfg), mode=mode, params=params, selection=selection), checkpoint_path)
        if args.stage in ('evaluate','all'):
            checkpoint = load_artifact(checkpoint_path)
            if checkpoint['cfg'] != experiment['cfg'] or checkpoint['mode'] != mode:
                raise ValueError('Checkpoint and experiment configurations differ.')
            targets = None
            if args.independent:
                start = 100 + cfg.n_train_paths + cfg.n_val_paths
                targets = [simulate_path(cfg, start+i, inner_seed=cfg.inner_seed+999)
                    for i in range(cfg.n_test_paths)]
            results = evaluate_panel(experiment['test'], cfg, checkpoint['params'], mode, targets)
            suffix = '_independent' if args.independent else ''
            save_artifact(dict(cfg=asdict(cfg), mode=mode, **results), args.output/f'evaluation_{mode}{suffix}')
            write_summary(results, args.output/f'summary_{mode}{suffix}.csv')
            write_structure(results, args.output/f'structure_{mode}{suffix}.csv')
            print(f'Mode {mode}: {len(results["records"])} comparisons saved.', flush=True)

    if args.stage in ('evaluate','all') and args.mode == 'both':
        suffix = '_independent' if args.independent else ''
        repair = load_artifact(args.output/f'evaluation_A{suffix}')
        kernel = load_artifact(args.output/f'evaluation_B{suffix}')
        if repair['cfg'] != kernel['cfg']:
            raise ValueError('Model comparison configurations differ.')
        compare_models(repair, kernel, args.output/f'comparison{suffix}.csv')


if __name__ == '__main__':
    main()
