"""Metric figures for the report.

horizon.pdf: test-set position and rotation error against rollout frame, for each run's best epoch (lowest score at
step 1) and the released model.
paired.pdf: validation score and frame-100 error of the parameter-matched models, as differences from looped v2 at
T = 4 with 95% paired bootstrap intervals over the 120 scenes. The per-scene errors in data/val_*.npz come from the
rollout analysis of each model's best checkpoint.
    uv run python report/figures/make_metrics.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, '..', '..', 'exps', 'logs_multi')
RUNS = [
    ('Control', 'rigidformer_movia_small', '#3987e5', '-'),
    ('Looped v1', 'rigidformer_movia_small_looped', '#d95926', '-'),
    ('Looped v2', 'rigidformer_movia_small_looped_v2/run_20261028_090234', '#199e70', '-'),
    ('Single pass', 'rigidformer_movia_small_1pass', '#9085e9', '-'),
    ('Re-lookup', 'rigidformer_movia_small_relookup', '#d55181', '-'),
    ('Substeps', 'rigidformer_movia_small_substeps', '#898781', '--'),
    ('Released (full size)', 'eval_A_20261013_231054_28332', '#000000', ':'),
]


def read_blocks(d, step=1):
    """{epoch: {'pos': {frame: m}, 'rot': {frame: deg}}} from a run's eval.txt test blocks; later files win."""
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, d, '**', 'eval.txt'), recursive=True)):
        for blk in re.split(r'={10,}\n(?=Epoch)', open(f, errors='replace').read()):
            m = re.match(r'Epoch (\d+) \| test \| step_size=(\d+)', blk)
            if not m or m[2] != str(step):
                continue
            rec = {}
            for sec, key in (('Position RMSE', 'pos'), ('Rotation Error', 'rot')):
                part = blk.split('[' + sec + ']')[1].split('[')[0]
                rec[key] = {int(k): float(v) for k, v in re.findall(r'frame\s+(\d+): ([\d.]+)', part)}
            out[int(m[1])] = rec
    return out


def horizon(path):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.5), constrained_layout=True)
    for name, d, col, ls in RUNS:
        blocks = read_blocks(d)
        if not blocks:
            continue
        best = min(blocks, key=lambda e: sum(blocks[e]['pos'][f] for f in (200, 300, 400)))
        for ax, key in zip(axes, ('pos', 'rot')):
            fr = sorted(blocks[best][key])
            ax.plot(fr, [blocks[best][key][f] for f in fr], color=col, ls=ls, lw=1.3, marker='o', ms=2.5,
                    label=name if name.startswith('Released') else f'{name} (ep. {best})')
    axes[0].set_title('Position RMSE (m)')
    axes[1].set_title('Rotation error (degrees)')
    for ax in axes:
        ax.set_xlabel('rollout frame')
        ax.grid(alpha=0.3, lw=0.5)
        ax.axvspan(0, 90, color='#999999', alpha=0.08, lw=0)
    # log scale: the frame-100 differences that matter most are invisible next to the frame-400 errors otherwise
    axes[0].set_yscale('log')
    for ax in axes:
        ax.text(45, 0.97, 'before\ncontact', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=6.5,
                color='#555555')
    axes[1].legend(frameon=False, fontsize=6.5, loc='lower right')
    fig.savefig(path)
    return fig


def paired(path):
    names = [('control', 'Control (4 layers)'), ('onepass', 'Single pass'), ('v2_T1', 'Looped v2, $T=1$')]
    ref = np.load(os.path.join(HERE, 'data', 'val_v2_T4.npz'))
    fr = list(ref['frames'])
    score = lambda z: z['scene_rmse'][:, [fr.index(200), fr.index(300), fr.index(400)]].mean(1)
    at100 = lambda z: z['scene_rmse'][:, fr.index(100)]
    idx = np.random.default_rng(0).integers(0, len(ref['scene_names']), size=(10000, len(ref['scene_names'])))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 1.7), constrained_layout=True, sharey=True)
    for ax, (fn, title) in zip(axes, ((score, 'Score (mean RMSE at 200/300/400)'), (at100, 'RMSE at frame 100'))):
        for i, (key, label) in enumerate(names):
            z = np.load(os.path.join(HERE, 'data', f'val_{key}.npz'))
            assert (z['scene_names'] == ref['scene_names']).all()
            d = fn(z) - fn(ref)
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            ax.errorbar(d.mean(), i, xerr=[[d.mean() - lo], [hi - d.mean()]], fmt='o', ms=4, color='#222222',
                        capsize=2.5, lw=1)
        ax.axvline(0, color='#199e70', lw=1)
        ax.set_title(title)
        ax.set_xlabel('difference from looped v2 at $T=4$ (m)')
        ax.grid(axis='x', alpha=0.3, lw=0.5)
    axes[0].set_yticks(range(len(names)), [n for _, n in names])
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[0].invert_yaxis()
    fig.savefig(path)
    return fig


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', action='store_true')
    a = ap.parse_args()
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
    for name, fn in (('horizon', horizon), ('paired', paired)):
        fig = fn(os.path.join(HERE, f'{name}.pdf'))
        if a.png:
            fig.savefig(os.path.join(HERE, f'{name}.png'), dpi=160)
        print('wrote', name)


if __name__ == '__main__':
    main()
