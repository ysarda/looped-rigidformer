"""Training curves for the report: rollout error per epoch for every small run, the released model as a reference.

Reads the eval.txt files that training writes under exps/logs_multi. A resumed run spreads its epochs over
several run_* directories; later files win where they overlap.
    uv run python report/figures/make_curves.py [--step 1]
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(ROOT, 'exps', 'logs_multi')
RUNS = [
    ('Control', 'rigidformer_movia_small'),
    ('Looped v1', 'rigidformer_movia_small_looped'),
    ('Looped v2', 'rigidformer_movia_small_looped_v2/run_20261028_090234'),
    ('Re-lookup', 'rigidformer_movia_small_relookup'),
    ('Re-lookup, no noise', 'rigidformer_movia_small_relookup_nonoise'),
    ('Single pass', 'rigidformer_movia_small_1pass'),
    ('Substeps', 'rigidformer_movia_small_substeps'),
]
RELEASED = 'eval_A_20261013_231054_28332'
# same colour per run as make_metrics.py and make_losses.py
STYLE = {
    'Control': ('#3987e5', '-'), 'Looped v1': ('#d95926', '-'), 'Looped v2': ('#199e70', '-'),
    'Re-lookup': ('#d55181', '-'), 'Re-lookup, no noise': ('#d55181', ':'), 'Single pass': ('#9085e9', '-'),
    'Substeps': ('#898781', '--'),
}


def read(d, step):
    out = {}
    for f in sorted(glob.glob(os.path.join(LOGS, d, '**', 'eval.txt'), recursive=True)):
        for blk in re.split(r'={10,}\n(?=Epoch)', open(f).read()):
            m = re.match(r'Epoch (\d+) \| test \| step_size=(\d+)', blk)
            if not m or m[2] != str(step):
                continue
            part = blk.split('[Position RMSE]')[1].split('[')[0]
            out[int(m[1])] = {int(k): float(v) for k, v in re.findall(r'frame\s+(\d+): ([\d.]+)', part)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'curves.pdf'))
    a = ap.parse_args()
    score = lambda r: (r[200] + r[300] + r[400]) / 3
    rel = read(RELEASED, a.step)[0]
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for ax, (key, title) in zip(axes, [(100, 'Position RMSE at frame 100 (m)'), ('score', 'Score, mean RMSE at 200/300/400 (m)')]):
        for name, d in RUNS:
            r = read(d, a.step)
            if not r:
                continue
            ep = sorted(r)
            col, ls = STYLE[name]
            ax.plot(ep, [score(r[e]) if key == 'score' else r[e][key] for e in ep], lw=1.2, label=name, color=col,
                    ls=ls, marker='o' if len(ep) < 6 else None, ms=3)
        ax.axhline(score(rel) if key == 'score' else rel[key], color='k', ls=':', lw=1, label='Released (full size)')
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3, lw=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(a.out)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
