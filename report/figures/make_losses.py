"""Training-loss figure for the report, from the cache that extract_losses.py writes.

Left: training loss per epoch. Right: each epoch's end-of-epoch training loss against that epoch's test score, to
show how loosely the two are related.
    uv run python report/figures/make_losses.py [--png]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from make_metrics import read_blocks

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_PER_EPOCH = 452160
# name in losses.json, log directory, training batch size, colour, line style
RUNS = [
    ('Control', 'rigidformer_movia_small', 16, '#3987e5', '-'),
    ('Looped v1', 'rigidformer_movia_small_looped', 16, '#d95926', '-'),
    ('Looped v2', 'rigidformer_movia_small_looped_v2/run_20261028_090234', 16, '#199e70', '-'),
    ('Single pass', 'rigidformer_movia_small_1pass', 16, '#9085e9', '-'),
    ('Re-lookup', 'rigidformer_movia_small_relookup', 16, '#d55181', '-'),
    ('Re-lookup, no noise', 'rigidformer_movia_small_relookup_nonoise', 16, '#d55181', ':'),
    ('Substeps', 'rigidformer_movia_small_substeps', 12, '#898781', '--'),
]


def smooth(y, k=9):
    """Running median: the per-bin medians still carry a few spikes from bad batches."""
    y = np.asarray(y)
    pad = np.pad(y, k // 2, mode='reflect')  # 'edge' repeats the last, partial bin and bends the tail
    return np.array([np.median(pad[i:i + k]) for i in range(len(y))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--png', action='store_true')
    a = ap.parse_args()
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
    data = json.load(open(os.path.join(HERE, 'data', 'losses.json')))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True)
    for name, d, batch, col, ls in RUNS:
        r = data[name]
        ep = np.array(r['step']) / (SAMPLES_PER_EPOCH / batch)
        loss = smooth(r['loss'])
        axes[0].plot(ep, loss, color=col, ls=ls, lw=1.1, label=name)
        blocks = read_blocks(d)
        xs, ys = [], []
        for e, blk in sorted(blocks.items()):
            m = (ep >= e + 0.9) & (ep < e + 1)
            if m.any():
                xs.append(np.median(np.array(r['loss'])[m]))
                ys.append(np.mean([blk['pos'][f] for f in (200, 300, 400)]))
        # line style is invisible on a scatter, so the no-noise run, which shares re-lookup's colour, gets hollow markers
        hollow = ls == ':'
        axes[1].plot(xs, ys, color=col, ls='none', marker='o', ms=3.2 if hollow else 2.8, alpha=0.85,
                     mfc='none' if hollow else col, mew=0.8, label=name if name.startswith('Re-lookup') else None)
    axes[0].set_yscale('log')
    axes[0].set_xlabel('epoch')
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_title('Training loss')
    axes[0].legend(frameon=False, fontsize=6.2, ncol=2)
    axes[1].set_xscale('log')
    axes[1].set_xlabel('training loss at the end of the epoch')
    axes[1].set_title('Test score (m) against training loss')
    axes[1].set_ylabel('score at that epoch')
    axes[1].legend(frameon=False, fontsize=6.2, loc='upper left', handletextpad=0.2)
    for ax in axes:
        ax.grid(alpha=0.3, lw=0.5)
    out = os.path.join(HERE, 'losses.pdf')
    fig.savefig(out)
    if a.png:
        fig.savefig(out[:-4] + '.png', dpi=160)
    print('wrote', out)


if __name__ == '__main__':
    main()
