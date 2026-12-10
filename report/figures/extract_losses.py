"""Bin each run's per-iteration training loss from TensorBoard into report/figures/data/losses.json.

The event files hold about 500k points per run and take minutes to parse, so the plot reads this cache instead.
A resumed run spreads over several event files; later files win where their steps overlap.
    uv run python report/figures/extract_losses.py
"""
import glob
import json
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, '..', '..', 'exps', 'logs_multi')
RUNS = {
    'Control': 'rigidformer_movia_small',
    'Looped v1': 'rigidformer_movia_small_looped',
    'Looped v2': 'rigidformer_movia_small_looped_v2/run_20261028_090234',
    'Single pass': 'rigidformer_movia_small_1pass',
    'Re-lookup': 'rigidformer_movia_small_relookup',
    'Re-lookup, no noise': 'rigidformer_movia_small_relookup_nonoise',
    'Substeps': 'rigidformer_movia_small_substeps',
    'Full-size v2': 'rigidformer_movia_full_looped_v2',
}
BIN = 1000


def main():
    out = {}
    for name, d in RUNS.items():
        loss, evals = {}, {}
        for f in sorted(glob.glob(os.path.join(LOGS, d, '**', 'events*'), recursive=True)):
            ea = EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            tags = ea.Tags()['scalars']
            if 'train/loss' in tags:
                loss.update({e.step: e.value for e in ea.Scalars('train/loss')})
            if 'metrics/p_rmse_@200/s=1' in tags:
                evals.update({e.step: e.value for e in ea.Scalars('metrics/p_rmse_@200/s=1')})
        steps = np.array(sorted(loss))
        vals = np.array([loss[s] for s in steps])
        keep = np.isfinite(vals)
        steps, vals = steps[keep], vals[keep]
        b = steps // BIN
        edges = np.flatnonzero(np.diff(b)) + 1
        out[name] = {
            'step': [int(s[len(s) // 2]) for s in np.split(steps, edges)],
            # median, because a handful of exploding batches per bin would otherwise set the mean
            'loss': [float(np.median(v)) for v in np.split(vals, edges)],
            'eval_steps': sorted(int(s) for s in evals),
        }
        print(f'{name}: {len(steps)} iterations, {len(out[name]["step"])} bins, eval steps {out[name]["eval_steps"][:3]}...',
              flush=True)
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, 'data', 'losses.json'), 'w'))


if __name__ == '__main__':
    main()
