"""Substep targets for a looped decoder's supervised passes (data.random_step_size.substep_targets):
- the loader returns, for each step of a clip, the true frames k/K of the way through it, in the clip's object order
  and with the clip's padding, and the full step itself when K does not divide the step;
- the loss batch gives pass k of K the frames k/K of the way, and the last pass the clip;
- the constant-acceleration fraction rule is Verlet at f = 1 and exact for a constant-acceleration path."""
import json
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
DATA = os.path.join(REPO, 'datasets', 'MOVi-A')


def _dataset(tmp_path, step_sizes, K=5, **kw):
    from src.data.multi_dataloader import MultiObjectDynamics
    names = json.load(open(os.path.join(REPO, 'dataset_split_MoviA_1200.json')))['train_datasets'][:2]
    split = tmp_path / 'split.json'
    split.write_text(json.dumps({'train_datasets': names, 'val_datasets': [], 'test_datasets': []}))
    return MultiObjectDynamics(
        data_path=DATA, sequence_length=8, stride=1, skip_step_size=1, split='train', split_file=str(split),
        skip_first_frames=2, max_vertices_per_object=None, max_objects_per_frame=16, anchor_k=4,
        random_step_size={'enable': True, 'step_sizes': step_sizes, 'substep_targets': K},
        augmentation={'object_permutation': {'enable': False}}, **kw)


def _frame(ds, sample, frame_id):
    from pathlib import Path
    objs = ds._load_frame_objects(Path(DATA) / sample['dataset_name'] / f'frame_{frame_id:05d}')
    return objs


@pytest.mark.skipif(not os.path.isdir(DATA), reason='MOVi-A data not available')
def test_loader_gives_the_true_frames_k_over_K_through_each_step(tmp_path):
    ds = _dataset(tmp_path, [10])
    np.random.seed(0)
    s = ds[0]
    ids = s['frame_ids'].numpy()
    assert (np.diff(ids) == 10).all() and bool(s['substep_active'])
    sub = s['substep_positions']
    assert sub.shape[:2] == (4, 8) and sub.shape[2:] == s['obj_positions'].shape[1:]
    for k in range(1, 5):
        torch.testing.assert_close(sub[k - 1, 0], s['obj_positions'][0])
        for i in (1, 4, 7):
            objs = _frame(ds, s, int(ids[i - 1]) + 2 * k)
            for o, V in enumerate(objs):
                torch.testing.assert_close(sub[k - 1, i, o, :V.shape[0]], torch.from_numpy(V))


@pytest.mark.skipif(not os.path.isdir(DATA), reason='MOVi-A data not available')
def test_a_step_K_does_not_divide_keeps_the_full_step_and_padding_stays_padding(tmp_path):
    ds = _dataset(tmp_path, [1])
    s = ds[0]
    assert not bool(s['substep_active'])
    for k in range(4):
        assert torch.equal(s['substep_positions'][k], s['obj_positions'])


@pytest.mark.skipif(not os.path.isdir(DATA), reason='MOVi-A data not available')
def test_permuted_objects_permute_their_substep_frames_too(tmp_path):
    ds = _dataset(tmp_path, [10])
    np.random.seed(1)
    plain = ds[0]
    ds.permute_enabled, ds.permute_prob = True, 1.0
    np.random.seed(1)
    s = ds[0]
    perm = np.asarray(s['permutation'])
    assert (perm != np.arange(len(perm))).any()
    torch.testing.assert_close(s['substep_positions'], plain['substep_positions'][:, :, perm])


def test_collate_pads_substep_frames_like_the_clip():
    from src.data.multi_dataloader import make_collate_fn, PADDING_VALUE

    def sample(n, v):
        pos = torch.randn(8, n, v, 3)
        return {'obj_positions': pos, 'valid_obj_mask': torch.ones(n, dtype=torch.bool),
                'valid_vtx_mask': torch.ones(8, n, v, dtype=torch.bool), 'ref_obj_positions': pos[0],
                'dt': torch.tensor(1.0), 'substep_positions': torch.randn(4, 8, n, v, 3),
                'substep_active': torch.tensor(True)}
    a, b = sample(3, 5), sample(2, 7)
    out = make_collate_fn(16, None)([a, b])
    assert out['substep_positions'].shape == (2, 4, 8, 16, 7, 3)
    torch.testing.assert_close(out['substep_positions'][1, :, :, :2, :7], b['substep_positions'])
    assert (out['substep_positions'][0, :, :, 3:] == PADDING_VALUE).all()
    assert out['substep_active'].tolist() == [True, True]


def test_loss_batch_gives_pass_k_the_frames_k_over_K_through():
    from src.models.looped_decoder import repeat_batch_for_passes
    B, K = 3, 4
    batch = {'obj_positions': torch.randn(B, 8, 2, 5, 3), 'substep_positions': torch.randn(B, K - 1, 8, 2, 5, 3),
             'valid_obj_mask': torch.ones(B, 2, dtype=torch.bool)}
    out = repeat_batch_for_passes(batch, {'obj_positions_norm': torch.zeros(K * B, 1)})
    for k in range(K - 1):
        torch.testing.assert_close(out['target_positions'][k * B:(k + 1) * B], batch['substep_positions'][:, k])
    torch.testing.assert_close(out['target_positions'][(K - 1) * B:], batch['obj_positions'])
    torch.testing.assert_close(out['obj_positions'][:B], batch['obj_positions'])           # inputs stay the clip


def _fraction_rule(prev, curr, a, f):
    # the rule in CUT3RDynamicsModel.forward under substep targets
    return curr + f * (curr - prev) + 0.5 * f * (1 + f) * a


def test_fraction_rule_is_verlet_at_one_and_exact_for_constant_acceleration():
    x0, v, a = torch.randn(3), torch.randn(3), torch.randn(3)        # x(t) = x0 + v t + a t^2 / 2, step 1
    x = lambda t: x0 + v * t + 0.5 * a * t * t
    torch.testing.assert_close(_fraction_rule(x(-1.0), x(0.0), a, 1.0), 2 * x(0.0) - x(-1.0) + a)
    for f in (0.2, 0.5, 0.8):
        torch.testing.assert_close(_fraction_rule(x(-1.0), x(0.0), a, f), x(f))
