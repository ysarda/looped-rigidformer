"""Data of the website rollout viewer: one model's exported rollouts (scripts/export_rollouts.py) plus the ground truth.

Same format as scripts/build_demo_data.py, with two additions per scene: the ground truth pose of every physical frame
('gt', xyz + quaternion xyzw, z up), and the deepest floor penetration and object-object overlap of each step size's
rollout. Scenes are the busy ones (build_demo_data's motion cut) whose rollouts at --clean-steps overlap least, since
objects passing through each other is what looks wrong; ground truth itself overlaps by under 3 cm.

    python scripts/build_web_demo.py --rollouts exps/demo/v2 --scenes 6 --out ../website/assets/demo/data
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts'))
from build_demo_data import FRAME_RATE, MESHES, b64, load, select  # noqa: E402
from src.utils.rollout_render import collision_vertices, load_render_meshes  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def penetration(r, shapes, sizes):
    """Deepest point of any object below the floor (z = 0) over the rollout, from its collision vertices (m)."""
    deepest = 0.0
    for i, (s, z) in enumerate(zip(shapes, sizes)):
        v = float(z) * collision_vertices(MESHES, str(s))                                  # (V, 3)
        R = Rotation.from_quat(r['rotation'][:, i][:, [1, 2, 3, 0]]).as_matrix()          # (K, 3, 3)
        low = (np.einsum('kij,vj->kvi', R, v)[..., 2] + r['translation'][:, i, 2:3]).min()
        deepest = max(deepest, -float(low))
    return deepest


def inside(shape, p):
    """How far points p, in the frame of a unit MOVi-A shape (centred, z up), are inside it; negative outside."""
    if shape == 'sphere':
        return 0.5 - np.linalg.norm(p, axis=-1)
    if shape == 'cube':
        return (0.5 - np.abs(p)).min(-1)
    if shape == 'cylinder':
        return np.minimum(0.5 - np.linalg.norm(p[..., :2], axis=-1), 0.5 - np.abs(p[..., 2]))
    raise ValueError(f'no inside test for {shape}')


def overlap(translation, rotation, shapes, sizes):
    """Deepest collision vertex of any object inside another, over the rollout (m). rotation is wxyz."""
    K, n = translation.shape[:2]
    R = Rotation.from_quat(rotation.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(K, n, 3, 3)
    deepest = 0.0
    for a in range(n):
        world = np.einsum('kij,vj->kvi', R[:, a], float(sizes[a]) * collision_vertices(MESHES, str(shapes[a])))
        world += translation[:, a, None]
        for b in range(n):
            if b != a:
                local = np.einsum('kji,kvj->kvi', R[:, b], world - translation[:, b, None]) / float(sizes[b])
                deepest = max(deepest, float(sizes[b]) * float(inside(str(shapes[b]), local).max()))
    return deepest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rollouts', required=True, help='export folder')
    ap.add_argument('--name', default='MOVi-A')
    ap.add_argument('--data', default=os.path.join(REPO, 'datasets', 'MOVi-A'))
    ap.add_argument('--scenes', type=int, default=6)
    ap.add_argument('--max-penetration', type=float, default=0.02, help='m, at any step size')
    ap.add_argument('--clean-steps', type=int, nargs='+', default=[5, 10],
                    help='step sizes whose overlap ranks the scenes; step size 1 overlaps most in every scene')
    ap.add_argument('--exclude', nargs='*', default=[], help='scenes to leave out after looking at them')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    index = json.load(open(os.path.join(a.rollouts, 'index.json')))
    steps = index['step_sizes']

    # every busy scene, measured, then the ones that overlap least and stay out of the floor
    busy = [s for s in select(a.rollouts, index, a.data, len(index['scenes'])) if s not in a.exclude]
    measured = {}
    for scene in busy:
        first = load(a.rollouts, scene, steps[0])
        rollouts = {s: load(a.rollouts, scene, s) for s in steps}
        measured[scene] = (
            {s: penetration(r, first['shape'], first['size']) for s, r in rollouts.items()},
            {s: overlap(r['translation'], r['rotation'], first['shape'], first['size']) for s, r in rollouts.items()})
    ok = [s for s in busy if max(measured[s][0].values()) <= a.max_penetration]
    chosen = sorted(ok, key=lambda s: max(measured[s][1][c] for c in a.clean_steps))[:a.scenes]
    for scene in chosen:
        depth, over = measured[scene]
        print(f'  {scene}: overlap ' + ', '.join(f'ss{s} {d * 100:.1f} cm' for s, d in over.items())
              + '; floor ' + ', '.join(f'ss{s} {d * 100:.1f} cm' for s, d in depth.items()))
    chosen = [(s, *measured[s]) for s in chosen]

    os.makedirs(a.out, exist_ok=True)
    out = {'name': a.name, 'frame_rate': FRAME_RATE, 'context_frames': index['warmup_frames'], 'step_sizes': steps,
           'checkpoint_sha256': index['checkpoint_sha256'], 'scenes': []}
    shapes = set()
    for scene, depth, over in chosen:
        first = load(a.rollouts, scene, steps[0])
        objects = [{'shape': str(s), 'size': round(float(z), 6), 'material': str(m)}
                   for s, z, m in zip(first['shape'], first['size'], first['material'])]
        shapes |= {o['shape'] for o in objects}
        rollouts = {}
        for step in steps:
            r = load(a.rollouts, scene, step)
            pose = np.concatenate([r['translation'], r['rotation'][..., [1, 2, 3, 0]]], -1).astype(np.float32)
            rollouts[str(step)] = {'frames': int(len(pose)), 'first_frame': int(r['frame'][0]), 'pose': b64(pose),
                                   'floor_penetration': round(depth[step], 4), 'overlap': round(over[step], 4)}
        traj = np.load(os.path.join(a.data, scene, 'vis_traj.npy'))[0]                    # (T, n, 7), quaternion wxyz
        gt = np.concatenate([traj[..., :3], traj[..., [4, 5, 6, 3]]], -1).astype(np.float32)
        out['scenes'].append({'id': scene, 'objects': objects, 'rollouts': rollouts,
                              'gt': {'frames': int(len(gt)), 'pose': b64(gt)}})
    path = os.path.join(a.out, f'{a.name.lower()}.json')
    json.dump(out, open(path, 'w'), separators=(',', ':'))

    meshes = {}
    for s, (V, N, F) in sorted(load_render_meshes(MESHES, sorted(shapes)).items()):
        meshes[s] = {'position': b64(V.astype(np.float32)), 'normal': b64(np.round(N * 127).astype(np.int8)),
                     'index': b64(F.astype(np.uint16 if len(V) < 65536 else np.uint32)),
                     'index_type': 'uint16' if len(V) < 65536 else 'uint32',
                     'radius': round(float(np.linalg.norm(V, axis=1).max()), 6)}
    json.dump(meshes, open(os.path.join(a.out, 'meshes.json'), 'w'), separators=(',', ':'))
    json.dump({'datasets': [{'name': a.name, 'file': os.path.basename(path), 'scenes': [s for s, _, _ in chosen]}]},
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(f'{len(chosen)} scenes -> {path} ({os.path.getsize(path) / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
