"""Data of the website rollout viewer: one model's exported rollouts (scripts/export_rollouts.py) plus the ground truth.

Same format as scripts/build_demo_data.py, whose scene selection it reuses, with two additions per scene: the ground
truth pose of every physical frame ('gt', xyz + quaternion xyzw, z up), and the deepest floor penetration of each
step size's rollout, used to skip scenes where predicted objects visibly sink into the floor.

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rollouts', required=True, help='export folder')
    ap.add_argument('--name', default='MOVi-A')
    ap.add_argument('--data', default=os.path.join(REPO, 'datasets', 'MOVi-A'))
    ap.add_argument('--scenes', type=int, default=6)
    ap.add_argument('--max-penetration', type=float, default=0.02, help='m, at any step size')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    index = json.load(open(os.path.join(a.rollouts, 'index.json')))
    steps = index['step_sizes']

    # rank every busy scene, then keep the best ones that stay out of the floor
    ranked = select(a.rollouts, index, a.data, len(index['scenes']))
    chosen = []
    for scene in ranked:
        first = load(a.rollouts, scene, steps[0])
        depth = {s: penetration(load(a.rollouts, scene, s), first['shape'], first['size']) for s in steps}
        ok = max(depth.values()) <= a.max_penetration
        print(f'  {scene}: floor penetration ' + ', '.join(f'ss{s} {d * 100:.1f} cm' for s, d in depth.items())
              + ('' if ok else '  (skipped)'))
        if ok:
            chosen.append((scene, depth))
        if len(chosen) == a.scenes:
            break

    os.makedirs(a.out, exist_ok=True)
    out = {'name': a.name, 'frame_rate': FRAME_RATE, 'context_frames': index['warmup_frames'], 'step_sizes': steps,
           'checkpoint_sha256': index['checkpoint_sha256'], 'scenes': []}
    shapes = set()
    for scene, depth in chosen:
        first = load(a.rollouts, scene, steps[0])
        objects = [{'shape': str(s), 'size': round(float(z), 6), 'material': str(m)}
                   for s, z, m in zip(first['shape'], first['size'], first['material'])]
        shapes |= {o['shape'] for o in objects}
        rollouts = {}
        for step in steps:
            r = load(a.rollouts, scene, step)
            pose = np.concatenate([r['translation'], r['rotation'][..., [1, 2, 3, 0]]], -1).astype(np.float32)
            rollouts[str(step)] = {'frames': int(len(pose)), 'first_frame': int(r['frame'][0]), 'pose': b64(pose),
                                   'floor_penetration': round(depth[step], 4)}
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
    json.dump({'datasets': [{'name': a.name, 'file': os.path.basename(path), 'scenes': [s for s, _ in chosen]}]},
              open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(f'{len(chosen)} scenes -> {path} ({os.path.getsize(path) / 1e6:.2f} MB)')


if __name__ == '__main__':
    main()
