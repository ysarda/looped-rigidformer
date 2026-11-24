"""src/models/relookup.py: geometry re-lookup between looped decoder passes, and rigid input noise."""
import pytest
import torch

from src.models.looped_decoder import LoopedDecoder
from src.models.relookup import (NUM_FEATURES, RelookupEmbedding, _horn_rotation, _kabsch, _rotvec_to_matrix,
                                 contact_vectors, nearest_other_object, provisional_features, rigid_input_noise)

D, NQ = 64, 4
KW = dict(state_dim=D, num_layers=4, num_heads=1, dropout=0.0, num_register_tokens=4, rope_set_aggregation=True,
          rope_dim=48, dim_per_coord_multi=4, layer_indices_to_save={0, 1, 2, 4}, elementwise_gate=True,
          state_update_enabled=False, objects_self_attention=True, block_attn_res=False, film_conditioning=True)
LOOP = dict(train_min_iterations=1, train_max_iterations=6, eval_iterations=4, readout='last', normalize=True)


def _scene(B=2, N=3, V=12, seed=0):
    """Three objects a little above the ground, each moving rigidly over prev, curr, next; object 2 of sample 1 is
    padding, and the last two vertices of every object are padding."""
    g = torch.Generator().manual_seed(seed)
    shape = torch.randn(B, N, V, 3, generator=g) * 0.05
    frames = []
    for k in range(3):
        R = _rotvec_to_matrix(torch.full((B, N, 3), 0.02 * k))
        t = torch.tensor([0.0, 0.0, 0.08]) + torch.arange(N).view(1, N, 1) * torch.tensor([0.12, 0, 0]) \
            + torch.tensor([0.003, -0.002, -0.004]) * k + torch.tensor([0, 0, -1.7e-4]) * k ** 2
        frames.append(torch.einsum('bnij,bnvj->bnvi', R, shape) + t.unsqueeze(2))
    vtx = torch.ones(B, N, V, dtype=torch.bool)
    vtx[..., -2:] = False
    obj = torch.ones(B, N, dtype=torch.bool)
    obj[1, 2] = False
    vtx[1, 2] = False
    anchors = torch.stack([torch.tensor([0, 3, 6, 9])] * N).expand(B, N, NQ)
    return frames, vtx, obj, anchors


def _brute_nearest(pos, vtx, obj):
    B, N, V, _ = pos.shape
    out = torch.zeros_like(pos)
    for b in range(B):
        for i in range(N):
            others = [pos[b, j][vtx[b, j]] for j in range(N) if j != i and obj[b, j]]
            ref = torch.cat(others)
            for v in range(V):
                d = (ref - pos[b, i, v]).norm(dim=-1)
                out[b, i, v] = ref[d.argmin()] - pos[b, i, v]
    return out


def test_nearest_other_object_is_the_nearest_valid_vertex_of_another_object():
    (pos, _, _), vtx, obj, _ = _scene()
    got = nearest_other_object(pos, vtx, obj)
    want = _brute_nearest(pos, vtx, obj)
    m = vtx & obj.unsqueeze(-1)
    torch.testing.assert_close(got[m], want[m])


def test_graph_safe_rotation_matches_svd_kabsch_for_flat_and_large_rotations():
    g = torch.Generator().manual_seed(4)
    src = torch.randn(512, 4, 3, generator=g) * torch.tensor([0.1, 0.05, 0.005])     # nearly flat anchor sets
    R0 = _rotvec_to_matrix(torch.randn(512, 3, generator=g) * 1.5)
    dst = src @ R0.transpose(1, 2) + 1e-5 * torch.randn(src.shape, generator=g)
    R_svd, _ = _kabsch(src, dst)
    H = (src - src.mean(1, keepdim=True)).transpose(1, 2) @ (dst - dst.mean(1, keepdim=True))
    R = _horn_rotation(H)
    torch.testing.assert_close(R, R_svd, atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.det(R), torch.ones(512), atol=1e-5, rtol=0)


def test_contact_vector_takes_the_ground_when_it_is_closer():
    (pos, _, _), vtx, obj, _ = _scene()
    pos = pos.clone()
    pos[0, 0, 0] = torch.tensor([0.0, 0.0, -0.001])           # just under the ground, far from the others
    c = contact_vectors(pos, vtx, obj)
    torch.testing.assert_close(c[0, 0, 0], torch.tensor([0.0, 0.0, 0.001]))
    assert (c[~vtx] == 0).all()


@pytest.mark.parametrize('s', [1.0, 5.0])
def test_provisional_state_of_the_true_acceleration_is_the_true_next_frame(s):
    (prev, curr, nxt), vtx, obj, anchors = _scene()
    idx = anchors.unsqueeze(-1).expand(-1, -1, -1, 3)
    accel = torch.gather(nxt - 2 * curr + prev, 2, idx) / s ** 2
    f = provisional_features(accel, curr, prev, anchors, vtx, obj, torch.full((2,), s))
    assert f.shape == (2, 3, 12, NUM_FEATURES)
    m = vtx & obj.unsqueeze(-1)
    contact = contact_vectors(nxt, vtx, obj)
    torch.testing.assert_close(f[..., :3][m], 10 * contact[m], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(f[..., 3:6][m], 100 * ((nxt - curr) / s)[m], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(f[..., 6:][m], 1000 * ((nxt - 2 * curr + prev) / s ** 2)[m], atol=1e-3, rtol=1e-3)
    assert (f[~m] == 0).all()


def test_embedding_starts_at_zero_and_gives_padding_nothing():
    net = RelookupEmbedding(D)
    feats = torch.randn(2, 3, 12, NUM_FEATURES)
    _, vtx, obj, _ = _scene()
    vtx = vtx & obj.unsqueeze(-1)
    assert (net(feats, vtx) == 0).all()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.1 * torch.randn_like(p))
    out = net(feats, vtx)
    assert (out[1, 2] == 0).all() and (out[0, 0] != 0).any()
    feats2 = feats.clone()
    feats2[~vtx] = 123.0                                       # padding vertices do not matter
    torch.testing.assert_close(net(feats2, vtx), out)


def _decoder(**loop):
    torch.manual_seed(0)
    m = LoopedDecoder(**KW, loop=dict(LOOP, **loop))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if not n.startswith('relookup_net'):
                p.add_(0.05 * torch.randn_like(p))
    return m.eval()


def _inputs(B=2, N=3):
    g = torch.Generator().manual_seed(1)
    return (None, torch.randn(B, N, D, generator=g)), dict(
        obj_anchor_pos=torch.randn(B, N, NQ * 3, generator=g), time_features=torch.rand(B, 2, generator=g))


def _fn(calls):
    g = torch.Generator().manual_seed(2)
    feats = torch.randn(2, 3, 12, NUM_FEATURES, generator=g)
    vtx = torch.ones(2, 3, 12, dtype=torch.bool)

    def fn(tokens):
        calls.append(tokens)
        return feats * tokens.mean(), vtx                      # depends on the pass it is shown
    return fn


@pytest.mark.parametrize('T', [1, 2, 4])
def test_untrained_relookup_leaves_the_loop_unchanged(T):
    plain, rl = _decoder(eval_iterations=T), _decoder(eval_iterations=T, relookup=True)
    rl.load_state_dict(plain.state_dict(), strict=False)
    calls = []
    rl.relookup_fn = _fn(calls)
    args, kw = _inputs()
    with torch.no_grad():
        _, a = plain(*args, **kw)
        _, b = rl(*args, **kw)
    torch.testing.assert_close(a[-1], b[-1])
    assert len(calls) == T - 1


def test_each_later_pass_gets_the_embedded_geometry_of_the_previous_pass_on_its_object_tokens():
    T = 3
    m = _decoder(eval_iterations=T, relookup=True)
    with torch.no_grad():
        for p in m.relookup_net.parameters():
            p.add_(0.1 * torch.randn_like(p))
    calls, ins, outs = [], [], []
    m.relookup_fn = _fn(calls)
    h1 = m.shared_layer.register_forward_pre_hook(lambda mod, a: ins.append(a[1]))
    h2 = m.shared_layer.register_forward_hook(lambda mod, a, o: outs.append(o[1]))
    args, kw = _inputs()
    with torch.no_grad():
        m(*args, **kw)
    h1.remove(); h2.remove()
    r = m.num_register_tokens
    for k in (1, 2):
        torch.testing.assert_close(calls[k - 1], m.obs_norm(outs[k - 1][:, r:]))
        feats, vtx = _fn([])(calls[k - 1])                      # a fresh callback gives the same features
        base = m.loop_norm(outs[k - 1]) + ins[0]
        torch.testing.assert_close(ins[k][:, :r], base[:, :r])
        torch.testing.assert_close(ins[k][:, r:], base[:, r:] + m.relookup_net(feats, vtx))


def test_relookup_without_a_callback_is_an_error_and_needs_the_last_readout():
    m = _decoder(eval_iterations=2, relookup=True)
    args, kw = _inputs()
    with pytest.raises(RuntimeError, match='callback'):
        m(*args, **kw)
    with pytest.raises(ValueError, match='relookup'):
        LoopedDecoder(**dict(KW, block_attn_res=True), loop=dict(LOOP, readout='slots', normalize=False, relookup=True))


def _clip(B=3, T=6, N=4, V=10):
    g = torch.Generator().manual_seed(3)
    pos = torch.randn(B, T, N, V, 3, generator=g) * 0.1 + torch.linspace(0, 0.05, T).view(1, T, 1, 1, 1)
    vtx = torch.ones(B, T, N, V, dtype=torch.bool)
    vtx[..., -3:] = False
    obj = torch.ones(B, N, dtype=torch.bool)
    obj[0, 3] = False
    return pos, vtx, obj


def test_rigid_noise_moves_each_object_rigidly_by_one_offset_for_the_whole_clip():
    pos, vtx, obj = _clip()
    torch.manual_seed(0)
    noisy, delta = rigid_input_noise(pos, vtx, obj, 0.01, 0.05, 1.0)
    torch.testing.assert_close(noisy - pos, delta)
    B, T, N, V, _ = pos.shape
    for b in range(B):
        for o in range(N):
            m = vtx[b, 0, o]
            if not obj[b, o]:
                assert (delta[b, :, o] == 0).all()
                continue
            x, y = pos[b, :, o][:, m], noisy[b, :, o][:, m]
            torch.testing.assert_close(torch.cdist(x, x), torch.cdist(y, y), atol=1e-5, rtol=1e-5)  # rigid
            shift = y.mean(1) - x.mean(1)                                    # centroid offset, the same each frame
            torch.testing.assert_close(shift, shift[:1].expand_as(shift), atol=1e-6, rtol=0)
            assert shift[0].norm() > 0
            # the same rotation in every frame: relative to the centroid, y_t = R x_t
            xc, yc = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
            Rt = torch.linalg.lstsq(xc[0], yc[0]).solution
            for t in range(T):
                torch.testing.assert_close(xc[t] @ Rt, yc[t], atol=1e-5, rtol=1e-5)
    assert (delta[~vtx] == 0).all()


def test_rigid_noise_with_probability_zero_changes_nothing():
    pos, vtx, obj = _clip()
    noisy, delta = rigid_input_noise(pos, vtx, obj, 0.01, 0.05, 0.0)
    assert torch.equal(noisy, pos) and (delta == 0).all()
