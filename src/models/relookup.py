"""Geometry re-lookup between looped decoder passes, and rigid input noise for training.

Re-lookup (model.decoder.loop.relookup). In the looped decoder every pass sees the same encoder tokens, so nothing
new arrives after the first pass or two and the loop settles on a fixed point: the trained v2 model gives the
same one-step error at T = 2 and T = 20, contact steps included. Here each pass after the first also sees the
consequences of the previous pass's answer, the way RAFT re-reads its correlation volume at the current flow
estimate and a contact solver re-checks overlaps after each iteration:

    1. the predictor reads the previous pass (no gradient) and gives per-anchor accelerations,
    2. Verlet on the anchors and a Kabsch fit carry every vertex to its provisional next position,
    3. at those positions every vertex gets the encoder's own contact feature (vector to the nearest vertex of
       another object, or to the ground when that is closer) plus the step's implied velocity and acceleration,
    4. a small PointNet pools them per object into one token-sized vector, added to the next pass's input.

The PointNet's last layer starts at zero, so an untrained re-lookup leaves the loop exactly as it was. The
provisional answer is detached (as in RAFT): passes are trained through their own readouts (loss_window and the
random T), not through the features they hand on.

Rigid input noise (data.augmentation.rigid_offset). Long rollouts fail by compounding the model's own early errors
(chaos check: the error is mostly the model's, not the scene's). Each training clip gets, per object, one rigid
offset (a translation and a small rotation about the object's centroid in every frame) applied to the input frames
only; the loss still targets the clean frames, so the model is taught to steer an offset object back. The offset
is constant over the clip, so the input velocity stays clean: with two input frames a velocity error cannot be
told apart from a real velocity, and noise there would only teach the model to damp. A position offset is
equally invisible in free flight, where it averages out of the gradient, but is visible near the ground or another
object, which is where the model needs to learn to recover.
"""
import torch
import torch.nn as nn

# Fixed scales that bring each feature group to order one: contact vectors are up to metres, a 240 Hz step moves
# millimetres, and gravity is 1.7e-4 m per frame squared. Contact vectors are clamped to 1 m: beyond that the
# exact distance carries no contact information.
CONTACT_SCALE, VELOCITY_SCALE, ACCEL_SCALE, CONTACT_CLAMP = 10.0, 100.0, 1000.0, 1.0
NUM_FEATURES = 9


def _horn_rotation(H, squarings=40):
    """Rotation R maximising trace(R H), as in _kabsch, from Horn's quaternion matrix with matmuls only."""
    Sxx, Sxy, Sxz = H[:, 0, 0], H[:, 0, 1], H[:, 0, 2]
    Syx, Syy, Syz = H[:, 1, 0], H[:, 1, 1], H[:, 1, 2]
    Szx, Szy, Szz = H[:, 2, 0], H[:, 2, 1], H[:, 2, 2]
    N = torch.stack([
        torch.stack([Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx], -1),
        torch.stack([Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz], -1),
        torch.stack([Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy], -1),
        torch.stack([Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz], -1)], -2)
    # N's eigenvalues lie within +-sqrt(3)|H|_F; shifting by 2|H|_F makes them positive, so squaring keeps the top one
    scale = H.flatten(1).norm(dim=1).clamp_min(1e-30).view(-1, 1, 1)
    M = N / scale + 2 * torch.eye(4, device=H.device, dtype=H.dtype)
    for _ in range(squarings):
        M = M @ M
        M = M / M.flatten(1).norm(dim=1).view(-1, 1, 1)
    col = M.norm(dim=1).argmax(-1)                                            # M ~ q q^T: its largest column is ~q
    q = torch.gather(M, 2, col.view(-1, 1, 1).expand(-1, 4, 1)).squeeze(-1)
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _kabsch(src, dst):
    """Rotation R and translation t with dst ~ src @ R^T + t, per row of (N, P, 3) point sets."""
    cs, cd = src.mean(1, keepdim=True), dst.mean(1, keepdim=True)
    H = (src - cs).transpose(1, 2) @ (dst - cd)
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        # cuSOLVER's SVD and eigh cannot be captured in a CUDA graph (upstream's RIGIDFORMER_CUDA_GRAPH rollout).
        # Horn's method needs only matmuls: the rotation is the top eigenvector of a symmetric 4x4 matrix, found by
        # repeated squaring. Unlike a polar iteration on H it stays exact for nearly flat anchor sets, where H has
        # a near-zero singular value.
        R = _horn_rotation(H)
        return R, cd - cs @ R.transpose(1, 2)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ D @ U.transpose(1, 2)
    return R, cd - cs @ R.transpose(1, 2)


def nearest_other_object(pos, vtx_mask, obj_mask):
    """(B, Nobj, Nv, 3) vector from each vertex to the nearest valid vertex of another valid object (1e6 along x when
    there is none). One distance matrix over all vertices: MOVi-A meshes are small (a few hundred vertices per
    scene), and this runs once per pass, where upstream's per-object loop would launch Nobj searches."""
    B, N, V, _ = pos.shape
    P = pos.reshape(B, N * V, 3)
    valid = (vtx_mask.bool() & obj_mask.bool().unsqueeze(-1)).reshape(B, N * V)
    obj = torch.arange(N, device=pos.device).repeat_interleave(V)
    d = torch.cdist(P, P)
    d = d.masked_fill((obj[:, None] == obj[None, :]) | ~valid[:, None, :], float('inf'))
    best, idx = d.min(-1)
    vec = torch.gather(P, 1, idx.unsqueeze(-1).expand(-1, -1, 3)) - P
    none = torch.zeros_like(vec)
    none[..., 0] = 1e6
    return torch.where(torch.isfinite(best).unsqueeze(-1), vec, none).view(B, N, V, 3)


def contact_vectors(pos, vtx_mask, obj_mask):
    """Each valid vertex's vector to the nearest vertex of another object, or to the ground plane z = 0 when that is
    closer: the encoder's dist_vec feature (train.py, distance_2_plane), without its noise and sign options."""
    body = nearest_other_object(pos, vtx_mask, obj_mask)
    plane = torch.zeros_like(pos)
    plane[..., 2] = -pos[..., 2]
    closer = pos[..., 2].abs() < body.norm(dim=-1)
    out = torch.where(closer.unsqueeze(-1), plane, body)
    return torch.where(vtx_mask.unsqueeze(-1), out, torch.zeros_like(out))


def provisional_features(accel_anchor, curr, prev, anchor_idx, vtx_mask, obj_mask, step_size):
    """Per-vertex features (B, Nobj, Nv, 9) of the state the predicted accelerations lead to.

    accel_anchor (B, Nobj, Nq, 3) is the predictor's base acceleration; it is scaled by s^2 and integrated exactly
    as the physics step does. curr, prev (B, Nobj, Nv, 3); anchor_idx (B, Nobj, Nq); vtx_mask (B, Nobj, Nv);
    obj_mask (B, Nobj); step_size (B,) or None for s = 1."""
    with torch.autocast(device_type='cuda', enabled=False):
        B, Nobj, Nv, _ = curr.shape
        curr, prev, accel = curr.float(), prev.float(), accel_anchor.float()
        s = (step_size.float() if step_size is not None else torch.ones(B, device=curr.device)).view(B, 1, 1, 1)
        idx = anchor_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
        ca, pa = torch.gather(curr, 2, idx), torch.gather(prev, 2, idx)
        next_anchor = accel * s ** 2 + 2 * ca - pa
        R, t = _kabsch(ca.reshape(B * Nobj, -1, 3), next_anchor.reshape(B * Nobj, -1, 3))
        nxt = (curr.reshape(B * Nobj, Nv, 3) @ R.transpose(1, 2) + t).view(B, Nobj, Nv, 3)
        # padding objects have no anchors of their own; keep them where they are
        nxt = torch.where(obj_mask.view(B, Nobj, 1, 1), nxt, curr)
        contact = contact_vectors(nxt, vtx_mask, obj_mask)
        n = contact.norm(dim=-1, keepdim=True)
        contact = contact * (CONTACT_CLAMP / n.clamp(min=CONTACT_CLAMP))
        vel = (nxt - curr) / s
        acc = (nxt - 2 * curr + prev) / s ** 2
        feats = torch.cat([contact * CONTACT_SCALE, vel * VELOCITY_SCALE, acc * ACCEL_SCALE], dim=-1)
        return torch.where(vtx_mask.unsqueeze(-1), feats, torch.zeros_like(feats))


class RelookupEmbedding(nn.Module):
    """Masked PointNet: per-vertex features (B, Nobj, Nv, F) to one (B, Nobj, D) vector per object (max and mean
    pooled), with a zero-initialised output layer."""

    def __init__(self, dim, hidden=128, in_features=NUM_FEATURES):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(in_features, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(2 * hidden, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feats, vtx_mask):
        h = self.point(feats)
        m = vtx_mask.unsqueeze(-1)
        mx = torch.where(m, h, torch.full_like(h, -1e4)).amax(2)
        mean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        has = m.any(2)
        pooled = torch.where(has, torch.cat([mx, mean], -1), torch.zeros_like(torch.cat([mx, mean], -1)))
        # padding objects get nothing, as upstream zeroes their encoder features (the output bias would not)
        return self.out(pooled) * has.to(pooled.dtype)


def make_relookup(model, anchor_query, ref_pose_at_anchors, anchor_pos_at_curr, obj_anchor_flat, obj_mask,
                  curr, prev, anchor_idx, vtx_mask, step_size):
    """The callback the looped decoder calls between passes, or None when the model's decoder has no re-lookup:
    object tokens of the last pass (B, Nobj, D) -> the provisional per-vertex features and their mask. The
    predictor runs exactly as after the decoder, reading the given pass in every slot (readout 'last')."""
    if not getattr(model.decoder, 'relookup', False):
        return None
    if not model._no_global_state:
        raise ValueError('decoder.loop.relookup needs model.no_global_state: true (the predictor reads no state)')
    predictor, n_slots = model.predictor, len(model.decoder.nominal_indices)

    def relookup(obj_tokens):
        with torch.no_grad():
            accel = predictor([obj_tokens] * n_slots, anchor_query, ref_pose=ref_pose_at_anchors,
                              query_pos=anchor_pos_at_curr, key_pos=obj_anchor_flat,
                              multi_scale_state_features=None, state_pos=None, obj_mask=obj_mask)
            return provisional_features(accel, curr, prev, anchor_idx, vtx_mask, obj_mask, step_size), vtx_mask
    return relookup


class attach:
    """Context manager: hand the decoder a re-lookup callback for one forward call (no-op when fn is None)."""

    def __init__(self, decoder, fn):
        self.decoder, self.fn = decoder, fn

    def __enter__(self):
        if self.fn is not None:
            self.decoder.relookup_fn = self.fn

    def __exit__(self, *exc):
        if self.fn is not None:
            self.decoder.relookup_fn = None


def _rotvec_to_matrix(v):
    """Rodrigues: (..., 3) rotation vectors -> (..., 3, 3)."""
    theta = v.norm(dim=-1, keepdim=True).unsqueeze(-1)
    k = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(K)
    return eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def rigid_input_noise(obj_pos, vtx_mask, obj_mask, translation_std, rotation_std, prob):
    """obj_pos (B, T, Nobj, Nv, 3) with one rigid offset per object held over the clip, and the offset itself.

    Each valid object is offset with probability `prob`: a rotation (rotation vector ~ N(0, rotation_std^2) per
    axis, radians) about its centroid in each frame, then a translation ~ N(0, translation_std^2) per axis (metres).
    In fp32 outside autocast: bf16 would round metre-scale coordinates to millimetres."""
    with torch.autocast(device_type='cuda', enabled=False):
        return _rigid_input_noise(obj_pos.float(), vtx_mask, obj_mask, translation_std, rotation_std, prob)


def _rigid_input_noise(obj_pos, vtx_mask, obj_mask, translation_std, rotation_std, prob):
    B, T, Nobj, Nv, _ = obj_pos.shape
    dev, dt = obj_pos.device, obj_pos.dtype
    on = (torch.rand(B, Nobj, device=dev) < prob) & obj_mask.bool()
    R = _rotvec_to_matrix(torch.randn(B, Nobj, 3, device=dev, dtype=dt) * rotation_std)          # (B, Nobj, 3, 3)
    shift = torch.randn(B, Nobj, 3, device=dev, dtype=dt) * translation_std
    m = vtx_mask.unsqueeze(-1).to(dt)                                                             # (B, T, Nobj, Nv, 1)
    c = (obj_pos * m).sum(3, keepdim=True) / m.sum(3, keepdim=True).clamp(min=1)                  # (B, T, Nobj, 1, 3)
    moved = torch.einsum('btovi,boji->btovj', obj_pos - c, R) + c + shift[:, None, :, None]
    keep = on[:, None, :, None, None] & vtx_mask.unsqueeze(-1)
    noisy = torch.where(keep, moved, obj_pos)
    return noisy, noisy - obj_pos
