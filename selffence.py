"""SelfFence: training-free, self-calibrated filtering for TSDF mesh extraction.

Before a view is fused into the TSDF volume, SelfFence drops a pixel if either of
two angles is unusually large for that image:

  * the depth-incidence angle, between the viewing ray and the normal derived
    from the rendered depth map (grazing pixels amplify depth error), and
  * the normal-consistency angle, between the rendered normal and the
    depth-derived normal (large disagreement marks unreliable geometry).

Each threshold is set per image as median + 2 * std of that angle. The two tests
run in sequence: the normal threshold is computed over the pixels that pass the
depth test. On the depth axis, an 80 degree bound replaces any threshold above
90 degrees, where the per-image statistic is no longer meaningful.
"""

import math

import torch
import torch.nn.functional as F


def fence(angle, valid, k=2.0, min_valid=100):
    """Per-image threshold (radians): median + k * std of `angle` over `valid`.

    Returns +inf when fewer than `min_valid` pixels are valid.
    """
    a = angle[valid]
    if a.numel() < min_valid:
        return torch.tensor(float("inf"), device=angle.device)
    return a.median() + k * (a.std() + 1e-8)


def angle_maps(view_dirs, depth_normal, rendered_normal):
    """Depth-incidence and normal-consistency angles (radians), each of shape (H, W).

    All inputs are (H, W, 3) and must be expressed in the same frame.
    """
    v = F.normalize(view_dirs, dim=-1)
    nd = F.normalize(depth_normal, dim=-1)
    nr = F.normalize(rendered_normal, dim=-1)
    alpha_d = torch.acos((v * nd).sum(-1).abs().clamp(0, 1))
    alpha_n = torch.acos((nr * nd).sum(-1).clamp(-1, 1).abs())
    return alpha_d, alpha_n


def selffence_mask(depth, view_dirs, depth_normal, rendered_normal, k=2.0, cap_deg=80.0):
    """Boolean (H, W) mask of the pixels to keep for TSDF integration.

    depth:           (H, W) rendered depth, 0 where invalid.
    view_dirs:       (H, W, 3) viewing-ray directions.
    depth_normal:    (H, W, 3) normals computed from the rendered depth map.
    rendered_normal: (H, W, 3) normals rendered by the model.
    """
    alpha_d, alpha_n = angle_maps(view_dirs, depth_normal, rendered_normal)

    keep = depth > 0
    thr_d = fence(alpha_d, keep, k)
    if thr_d.item() > math.pi / 2:  # fallback where the per-image fence is unphysical
        thr_d = torch.tensor(math.radians(cap_deg), device=alpha_d.device)
    keep = keep & ~(alpha_d > thr_d)

    thr_n = fence(alpha_n, keep, k)  # computed over the pixels that passed the depth test
    keep = keep & ~(alpha_n > thr_n)
    return keep
