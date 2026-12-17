# SelfFence

**SelfFence: Training-Free, Self-Calibrated Filtering for Mesh Extraction from Gaussian Splatting**


SelfFence is a training-free filter for TSDF mesh extraction from Gaussian Splatting. Before TSDF integration, it drops a pixel if its depth-incidence angle or its normal-consistency angle exceeds a per-image threshold, the median plus two standard deviations of that angle in the image. On the depth axis, an 80° fallback replaces any threshold above 90°. One fixed configuration improves PGSR, 2DGS, and RaDe-GS on DTU and Tanks and Temples, with no retraining.

## Usage

`selffence.py` is the whole method. It needs only PyTorch.

In the TSDF loop of your mesh extraction, mask each view's depth before integrating it:

```python
from selffence import selffence_mask

keep = selffence_mask(depth, view_dirs, depth_normal, rendered_normal)
depth[~keep] = 0  # pixels with zero depth are skipped by TSDF integration
```

| Input | Shape | Meaning |
|---|---|---|
| `depth` | (H, W) | rendered depth, 0 where invalid |
| `view_dirs` | (H, W, 3) | viewing-ray direction of each pixel |
| `depth_normal` | (H, W, 3) | normal computed from the rendered depth map |
| `rendered_normal` | (H, W, 3) | normal rendered by the model |

The three direction maps must be in the same frame (world or camera).

## Where to add it

SelfFence replaces the fixed angle check, if any, in each backbone's TSDF extraction. All three backbones already compute the inputs above.

| Backbone | Where | Tested commit |
|---|---|---|
| [PGSR](https://github.com/zju3dv/PGSR) | TSDF loop in `render.py` (DTU) and `scripts/render_tnt.py` (Tanks and Temples); replaces the `--use_depth_filter` 80° check | `de24f1a` |
| [2DGS](https://github.com/hbb1/2d-gaussian-splatting) | `GaussianExtractor.extract_mesh_bounded` in `utils/mesh_utils.py` | `335ad61` |
| [RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS) | TSDF loop in `mesh_extract.py` (DTU) and `mesh_extract_tnt.py` (Tanks and Temples); replaces the `--use_depth_filter` 80° check | `d72f207` |

Each backbone keeps its own license.

## Citation

Coming soon.

## License

MIT (see `LICENSE`).
