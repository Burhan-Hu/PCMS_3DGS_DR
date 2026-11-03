# Grafted 3DGS-DR: Pose-Conditioned Appearance Operator (Operator A)

This repository is the official 3DGS-DR code (`gapszju/3DGS-DR`, ICLR 2025) with a
grafted structured pose operator in the deferred-reflection pathway. All edits are
made **in place in the original files**; the vanilla method is still available by
passing `--no_graft`.

## What the graft does

The host method renders reflections as a single environment-map query conditioned
on the reflected ray direction:

```
refl_color = sigmoid(cubemap_query(reflected_dir))
```

The graft widens this single query into a **camera-agnostic mode basis** of `M`
queries and generates the per-pixel mixing coefficients from the camera pose:

```
log pi_m(x) = beta_m(x) + theta_m(P) + rho^{-1/2} * q(P)^T kappa_m(x)
refl_color  = sum_m pi_m(x) * mode_m(reflected_dir)
```

- `mode_m` — `M` RGB triplets stored on the same cubemap texture (output channels
  `3M`; the cubemap encoder and rasterizer are unchanged).
- `beta_m(x)` — learned content prior; `x` = per-pixel shading statistics
  `[base_color(3), refl_strength(1), normal(3), reflected_dir(3)]` (10-D).
- `theta_m(P)`, `q(P)` — camera mode preference and camera query, linear readouts
  of a shared pose embedding `e(P)` (12-D pose -> order-4 Fourier features ->
  shallow MLP -> 8-D, x0.1 scale; translation normalized by the training-camera
  bounding statistics).
- `kappa_m(x)` — per-mode content keys projected from `x`.
- `theta`, `q`, `kappa` are **zero-initialized**: at step zero the mixture is
  camera-agnostic, `pi = softmax(beta)`. Combined with the replicated-mode cubemap
  initialization (all `M` modes start as copies of the original 3-channel
  initialization, so they return identical colors at step zero), the whole
  operator reproduces exactly the unconditioned function of the host method at
  the start of training.

Note on optimization: because the pose readouts are zero-initialized, the pose
embedding MLP receives gradients only after `theta`/`q` have grown away from zero
(a self-bootstrapping cascade); this matches the behavior of the reference
implementation of the operator.

## Usage

Training (grafted, default):

```bash
python train.py -s <scene_dir>            # M=3, rho=4, graft_lr=1e-3
python train.py -s <scene_dir> --graft_M 4 --graft_rho 4 --graft_lr 0.001
```

Training (vanilla host method, for the baseline row):

```bash
python train.py -s <scene_dir> --no_graft
```

Evaluation (auto-detects `graft_<iter>.pth` next to `point_cloud/`; falls back to
the vanilla pipeline when absent):

```bash
python eval.py --model_path <output_dir>
```

Viewer for a grafted model:

```bash
python net_viewer.py --model_path <output_dir> --graft_M 3
```

## Changed / added files

| File | Change |
|---|---|
| `graft_net.py` | **New.** `PoseEmbedder` (Fourier + shallow MLP) and `GraftAppearanceMixer` (beta/theta/query/key heads; theta/query/key zero-initialized). |
| `scene/gaussian_model.py` | `GaussianModel(sh_degree, graft_modes=1)`; envmap created with `3*graft_modes` channels and replicated-mode init; `load_ply` recreates the envmap with matching channels. |
| `gaussian_renderer/__init__.py` | `render(..., graft_mixer=None)`; new `get_refl_color_modes` (mode basis + pose-conditioned mixing, content stats = 10-D shading statistics); `sample_cubemap_color` slices the first RGB triplet for visualization. |
| `train.py` | Builds the mixer, fits pose translation normalization on training cameras, uses a separate Adam (graft params must not enter the per-point optimizer, which assumes every group is a per-Gaussian tensor); steps/zeroes it with the main optimizer; saves `graft_<iter>.pth` at save iterations; passes the mixer to training renders and validation. |
| `eval.py` | Auto-loads the latest `graft_*.pth`, rebuilds the mixer (pose normalization is stored in its state dict), and passes it to the renderer. |
| `arguments/__init__.py` | New optimization args: `no_graft` (train vanilla), `graft_M=3`, `graft_rho=4`, `graft_lr=1e-3`. |
| `net_viewer.py` | `--graft_M` argument (default 1 = vanilla) so the viewer can load grafted checkpoints. |

## Checkpoints

- `point_cloud/iteration_*/point_cloud.ply` + `.map` — Gaussians and the
  `3M`-channel cubemap (saved through the host's original `.map` mechanism).
- `graft_<iter>.pth` — mixer weights plus `graft_M` / `graft_rho` and the pose
  normalization buffers.

## New dependencies

None. The graft is pure PyTorch and uses only modules already required by the
host repository (`torch`, `torch.nn`).

## Reporting numbers

For a parameter-matched claim, report the graft parameter count printed at the
start of training (`Grafted appearance operator enabled: ... params=...`) and the
total Gaussian count as reported by the host pipeline.


## Full graft (graft_mode=full, default): multi-space + per-space MoE

Version 2 transplants the complete structural innovation, not only the
appearance operator. `--graft_mode` selects the configuration:

| mode | structure |
|---|---|
| `none` (`--no_graft`) | original 3DGS-DR |
| `flat` | single space, M RGB modes mixed by the pose-conditioned operator (version 1) |
| `full` (default) | K subspaces x M modes with elevated C-dim features, pose-conditioned mode mixture inside every subspace, hypernetwork-modulated subspace fusion gate |

### Full-mode structure

- **Subspaces (multi-space).** Geometry (position / scale / rotation) is shared.
  Subspace k owns additive per-Gaussian offsets of opacity, reflection strength
  and the SH-DC appearance (`_space_opac`, `_space_refl`, `_space_dc`, all zero
  at init), and its own environment cubemap. The scene is rendered by K c7
  rasterizer passes, one per subspace (SH color, normal and reflection strength
  are all rasterized per subspace). Each subspace therefore renders its own
  image `I_k = (1-s_k) base_k + s_k refl_k`, the splatting analog of the
  multi-space decomposition into mutually consistent subspaces.
- **Per-space MoE with elevation (Operator A).** Every subspace envmap carries
  M modes of C channels (default M=3, C=16). A private decoder head per
  (subspace, mode) maps the C-dim mode feature to RGB. The mixing weights
  `pi = softmax(beta + theta + q^T kappa / sqrt(rho))` are generated per
  subspace from 10-dim content statistics and the camera pose, with theta / q
  zero-initialized and kappa small-random (see the saddle note below).
- **Subspace fusion gate with hypernetwork (Operator H analog).** The fusion
  weight `omega = softmax(logits)` over subspaces is computed by a gate whose
  per-subspace routing weight is
  `W_k = A_k + U diag(gamma(P)) V`: per-subspace base weights `A_k`, shared
  low-rank bases `U`, `V`, and camera-conditioned coefficients
  `gamma(P) = G(e(P))` from a zero-initialized linear hypernetwork G on the
  shared pose embedding.

### Function preservation at step zero

All three mechanisms preserve the host function exactly at initialization:
every subspace offset is zero (all subspaces render the identical host image),
every envmap mode block is a copy of the same initialization and every decoder
head starts from the same matrix (all modes decode to the same color, so the
mode mixture equals that color for any pi), and the pose readouts theta, q,
gamma are zero (pi and the gate are pose-agnostic). Since the gate weights sum
to one over subspaces, the fused image equals the unconditioned host image at
step zero. Verified numerically on CPU (differences at the 1e-7 level).

### Bilinear interaction initialization (aligned with the reference design)

The interaction term `q(P)^T kappa(x)` is bilinear, and its initialization
must be asymmetric: zero-initializing BOTH factors is an exact saddle
(dL/dq ~ kappa = 0, dL/dkappa ~ q = 0) and the term stays dead for the whole
training. The reference implementation (see `HierarchicalGate` in `ngp.py`)
zero-initializes only theta and q; kappa (`app_key`) uses the default
`GroupedLinear` uniform(-in^-0.5, in^-0.5) init, which is nonzero. The graft
follows exactly this convention (earlier graft code zero-initialized kappa as
well; that was a graft-side deviation, now corrected). Function preservation
at step zero is carried by q = 0 alone; the nonzero kappa gives dL/dq =
delta x kappa != 0, so q leaves zero first and kappa starts training
immediately afterwards.

### Usage

```
python train.py -s <data>                          # full graft (default)
python train.py -s <data> --graft_mode flat        # flat MoE ablation
python train.py -s <data> --no_graft               # original baseline
python eval.py -m <output>                         # auto-detects flat/full checkpoint
python net_viewer.py ... --graft_M 3 --graft_K 2 --graft_C 16
```

Full-mode hyperparameters: `graft_K=2` (subspaces), `graft_M=3` (modes per
subspace), `graft_C=16` (elevated feature dim), `graft_rank=8` (hypernetwork
low-rank rank), `graft_rho=4` (interaction dim), `graft_lr=1e-3`,
`graft_ent_w=0.0` (weight of the subspace-commitment term; a small positive
value such as 0.01 encourages peaked fusion weights).

### Cost notes

- Training: the K rasterizer passes dominate; expect roughly K x the
  rasterization time of the host (the deferred envmap queries are negligible).
- Memory: K cubemaps of M*C channels (default 2 x 48 channels at 128^2,
  comparable to the host envmap), plus three per-Gaussian offset tensors.
- Densification / pruning / opacity resets work unchanged: the per-subspace
  offsets flow through the host's densify logic as additional named parameter
  groups, and a Gaussian is pruned only if every subspace's opacity is below
  the threshold.

### Checkpoints (full mode)

- `point_cloud.ply` additionally stores `opac_k_*`, `refl_k_*`, `f_dc_k_*`
  attributes; the `.map` file stores all K cubemaps.
- `graft_<iter>.pth` stores `graft_mode='full'`, the full stack state dict and
  the structural hyperparameters (K, M, C, rank, rho). `eval.py` and
  `net_viewer.py` rebuild the stack automatically.

### Environment-scope loss with the full graft

The host's optional `--use_env_scope` reflection-mask loss reads the flat
pass's `refl_strength_map`, which the full mode does not emit; the loss is
skipped in full mode (synthetic scenes do not use it). Keep `--use_env_scope`
off for full-mode runs on real scenes, or extend the loss to the per-subspace
strength maps if needed.
