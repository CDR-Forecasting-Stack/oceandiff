# Architecture

## Model

Two-stage CorrDiff (NVIDIA PhysicsNeMo architecture; see "No PhysicsNeMo
dependency" below):

1. **Regression UNet** — deterministic mean prediction, 32x32 (24 ERA5 channels
   + 2 fixed fields, upsampled to 256x256) coarse input -> 256x256 (6 channels)
   high-resolution output.
2. **EDM diffusion residual model** — conditioned on the regression mean,
   samples a stochastic residual restoring small-scale detail the
   regression network smooths away. Run per ensemble member.

Both stages are loaded from checkpoint directories configured in
`src/oceandiff/configs/default.yaml`; the highest training-iteration checkpoint
in each directory is used (see `models/checkpoint_loader.find_latest_checkpoint`).
If a directory has none, the published checkpoint is downloaded from Zenodo
(`models/download.py`, doi:10.5281/zenodo.24762549) and verified by SHA-256.

The sampler is the stochastic EDM sampler with **64 steps and `sigma_max` = 10**
(`checkpoint_loader.DEFAULT_SAMPLER_STEPS`, `DEFAULT_SIGMA_MAX`), the settings
the checkpoints were evaluated with; the library default `sigma_max` of 800 is
not used.

## No PhysicsNeMo dependency

OceanDiff does not need NVIDIA PhysicsNeMo installed. The model code actually
needed is a small slice of PhysicsNeMo:

- the UNet backbone (`SongUNetPosEmbd` and its layer building blocks:
  conv/group-norm/attention/embedding layers),
- the two wrapper classes the checkpoints were saved as
  (`CorrDiffRegressionUNet`, `EDMPrecondSuperResolution`),
- the EDM stochastic sampler, and
- the `regression_step`/`diffusion_step` orchestration functions.

This slice is vendored directly into `src/oceandiff/models/vendor/` (adapted
from PhysicsNeMo, Apache-2.0 — see `NOTICE`), with PhysicsNeMo's own
model-registry/checkpoint-format machinery replaced by a small local shim
(`vendor/_compat.py`) and loader (`vendor/checkpoint_io.py`). `torch` is the
only ML-framework dependency left. The same vendored code serves CoastDiff;
the two checkpoint pairs differ only in channel counts (30/36 input and 6
output channels here, against 40/48 and 8 for CoastDiff).

**Verification.**

1. Both vendored model classes are instantiated from the real checkpoints'
   own saved init arguments, and their `state_dict()` keys and tensor shapes
   are compared against the checkpoint's raw `state_dict`
   (`tests/test_vendor_parity.py`).
2. A forward pass through both checkpoints (regression and stochastic
   diffusion sampling) is run on synthetic input (`tests/test_smoke.py`).
3. One full 8 x 8 degree patch (24-32 N, 95-87 W, 2026-10-08 12:00 UTC) was
   run through the OceanDiff pipeline and compared against a reference
   computation that follows the reference global inference scripts
   (`large_area.Downscaler.run`) step by step: ERA5 input, 8x upsampling,
   static-field crop, normalization, regression, diffusion with the same noise
   seed, de-normalization. The reference used this package's vendored
   `regression_step`/`diffusion_step`/sampler, because PhysicsNeMo was not
   installed on the test machine. The two agree to float32 rounding
   (largest differences: 6e-5 K in `2t`, 2e-5 m/s in winds, 0.016 Pa in `sp`
   at values near 1e5 Pa, 2e-5 mm/hr in `tp`); the ERA5 input bands are
   identical and the upsampling agrees to 5e-7. This was run on the CPU, for
   one patch and one ensemble member. It does not compare against a
   PhysicsNeMo-backed run, and multi-patch blending is not part of that
   reference (the reference scripts blend with a different ramp).

## Input: ERA5

This package is inference-only and ERA5-only. The model was trained on
X-SHiELD fields put on the 0.25 degree cell-centre grid and smoothed (README,
"How the model was trained"); at inference the same 24 coarse channels are
built from ERA5. ERA5 is fetched directly from the public ARCO Zarr store and
regridded (bilinear) onto each patch's own coarse grid — see `data/era5.py`.
ERA5 is **not** smoothed. Derived channels (`q`, `tp`, radiation unit
conversion) are computed after regridding the raw fields, because the
dew-point-to-humidity relation is nonlinear. Units follow training: winds m/s,
`z` as geopotential in m2/s2 (not divided by gravity), radiation W/m2 (hourly
accumulation / 3600), `tp` as log10(1 + mm/hr).
ERA5 and the X-SHiELD training inputs differ physically (lowest-model-level
versus 10 m wind, smoother small scales), so ERA5-driven output is not
identical in character to what the model saw in training.

Each patch's coarse input is the 8x upsampling (bilinear, extrapolating at the
edges; `data/transforms.zoom_extrapolate`) of its 32 x 32 coarse fields to
256 x 256, concatenated with the two fixed fields. This resize is part of the
CorrDiff input convention the checkpoints were trained with; the network adds
all of the detail below ERA5's resolution.

## Output grid

The output grid is the model's own global lattice: regular latitude/longitude
cells of 1/32 degree, centres at `lat = -90 + (j + 0.5)/32` and
`lon = (i + 0.5)/32` (`data/grid.build_ocean_grid`). Every 8 x 8 block of cells
is one 0.25 degree cell of the coarse input, so a patch of 256 x 256 cells
that starts at a multiple of 8 cells has exactly the 32 x 32 coarse grid the
model was trained on. Tiles are therefore always started on multiples of 8
cells (`inference.run_inference`).

The two fixed channels are cropped from the bundled
`assets/invariants_global.nc`, which holds `lsm_mean` and `elev_mean` on the
same lattice. Elevation is zero everywhere (ocean-only training).

A request is accepted for latitudes within +/-86 degrees and for boxes that do
not cross the 0/360 meridian, as in the reference scripts. Longitudes are
written in the convention of the request (west negative, or 0-360). Each
output file's `grid_source` attribute is `global_1_32deg`.

## Tiling and stitching

A requested region is tiled into overlapping 256 x 256-pixel patches on the
output grid (`--overlap`, default 16 pixels, i.e. 2 coarse cells). Each patch
is inferred independently and stitched back with trapezoidal-weight feathering
across the overlap band. NaN appears wherever the requested region falls
outside the requested box, or ERA5 data was unavailable for that pixel. The
reference scripts tile in longitude only, with 32-pixel ramps; OceanDiff tiles
in both directions with the same feathering as CoastDiff.

## Continuous time ranges and parallelism

ERA5 is fetched once per run for the whole requested time span (not once
per timestamp). Each run is single-device, as CorrDiff is; there is no
in-process multi-GPU. Timestamps and sub-regions are independent, so
throughput is scaled by launching several runs at once, one GPU each, split
by time or space — see the README section "GPU usage and parallelizing".

Each diffusion ensemble member `k` uses noise seed `seed * 1000 + k`.

## Rain filter

`rain_filter.py` is an optional blend of the deterministic `unet` and the
diffusion `corrdiff` precipitation, keyed on `unet`'s own predicted rain rate
exceeding a threshold (`--rain-filter-mm`). It is off by default: the reference
global scripts do not apply it, and no threshold has been tuned for the global
checkpoints.
