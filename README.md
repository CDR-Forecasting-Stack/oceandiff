# OceanDiff

Diffusion-based global-ocean downscaling driven by ERA5. Give it a latitude/longitude box over the open
ocean and a time (a single hour, or a continuous range such as every hour for three days), and it
produces 1/32 degree (~3.5 km) fields of six surface variables from ERA5 (0.25 degree, ~25 km) with a
two-stage CorrDiff model: a deterministic regression network followed by a diffusion model that
restores small-scale detail.

![Animation of 10 m wind speed and direction during Hurricane Isaias in the northern Gulf of Mexico: ERA5 input, CoastDiff and OceanDiff output, and each model's difference from ERA5](docs/images/oceandiff_wind_isaias.gif)

*Hurricane Isaias: hourly 10 m wind speed and direction, 2026-10-08 00:00 to 2026-10-10 23:00 UTC.
Top: the ERA5 input (~25 km), the regional
[CoastDiff](https://github.com/CDR-Forecasting-Stack/coastdiff) model (~3 km) and OceanDiff (~3.5 km).
Bottom: each model minus interpolated ERA5. One ensemble member per model; × marks the ERA5 pressure
minimum.*

- **Input:** ERA5 only, read live from the public ARCO ERA5 archive. Nothing to download beforehand.
- **Output:** one NetCDF file per hour, with the deterministic prediction and a diffusion ensemble.
- **Inference only:** no training or test data is included.
- **Lightweight install:** the normalization statistics and the static 1/32 degree fields are bundled;
  the two trained checkpoints (~640 MB) are downloaded once from Zenodo on first use. `torch` is the
  only machine-learning dependency.

```python
from oceandiff import run_inference          # import name: oceandiff
```

## Contents

1. [Install](#install)
2. [Quick start](#quick-start)
3. [Defaults](#defaults)
4. [Model inputs and outputs](#model-inputs-and-outputs)
5. [How the model was trained](#how-the-model-was-trained)
6. [Test-set performance](#test-set-performance)
7. [Geographic coverage and limitations](#geographic-coverage-and-limitations)
8. [Time ranges and ERA5 availability](#time-ranges-and-era5-availability)
9. [Output files](#output-files)
10. [Rain filter](#rain-filter)
11. [GPU usage and parallelizing](#gpu-usage-and-parallelizing)
12. [Command-line options](#command-line-options)
13. [Updating the model](#updating-the-model)
14. [Repository layout and tests](#repository-layout-and-tests)
15. [Citation](#citation)
16. [Authors and license](#authors-and-license)

## Install

Requires Python 3.11+, internet access (to read ERA5 and, once, to download the checkpoints), and
preferably one NVIDIA GPU (the CPU works but is very slow). Create an environment, then install
straight from GitHub:

```bash
conda create -n oceandiff python=3.11 -y && conda activate oceandiff
pip install git+https://github.com/CDR-Forecasting-Stack/oceandiff.git
oceandiff --help
```

For development, clone the repository and run `pip install -e .` instead.

**Checkpoints.** The first run downloads the two checkpoints (~640 MB) from Zenodo
([doi:10.5281/zenodo.24762549](https://doi.org/10.5281/zenodo.24762549)) into
`~/.cache/oceandiff/checkpoints/`, verifies their SHA-256, and reuses them afterwards. To fetch them
by hand, download both `.mdlus` files from the Zenodo record into
`~/.cache/oceandiff/checkpoints/regression/` and `.../diffusion/` respectively.

`pyproject.toml` pins `torch` and `zarr` to versions verified against the checkpoints and the ERA5
archive. Keep them pinned: unpinned upgrades have broken checkpoint loading and Zarr access. No NVIDIA
PhysicsNeMo installation is needed (see [Authors and license](#authors-and-license)).

## Quick start

The package ships with a worked example: the Gulf of Mexico during the three days of a tropical
cyclone's Florida landfall, hourly.

```bash
bash examples/run_example.sh --quick      # one hour
bash examples/run_example.sh              # all 72 hours
python examples/run_example.py [--quick]  # the same through the Python API, with a summary
```

Your own region and time:

```bash
# a single hour
oceandiff --lat-min 24 --lat-max 32 --lon-min -95 --lon-max -81.5 --timestamp "2026-10-09 12:00"

# every 3 hours for two days, 4 diffusion members, results in ./results
oceandiff --lat-min 30 --lat-max 45 --lon-min -150 --lon-max -130 \
          --start "2025-07-15 00:00" --end "2025-07-16 21:00" --interval 3h \
          --num-ensembles 4 --output-dir results
```

Python:

```python
from datetime import datetime, timezone
from oceandiff import run_inference

paths = run_inference(
    lat_min=24, lat_max=32, lon_min=-95, lon_max=-81.5,
    timestamps=[datetime(2026, 10, 9, 12, tzinfo=timezone.utc)],
    output_dir="outputs",
)
```

Longitudes are degrees east (west is negative, or 0-360); all times are UTC.

## Defaults

Running `oceandiff` with no arguments uses these (all can be changed):

| setting | default |
|---|---|
| region | Gulf of Mexico: 24-32 N, 95-81.5 W |
| time | 2026-10-08 00:00 to 2026-10-10 23:00 UTC, every hour (72 files) |
| output folder | `outputs/` (relative to where you run it) |
| diffusion ensemble members | 1 |
| patch overlap | 16 pixels (2 coarse cells) |
| sampler | stochastic, 64 steps, `sigma_max` = 10 |
| rain filter | off |
| device | the GPU if one is visible, otherwise the CPU |

## Model inputs and outputs

**Input (24 channels + 2 fixed fields).** For every patch the model receives ERA5 on a 32 x 32 grid of
0.25 degree cells (8 x 8 degrees), upsampled 8x (bilinear, extrapolating at the edges) to the
256 x 256 grid (1/32 degree) the model works on, plus two fixed fields on that fine grid. The channel
order is fixed by the trained weights.

| group | channels | unit | ERA5 variable |
|---|---|---|---|
| surface wind | `u10`, `v10` | m/s | 10m u/v component of wind |
| temperature | `t2m` | K | 2m temperature |
| pressure | `sp` | Pa | surface pressure |
| radiation | `ssrd`, `strd` | W/m2 | surface solar / thermal radiation downwards (hourly accumulation / 3600) |
| precipitation | `tp` | log10(1 + mm/hr) | total precipitation x 1000 (1 h), then log10(1 + x) |
| land | `lsm` | 0-1 | land-sea mask |
| humidity | `q` | kg/kg | surface specific humidity, derived from 2m dewpoint and surface pressure |
| upper air, 850/500 hPa | `u850`, `u500`, `v850`, `v500`, `z850`, `z500`, `t850`, `t500`, `q850`, `q500` | m/s, m2/s2, K, kg/kg | wind, geopotential, temperature, specific humidity |
| upper air, 200 hPa | `u200`, `v200`, `z200`, `t200`, `q200` | as above | as above |
| fixed fields (2) | `elev_mean`, `lsm_mean` | m, 0-1 | bundled 1/32 degree static file (elevation is all zero) |

The channels are named exactly this way in the `input_era5` output group (`tp` there is written in
mm/hr).

**Output (6 channels, 1/32 degree).**

| variable | meaning | unit |
|---|---|---|
| `2t` | 2 m air temperature | K |
| `10u`, `10v` | 10 m wind components | m/s |
| `sp` | **mean sea-level pressure** (not surface pressure, unlike the `sp` input) | Pa |
| `q` | near-surface specific humidity | kg/kg |
| `tp` | precipitation rate | mm/hr |

## How the model was trained

OceanDiff is a two-stage CorrDiff model (NVIDIA PhysicsNeMo architecture): a regression network
predicts the mean 1/32 degree field from a 32 x 32 coarse input, and an EDM diffusion model samples
the residual that restores small-scale structure. It is the global-ocean counterpart of the regional coastal
CoastDiff model.

- **Training data:** GFDL X-SHiELD (PIRE 2022 simulation), ocean-only patches (at least 90 % ocean).
  100,000 training patches (2020-01-01 to 2021-12-28) and 10,000 test patches (2019-10-20 to
  2019-12-31).
- **Coarse input:** the X-SHiELD fields were put on the 0.25 degree cell-centre grid and smoothed with a
  per-band Gaussian filter (sigma 0.2-1.5 coarse pixels, chosen per band to match the spectral shape of
  ERA5). Temperature `t2m` was instead built from the high-resolution 2 m air temperature: Gaussian blur
  (sigma 7.2 high-resolution pixels), then conservative regridding (xESMF) 8 x 8 -> 1. ERA5 is never
  filtered at inference.
- **Training length:** regression network 8,000,040 samples; diffusion model 60,000,000 samples.
  Constant learning rate 2e-4, bf16, batch 120 (4 x B200).
- **Sampler:** stochastic, 64 steps, `sigma_max` = 10 (not the library default of 800).

ERA5 is used only at inference, as the model's input.

## Test-set performance

RMSE on 500 random test patches (X-SHiELD inputs, one diffusion member, 64 steps, `sigma_max` 10):

| variable | RMSE, diffusion member | RMSE, regression only |
|---|---|---|
| `2t` (K) | 0.218 | 0.180 |
| `10u` (m/s) | 0.518 | 0.406 |
| `10v` (m/s) | 0.556 | 0.436 |
| `sp` (Pa) | 18.5 | 14.9 |
| `q` (kg/kg) | 2.98e-4 | 2.25e-4 |
| `tp` (mm/hr) | 0.293 | 0.276 |

The small-scale power of the diffusion member at 7-14 km, relative to the truth, is 0.63 (`2t`), 0.55
(`10u`), 0.55 (`10v`), 0.19 (`sp`), 0.58 (`q`) and 0.52 (`tp`), from one member. These scores are on
simulation inputs, not ERA5.

## Geographic coverage and limitations

The model was trained on **open-ocean** patches (at least 90 % ocean) with elevation set to zero.

- **Region limits:** latitudes between -86 and 86 (at least 4 degrees from the poles); the box must not
  cross the 0/360 degree meridian (split such a request in two). Any size of box is accepted, tiled
  into overlapping 256 x 256 patches (8 x 8 degrees each) and blended.
- **Land and coasts:** land, coasts and orography are not reliable. Pixels on land are produced by the
  same model, but were not part of the training.
- **Patch seams:** temperature seams between independent patches are weak, but surface-pressure (`sp`)
  seams can still be visible. Use overlapping patches (`--overlap`, default 16 pixels of the 256 x 256 patch, i.e. 2 coarse cells) so they are blended.
- **Ensembles:** one member is the default, and no ensemble (CRPS/spread) evaluation has been done.
- **Input differences:** ERA5 differs from the training inputs (for example, lowest-model-level versus
  10 m wind, and smoother small scales), so ERA5-driven output is not identical in character to
  what the model saw during training.
- **Output grid:** a regular latitude/longitude grid of 1/32 degree (~3.5 km at the equator, narrowing
  in longitude toward the poles). It is the model's own global grid, so the output cells lie on the
  same lattice for every request.

## Time ranges and ERA5 availability

`--start`, `--end` and `--interval` (for example `1h`, `6h`, `1d`) request many times at once. ERA5
is read **once** for the whole span (one request per variable, not per hour), and each hour is
regridded and run from that in-memory block, so a long range costs far less input/output than
separate single-hour runs. `--end` is inclusive.

ERA5 is published a few days after real time, and the public archive can be missing individual hours
or days (recent days are sometimes written late). Before doing any work, OceanDiff probes **every
requested hour** and, if some are missing, stops and lists exactly which ones. Add `--skip-missing`
(`skip_missing=True` in Python) to run only the hours that exist; the skipped hours are logged and no
file is written for them. The examples use `--skip-missing`, so they run even if the archive has a gap.

## Output files

One NetCDF4 file per hour: `<output-dir>/oceandiff_<YYYYMMDD>T<HHMM>.nc` with three groups.

| group | contents | dimensions |
|---|---|---|
| `input_era5` | the model's 24 coarse input channels | time, y_lr, x_lr (0.25 degree) |
| `unet` | regression-only (deterministic) prediction, 6 variables | time, y, x (1/32 degree) |
| `corrdiff` | regression + diffusion prediction, 6 variables, one slice per ensemble member | time, ensemble, y, x |

Every group carries CF-convention coordinates: a real `time` coordinate and 2-D `lat`/`lon` arrays,
so each group opens on its own:

```python
import xarray as xr
ds = xr.open_dataset("outputs/oceandiff_20261009T1200.nc", group="corrdiff")
ds["2t"]                       # (time, ensemble, y, x), kelvin
ds.lat, ds.lon                 # 2-D coordinates

# join many hours into one time series
all_hours = xr.open_mfdataset("outputs/oceandiff_*.nc", group="unet", combine="by_coords")
```

NaN marks pixels outside the requested box or without ERA5 data. Global attributes record the
region, time, checkpoints used and a description of the fields.

Each ensemble member uses its own noise seed (`--seed` * 1000 + member number), so a given seed
reproduces the same members.

## Rain filter

An optional blend, **off by default**. With `--rain-filter-mm T`, `tp` in `corrdiff` uses the
deterministic `unet` value except where `unet` predicts more than `T` mm/hr of rain, where the diffusion
value is used. This avoids diffusion noise in dry areas. It is off by default because no threshold has
been tuned for the global checkpoints.

## GPU usage and parallelizing

OceanDiff is designed to use **one GPU per run**, like CorrDiff itself: it uses the GPU it can see
(or the CPU if there is none) and has no GPU-count option. To pick a GPU, restrict what the process
can see, for example `CUDA_VISIBLE_DEVICES=2 oceandiff ...`.

To go faster, run **several independent jobs at once** (one GPU each), splitting the work by time or
by space:

- **By time:** each job takes a different slice of the time range. Hours are independent, so the
  results are identical to one long run.
- **By space:** each job takes a different sub-region (a smaller `--lat-min/--lat-max/--lon-min/--lon-max`).
  Give every sub-region its **own `--output-dir`**: file names contain only the time, so jobs sharing a
  folder would overwrite each other. Sub-regions are tiled independently and do not blend across their
  edges, so overlap the boxes slightly if you plan to merge them.

SLURM templates are in `scripts/`: `run_inference.sbatch` (one job) and `run_inference_array.sbatch`
(a job array that splits a time range across GPUs). Add your cluster's partition/account lines and
environment activation to them. By hand, four independent jobs:

```bash
for start in "2026-10-08 00:00" "2026-10-08 18:00" "2026-10-09 12:00" "2026-10-10 06:00"; do
  end=$(date -u -d "$start + 17 hours" "+%Y-%m-%d %H:%M")
  sbatch scripts/run_inference.sbatch --start "$start" --end "$end" --interval 1h
done
```

## Command-line options

| option | default | meaning |
|---|---|---|
| `--lat-min`, `--lat-max`, `--lon-min`, `--lon-max` | 24, 32, -95, -81.5 | region (degrees; west longitudes negative or 0-360) |
| `--timestamp` | none | a single UTC time, e.g. `"2026-10-09 12:00"` |
| `--start`, `--end`, `--interval` | 2026-10-08 00:00, 2026-10-10 23:00, `1h` | a time range (`--end` inclusive; interval like `1h`, `6h`, `1d`) |
| `--output-dir` | `outputs` | where the NetCDF files are written |
| `--num-ensembles` | 1 | diffusion ensemble members |
| `--overlap` | 16 | pixel overlap between neighbouring patches (0 = none) |
| `--rain-filter-mm` | off | optional rain-filter threshold in mm/hr |
| `--skip-missing` | off | run only the hours ERA5 has, instead of stopping when some are missing |
| `--mode` | `all` | `regression` skips the diffusion model for a fast deterministic preview |
| `--sampler`, `--sampler-steps`, `--sigma-max`, `--solver` | `stochastic`, 64, 10, `euler` | diffusion sampler settings |
| `--seed`, `--seed-batch-size` | 0, 1 | random seed; ensemble members run per batch |
| `--config` | `src/oceandiff/configs/default.yaml` | alternative configuration file |

`oceandiff --help` prints the same list.

## Updating the model

The checkpoints are published on Zenodo ([doi:10.5281/zenodo.24762549](https://doi.org/10.5281/zenodo.24762549))
and cached in `~/.cache/oceandiff/checkpoints/{regression,diffusion}/`; the normalization statistics
(`src/oceandiff/assets/stats.json`) and the static fields (`invariants_global.nc`) are bundled with the
package. `src/oceandiff/configs/default.yaml` points at the checkpoint **folders**, and the
highest-iteration `.mdlus` file in each is chosen on every run. To use a newly trained model, add its
two `.mdlus` files to those folders (or point the config at other folders with `--config`) **and replace
`stats.json` with the statistics of the same training run** (the statistics are not chosen
automatically, and they must match the weights; a mismatch gives wrong output without any error).
Only the inference weights (`.mdlus`) are needed, not optimizer state.

## Repository layout and tests

```
oceandiff/
  README.md  LICENSE  NOTICE  pyproject.toml
  examples/                   run_example.py, run_example.sh
  scripts/                    SLURM templates
  docs/ARCHITECTURE.md        how it works
  tests/
  src/oceandiff/
    configs/default.yaml      checkpoint folders, statistics and static-field paths, output folder
    assets/                   stats.json (per-channel mean / standard deviation), invariants_global.nc
    cli.py                    command-line entry point
    inference.py              the pipeline: grid, ERA5, tiling, model, stitching, output
    output.py                 NetCDF writer
    rain_filter.py   time_utils.py   config.py
    data/                     ERA5 fetch and regrid, channel/unit tables, grid and tiling, normalization
    models/                   checkpoint loading and Zenodo download; vendor/ holds the model code
```

Run the tests (the model tests need the checkpoints, downloaded on first use if absent; the rest need no network):

```bash
pip install -e ".[test]"
python -m pytest tests -q
```

## Citation

Pretrained checkpoints: Ranjbar, S. (2026). *OceanDiff Pretrained Checkpoints: Two-Stage CorrDiff
Downscaling of ERA5 for the Global Open Ocean (Regression + Diffusion)* (V1). Zenodo.
https://doi.org/10.5281/zenodo.24762549

## Authors and license

Sadegh Ranjbar, Lucas Gloege, Elizabeth Yankovsky
Department of Earth and Planetary Sciences, Yale University, New Haven, CT, United States of America

Licensed under the Apache License, Version 2.0: see [LICENSE](LICENSE).

The model code in `src/oceandiff/models/vendor/` is adapted from
[NVIDIA PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) and its CorrDiff implementation.
**NVIDIA Corporation is the developer of the underlying two-stage regression + diffusion
architecture, the EDM preconditioning and the sampler that this package deploys**, also licensed
under Apache 2.0. The code has been trimmed to the architecture the checkpoints use and
no longer needs PhysicsNeMo installed. See [NOTICE](NOTICE) for the attribution and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how the adaptation was verified against the original.
