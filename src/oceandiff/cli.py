"""Command-line entry point (console script: `oceandiff`)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import load_config
from .data.era5 import Era5UnavailableError
from .time_utils import generate_range, parse_timestamp

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s",
                     datefmt="%H:%M:%S")
log = logging.getLogger("oceandiff.cli")

# Defaults: the Gulf of Mexico, and the three days of a tropical cyclone's
# Florida landfall (2026-10-08 to 2026-10-10, hourly) -- a worked example,
# not a restriction: any open-ocean region (at least 4 deg from the poles, not
# crossing the 0/360 meridian) and any time ERA5 covers can be requested.
DEFAULT_LAT_MIN, DEFAULT_LAT_MAX = 24.0, 32.0
DEFAULT_LON_MIN, DEFAULT_LON_MAX = -95.0, -81.5
DEFAULT_START, DEFAULT_END, DEFAULT_INTERVAL = "2026-10-08 00:00", "2026-10-10 23:00", "1h"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="oceandiff",
        description="ERA5-driven global-ocean high-resolution (1/32 deg, ~3.5 km) surface field inference.",
    )
    p.add_argument("--lat-min", type=float, default=DEFAULT_LAT_MIN)
    p.add_argument("--lat-max", type=float, default=DEFAULT_LAT_MAX)
    p.add_argument("--lon-min", type=float, default=DEFAULT_LON_MIN)
    p.add_argument("--lon-max", type=float, default=DEFAULT_LON_MAX)
    p.add_argument("--timestamp", default=None,
                    help="a single time, UTC, e.g. '2026-10-09 12:00' (overrides the default range)")
    p.add_argument("--start", default=None, help=f"start of a continuous range, UTC (default {DEFAULT_START})")
    p.add_argument("--end", default=None, help=f"end of a continuous range, UTC, inclusive (default {DEFAULT_END})")
    p.add_argument("--interval", default=DEFAULT_INTERVAL,
                    help=f"step for --start/--end, e.g. '1h', '6h', '1d' (default {DEFAULT_INTERVAL})")
    p.add_argument("--output-dir", default=None, help="default: oceandiff/configs/default.yaml's output_dir")
    p.add_argument("--config", default=None, help="default: oceandiff/configs/default.yaml")
    p.add_argument("--num-ensembles", type=int, default=1,
                    help="diffusion ensemble members per timestamp (default 1)")
    p.add_argument("--seed-batch-size", type=int, default=1)
    p.add_argument("--overlap", type=int, default=16,
                    help="pixel overlap (256-native grid) between adjacent patches, 0=no blending (default 16 = 2 coarse pixels)")
    p.add_argument("--mode", choices=["all", "regression"], default="all",
                    help="'regression' skips the diffusion model for a fast UNet-only preview")
    p.add_argument("--sampler", choices=["stochastic", "deterministic"], default="stochastic")
    p.add_argument("--sampler-steps", type=int, default=None, help="diffusion steps (default 64)")
    p.add_argument("--sigma-max", type=float, default=None,
                    help="sampler sigma_max (default 10; NOT the sampler library's own default of 800)")
    p.add_argument("--solver", default="euler")
    p.add_argument("--rain-filter-mm", type=float, default=None,
                    help="optional: keep the diffusion tp only where the UNet predicts more than this many "
                         "mm/hr (default: off; not tuned for the global checkpoints)")
    p.add_argument("--skip-missing", action="store_true",
                    help="run only the hours that have ERA5 data instead of stopping when some are missing")
    p.add_argument("--seed", type=int, default=0)
    return p


def resolve_timestamps(args) -> list:
    if args.timestamp and (args.start or args.end):
        raise ValueError("use either --timestamp or --start/--end, not both")
    if args.timestamp:
        return [parse_timestamp(args.timestamp)]
    if bool(args.start) != bool(args.end):
        raise ValueError("--start and --end must be given together")
    return generate_range(args.start or DEFAULT_START, args.end or DEFAULT_END, args.interval)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)

    try:
        timestamps = resolve_timestamps(args)
    except ValueError as e:
        log.error(str(e))
        return 2

    output_dir = Path(args.output_dir or cfg.get("output_dir", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    run_kwargs = dict(
        lat_min=args.lat_min, lat_max=args.lat_max, lon_min=args.lon_min, lon_max=args.lon_max,
        output_dir=output_dir, config_path=args.config,
        num_ensembles=args.num_ensembles, overlap=args.overlap, mode=args.mode, seed=args.seed,
        seed_batch_size=args.seed_batch_size, sampler=args.sampler, sampler_steps=args.sampler_steps,
        solver=args.solver, sigma_max=args.sigma_max, skip_missing=args.skip_missing,
        rain_filter_mm=args.rain_filter_mm,
    )

    from .inference import run_inference
    try:
        run_inference(timestamps=timestamps, **run_kwargs)
    except Era5UnavailableError as e:
        log.error(str(e))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
