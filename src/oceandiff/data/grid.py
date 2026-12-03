"""Output grid + tiling/stitching geometry.

OceanDiff works on the model's own global grid: a regular lat/lon lattice with
1/32 deg (~3.5 km) spacing, cell centres at lat = -90 + (j + 0.5)/32 and
lon = (i + 0.5)/32 (j = 0..5759, i = 0..11519). Every 8x8 block of these cells
is one 0.25 deg cell of the coarse input, so a patch of 256 x 256 output cells
(8 x 8 deg) starting at a multiple of 8 cells has exactly the 32 x 32 coarse
input grid the model was trained with. The static fields (land-sea fraction,
elevation) are read from the bundled file on this same lattice (see
docs/ARCHITECTURE.md "Output grid").
"""
from __future__ import annotations

import warnings

import numpy as np

HR_SIZE = 256   # native patch size the model was trained on
LR_SIZE = 32    # coarse input patch size
UPSAMPLE_FACTOR = HR_SIZE // LR_SIZE  # 8

CELLS_PER_DEG = 32                       # 1/32 deg output lattice
N_ROWS, N_COLS = 180 * CELLS_PER_DEG, 360 * CELLS_PER_DEG   # 5760 x 11520

# The model was trained on ocean patches away from the poles; like the
# reference inference scripts, patches stay at least 4 deg from them.
POLE_MARGIN_DEG = 4.0
ROW_MIN = int(POLE_MARGIN_DEG * CELLS_PER_DEG)          # first usable lattice row
ROW_MAX = N_ROWS - ROW_MIN                              # one past the last usable row


def lattice_lat(rows) -> np.ndarray:
    return -90.0 + (np.asarray(rows, dtype=np.float64) + 0.5) / CELLS_PER_DEG


def lattice_lon(cols) -> np.ndarray:
    return (np.asarray(cols, dtype=np.float64) + 0.5) / CELLS_PER_DEG


def build_ocean_grid(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> dict:
    """The output grid for a requested region: the cells of the global 1/32 deg
    lattice inside [lat_min, lat_max] x [lon_min, lon_max], padded (in whole
    8-cell steps, so coarse cells stay aligned) to at least one 256 x 256
    patch and clamped to the supported latitude range.

    Longitudes follow the convention of the request (west negative, or 0-360);
    the box must not cross the 0/360 meridian. Latitudes must lie within
    +/-(90 - POLE_MARGIN_DEG). The returned dict holds 2-D `latitude` and
    `longitude` (float64) plus `origin` = (row, col) of the grid's first cell
    on the global lattice; the static fields are added by the caller.
    """
    lat_lim = 90.0 - POLE_MARGIN_DEG
    if not (-lat_lim <= lat_min < lat_max <= lat_lim):
        raise ValueError(f"latitudes must satisfy -{lat_lim:g} <= lat-min < lat-max <= {lat_lim:g} "
                         f"(the model is used at least {POLE_MARGIN_DEG:g} deg from the poles)")
    if not (lon_min < lon_max) or lon_max - lon_min > 360.0:
        raise ValueError("longitudes must satisfy lon-min < lon-max (west negative, east positive)")
    lon_off = lon_min - (lon_min % 360.0)           # request frame = global frame + lon_off
    g_min, g_max = lon_min % 360.0, lon_min % 360.0 + (lon_max - lon_min)
    if g_max > 360.0:
        raise ValueError("the box must not cross the 0/360 degree meridian (run it in two parts)")

    r_a = int(np.ceil((lat_min + 90.0) * CELLS_PER_DEG - 0.5))
    r_b = int(np.floor((lat_max + 90.0) * CELLS_PER_DEG - 0.5))
    c_a = int(np.ceil(g_min * CELLS_PER_DEG - 0.5))
    c_b = min(int(np.floor(g_max * CELLS_PER_DEG - 0.5)), N_COLS - 1)
    if r_b < r_a or c_b < c_a:
        raise ValueError("the requested box is smaller than one 1/32 deg grid cell")

    def extent(a, b, lo_lim, hi_lim):
        """[a, b] inclusive -> start/stop, multiples of 8, >= HR_SIZE long, inside [lo_lim, hi_lim)."""
        lo = (a // UPSAMPLE_FACTOR) * UPSAMPLE_FACTOR
        hi = -(-(b + 1) // UPSAMPLE_FACTOR) * UPSAMPLE_FACTOR
        if hi - lo < HR_SIZE:                                   # pad to one patch, centred on the box
            lo -= ((HR_SIZE - (hi - lo)) // (2 * UPSAMPLE_FACTOR)) * UPSAMPLE_FACTOR
            hi = lo + HR_SIZE
        if lo < lo_lim:                                         # shift, rather than shrink, at the limits
            lo, hi = lo_lim, max(hi, lo_lim + HR_SIZE)
        if hi > hi_lim:
            lo, hi = min(lo, hi_lim - HR_SIZE), hi_lim
        return max(lo, lo_lim), hi

    r_lo, r_hi = extent(r_a, r_b, ROW_MIN, ROW_MAX)
    c_lo, c_hi = extent(c_a, c_b, 0, N_COLS)
    lat = lattice_lat(np.arange(r_lo, r_hi))
    lon = lattice_lon(np.arange(c_lo, c_hi)) + lon_off
    lon2d, lat2d = np.meshgrid(lon, lat)
    return {"latitude": lat2d, "longitude": lon2d, "origin": (r_lo, c_lo)}


def bbox_to_rowcol(grid: dict, lat_min, lat_max, lon_min, lon_max):
    """Returns the (row,col) bounding rectangle of `grid` that contains the
    requested lat/lon box, plus the exact per-pixel boolean mask (used to
    NaN out any pixels of that rectangle outside the true box). `grid` is
    built with margin around the requested box (build_generic_grid), so
    this always succeeds for a grid built for that same box. Written without
    assuming a regular grid, so it also works for curvilinear grids where a
    lat/lon box is not a rectangle in (row,col) space."""
    lat, lon = grid["latitude"], grid["longitude"]
    mask = (lat >= lat_min) & (lat <= lat_max) & (lon >= lon_min) & (lon <= lon_max)
    if not mask.any():
        raise ValueError(
            "Requested lat/lon bbox does not intersect the grid "
            f"(grid covers roughly lat [{lat.min():.2f},{lat.max():.2f}], "
            f"lon [{lon.min():.2f},{lon.max():.2f}])"
        )
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1, mask


def tile_starts(a0: int, a1: int, size: int, stride: int) -> list[int]:
    """Start indices of `size`-length tiles covering [a0,a1), spaced by
    `stride`, with a final tile snapped to end exactly at a1."""
    if a1 - a0 <= size:
        return [a0]
    starts = list(range(a0, a1 - size, stride))
    if starts[-1] != a1 - size:
        starts.append(a1 - size)
    return starts


def clamp_start(s: int, size: int, n: int) -> int:
    return max(0, min(s, n - size))


def edge_weight_1d(size: int, overlap: int) -> np.ndarray:
    """Trapezoidal feather window: ramps up over the first overlap+1 pixels,
    flat in the middle, ramps down at the end. overlap=0 -> uniform weight 1."""
    o = np.arange(size)
    w = np.minimum(np.minimum(o + 1, overlap + 1), size - o)
    return w.astype(np.float32)


def patch_weight_2d(size: int, overlap: int) -> np.ndarray:
    w1 = edge_weight_1d(size, overlap)
    return w1[:, None] * w1[None, :]


def block_nanmean(x: np.ndarray, factor: int) -> np.ndarray:
    """(C,H,W) -> (C, ceil(H/factor), ceil(W/factor)) NaN-aware block
    average, padded from the (0,0) origin."""
    C, H, W = x.shape
    Hp, Wp = int(np.ceil(H / factor)) * factor, int(np.ceil(W / factor)) * factor
    xp = np.full((C, Hp, Wp), np.nan, dtype=np.float32)
    xp[:, :H, :W] = x
    xp = xp.reshape(C, Hp // factor, factor, Wp // factor, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(xp, axis=(2, 4)).astype(np.float32)
