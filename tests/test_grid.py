"""The output grid (build_ocean_grid): the model's global 1/32 deg lattice,
aligned so every patch has the trained 0.25 deg coarse grid. No GPU/network
required."""
import numpy as np
import pytest

from oceandiff.data.grid import (
    CELLS_PER_DEG, HR_SIZE, UPSAMPLE_FACTOR, bbox_to_rowcol, build_ocean_grid, lattice_lat, lattice_lon,
)


@pytest.mark.parametrize("box", [
    (24, 32, -95, -87),      # exactly one patch (the Gulf example's first tile)
    (24, 31, -98, -80),      # wider than one patch
    (30, 31, -80, -79),      # tiny box, padded to one patch
    (-40, -35, 170, 175),    # southern hemisphere
    (0, 1, 359, 360),        # up to the 0/360 meridian
    (-86, -85, 10, 11),      # at the southern limit
    (85, 86, 0, 1),          # at the northern limit
])
def test_grid_covers_box_and_is_aligned(box):
    lat_min, lat_max, lon_min, lon_max = box
    grid = build_ocean_grid(*box)
    ny, nx = grid["latitude"].shape
    assert ny >= HR_SIZE and nx >= HR_SIZE
    r0, c0 = grid["origin"]
    assert r0 % UPSAMPLE_FACTOR == 0 and c0 % UPSAMPLE_FACTOR == 0       # coarse cells stay aligned
    assert grid["latitude"].min() >= -86 and grid["latitude"].max() <= 86
    row0, row1, col0, col1, mask = bbox_to_rowcol(grid, *box)
    inside = grid["latitude"][mask]
    assert inside.min() >= lat_min and inside.max() <= lat_max
    # every cell of the box is on the global lattice
    assert np.allclose(grid["latitude"][:, 0], lattice_lat(np.arange(r0, r0 + ny)))
    assert np.allclose(grid["longitude"][0, :] % 360, lattice_lon(np.arange(c0, c0 + nx)))


def test_one_patch_box_has_exactly_256_cells():
    grid = build_ocean_grid(24, 32, -95, -87)
    assert grid["latitude"].shape == (HR_SIZE, HR_SIZE)
    assert grid["latitude"][0, 0] == pytest.approx(24 + 0.5 / CELLS_PER_DEG)


def test_longitude_follows_the_request_convention():
    west = build_ocean_grid(24, 32, -95, -87)
    east = build_ocean_grid(24, 32, 265, 273)
    assert west["longitude"].min() < 0 and east["longitude"].min() > 0
    assert np.allclose(west["longitude"] % 360, east["longitude"] % 360)


@pytest.mark.parametrize("box", [
    (80, 90, 0, 10),         # too close to the north pole
    (-90, -80, 0, 10),       # too close to the south pole
    (10, 20, 350, 370),      # crosses the 0/360 meridian
    (10, 20, -5, 5),         # crosses the 0/360 meridian
    (20, 10, 0, 10),         # reversed latitudes
])
def test_unsupported_boxes_are_rejected(box):
    with pytest.raises(ValueError):
        build_ocean_grid(*box)
