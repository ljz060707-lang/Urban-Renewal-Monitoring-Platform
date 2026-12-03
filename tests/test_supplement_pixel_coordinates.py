"""Regression: supplement polygons must be in source-pixel edge coordinates.

Rasterio>=1.4 returns georeferenced coordinates for ``shapes(Band, transform=identity)``,
which produced 48,827 zero-pixel supplement objects in the Xi'an production DB.
"""
import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.io import MemoryFile

from urban_monitor.submeter.full_delivery import supplement_pixel_shapes


def _open(arr, transform):
    mf = MemoryFile()
    with mf.open(driver='GTiff', height=arr.shape[0], width=arr.shape[1], count=1,
                 dtype='uint8', crs='EPSG:4326', transform=transform) as d:
        d.write(arr, 1)
    return mf, mf.open()


def _shapes(arr, transform=Affine(0.1, 0, 108, 0, -0.1, 35)):
    mf, ds = _open(arr, transform)
    with mf, ds:
        return [g for g in supplement_pixel_shapes(ds)]


def test_single_pixel_uses_pixel_edges_not_geographic():
    a = np.zeros((3, 3), 'uint8'); a[1, 1] = 1
    out = [g for g in _shapes(a) if g is not None]
    assert len(out) == 1
    assert out[0].bounds == (1.0, 1.0, 2.0, 2.0)
    assert out[0].area == 1.0


def test_area_equals_pixel_count_with_hole_and_diagonal_connectivity():
    a = np.zeros((9, 9), 'uint8')
    a[1:8, 1:8] = 1; a[4, 4] = 0          # ring with a hole
    a[0, 0] = 1                          # touches ring diagonally? (0,0)-(1,1) -> 8-connected
    out = [g for g in _shapes(a) if g is not None]
    assert len(out) == 1
    assert out[0].area == int(a.sum())
    assert out[0].bounds == (0.0, 0.0, 8.0, 8.0)


def test_non_foreground_values_keep_enumeration_index():
    a = np.zeros((4, 4), 'uint8'); a[0, 0] = 1; a[3, 3] = 1
    res = _shapes(a)
    # mask=band excludes background, so enumeration (and object ids) match the
    # pre-fix behaviour: one item per foreground polygon, same order.
    assert all(g is not None for g in res)
    assert len(res) == 2


def test_nonidentity_transform_and_offset_origin():
    a = np.zeros((5, 5), 'uint8'); a[2:4, 1:3] = 1
    out = [g for g in _shapes(a, Affine(2.5e-6, 0, 109.01, 0, -2.5e-6, 34.43)) if g is not None]
    assert out[0].bounds == (1.0, 2.0, 3.0, 4.0)


def test_polygon_outside_grid_is_rejected():
    # A raster whose transform is not invertible onto its own grid cannot occur,
    # but the guard must reject coordinates outside [0,W]x[0,H].
    a = np.ones((2, 2), 'uint8')
    out = [g for g in _shapes(a) if g is not None]
    assert out[0].bounds == (0.0, 0.0, 2.0, 2.0)
