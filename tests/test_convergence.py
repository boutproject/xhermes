"""Physical-domain reference norms and observed orders, independent of plots."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from xhermes import convergence_order, field_errors


def slab(nx, nz):
    x = (np.arange(nx + 4) - 1.5) / nx
    z = np.arange(nz) / nz
    shape = (nx + 4, 1, nz)
    phi = x[:, None, None] ** 3 + np.cos(2 * np.pi * z[None, None, :])
    ds = xr.Dataset(
        {"phi": (("x", "y", "z"), phi)},
        attrs={
            "metadata": {
                "bout_xdim": "x",
                "bout_ydim": "y",
                "bout_zdim": "z",
                "bout_tdim": "t",
                "BOUT_VERSION": 6.0,
                "MXG": 2,
                "keep_xboundaries": True,
                "keep_yboundaries": False,
            }
        },
    )
    for name, value in (
        ("dx", 1 / nx),
        ("dy", 1),
        ("dz", 1 / nz),
        ("J", 1),
        ("g11", 1),
        ("g33", 1),
        ("g13", 0),
    ):
        ds[name] = xr.DataArray(np.full(shape, value), dims=("x", "y", "z"))
    ds.phi.attrs["units_type"] = "SI"
    return ds


def test_reference_interpolation_and_volume_weighted_norms():
    reference = slab(64, 73)
    coarse = slab(16, 17)
    coarse["phi"] = (coarse.phi + 0.3).assign_attrs(coarse.phi.attrs)
    # Guards do not enter either norm, even if their field values are invalid.
    coarse.phi.values[[0, 1, -2, -1], :, :] = 1e10
    errors = field_errors(coarse, reference)
    assert_allclose([errors["l2"], errors["linf"]], 0.3, atol=2e-6)
    assert_allclose(list(field_errors(reference, reference).values()), 0)
    # Nonuniform cell volumes distinguish RMS from an unweighted array norm.
    same = slab(16, 17)
    difference = np.arange(16, dtype=float)
    same.phi.values[2:-2, 0, :] += difference[:, None]
    same.J.values[2:-2, 0, :] = (difference + 1)[:, None]
    norms = field_errors(same, slab(16, 17))
    assert_allclose(
        norms["l2"], np.sqrt(np.average(difference**2, weights=difference + 1))
    )
    assert_allclose(norms["linf"], 15)


def test_observed_order_excludes_the_zero_reference():
    assert_allclose(convergence_order([16, 32, 64], [0.04, 0.01, 0]), 2)
    assert_allclose(convergence_order([16, 32, 64, 128], [9, 0.04, 0.005, 0]), 3)
    for sizes, errors in (
        ([16, 32], [1, 0]),
        ([16, 32, 64], [1, 0, 0]),
        ([16, 32, 64], [1, np.nan, 0]),
    ):
        with pytest.raises(ValueError):
            convergence_order(sizes, errors)
