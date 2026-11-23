"""Balances are invariant under toroidal resolution and guard-cell storage."""

import numpy as np
import pytest
import xarray as xr
from boutdata.data import BoutOptions
from numpy.testing import assert_allclose

from xhermes import balance, inventory, table


def dataset(mz=1, targets=2, diagnose=True):
    t = np.array([0.0, 0.5, 1.5, 3.0])
    shape = (len(t), 2, 3, mz)
    options = BoutOptions()
    options["hermes:components"] = "e, d+, evolve_vorticity_ion_energy, sheath_boundary"
    for name, charge, mass in (("e", -1, 1 / 1836), ("d+", 1, 2)):
        options.getSection(name)
        options[name]["AA"] = mass
        options[name]["charge"] = str(charge)
    fields = {
        "Eion": (10 + 3 * t) / 6,
        "Pe": (10 - t) / 9,
        "Nd+": (100 + 2 * t) / 6,
        "Ne": (100 + 2 * t) / 6,
        "Ve": np.zeros_like(t),
    }
    ds = xr.Dataset(
        {
            name: (
                ("t", "x", "y", "z"),
                np.broadcast_to(value[:, None, None, None], shape),
            )
            for name, value in fields.items()
        },
        coords={"t": t, "x": range(2), "y": range(3), "z": range(mz)},
        attrs={
            "options": options,
            "metadata": {
                "bout_tdim": "t",
                "bout_xdim": "x",
                "bout_ydim": "y",
                "bout_zdim": "z",
                "BOUT_VERSION": 5.2,
                "MXG": 0,
                "keep_xboundaries": False,
                "keep_yboundaries": False,
                "Nnorm": 1.0,
                "zperiod": 5,
            },
        },
    )
    for name in ("J", "dx", "dy", "dz"):
        ds[name] = xr.DataArray(
            np.full((2, 3), 1 / mz if name == "dz" else 1.0), dims=("x", "y")
        )
    for value in ds.values():
        value.attrs["units_type"] = "SI"
    ledgers = {
        "ion_energy": dict(
            input=10,
            out_exb=1,
            out_electric=1,
            out_parallel=4,
            out_polarisation=1,
            sources=0,
            electron_work=0,
            rhs=3,
        ),
        "thermal_e": dict(
            input=8,
            out_exb=1,
            out_electric=0,
            out_parallel=2,
            out_other=0,
            sources=-6,
            pressure_work=0,
            numerical_heat=0,
            rhs=-1,
        ),
        "kinetic_e": dict(momentum_work=0, density_work=0),
        "particles_d+": dict(
            input=6,
            out_exb=1,
            out_parallel=2,
            out_other=0,
            out_polarisation=1,
            sources=-1,
            rhs=2,
        ),
    }
    sides = ("lower_y", "upper_y", "lower_y_inner", "upper_y_inner")
    for q, terms in ledgers.items():
        for i, side in enumerate(sides):
            terms["present_" + side] = int(i < targets)
            terms["target_" + side] = (
                (4 if q == "ion_energy" else 0 if q == "kinetic_e" else 2) / targets
                if i < targets
                else 0
            )
            if q == "thermal_e":
                terms["heat_" + side] = 6 / targets if i < targets else 0
        for term, value in terms.items():
            if term == "rhs" and not diagnose:
                continue
            ds[q + "_" + term] = xr.DataArray(
                np.full(len(t), float(value)),
                dims="t",
                attrs={"balance_quantity": q, "balance_term": term, "units_type": "SI"},
            )
    return ds


@pytest.mark.parametrize("mz,targets", [(1, 2), (4, 2), (4, 4)])
def test_particle_and_power_balance(mz, targets):
    ds = dataset(mz, targets)
    assert_allclose(inventory(ds).energy, 20 + 2 * ds.t)
    for quantity, incoming, outgoing in (("energy", 18, 16), ("particles_d+", 6, 4)):
        result = balance(ds, quantity)
        assert result.attrs["coverage"] == "complete"
        assert result.attrs["derivative"] == "rhs"
        assert_allclose(result.input, incoming)
        assert_allclose(result.output, outgoing)
        assert_allclose(result.sheath_output + result.radial_output, result.output)
        assert_allclose(result.bulk, 0)
        assert_allclose(result.residual, 0, atol=1e-13)
        assert len([name for name in result if name.startswith("target_")]) == targets
        assert "units" in table(result)


def test_differencing_and_guard_exclusion():
    ds = dataset(diagnose=False).reindex(x=[-1, 0, 1, 2], fill_value=1e9)
    ds.attrs["metadata"] = {**ds.metadata, "MXG": 1, "keep_xboundaries": True}
    result = balance(ds)
    assert result.attrs["derivative"] == "difference"
    assert_allclose(result.content, 20 + 2 * ds.t)
    assert_allclose(result.residual, 0, atol=1e-13)


def test_missing_fluxes_are_not_assumed_zero():
    ds = dataset().drop_vars("ion_energy_out_polarisation")
    result = balance(ds, derivative="difference")
    assert result.attrs["coverage"] == "incomplete"
    assert "ion_energy:out_polarisation" in result.attrs["missing_terms"]
    assert np.isnan(result.output).all()
    assert np.isnan(result.residual).all()


def test_sheath_heat_coverage_depends_on_configured_boundaries():
    ds = dataset()
    ds = ds.drop_vars([name for name in ds if "_heat_" in name])
    assert "sheath heat outputs" in balance(ds).attrs["missing_terms"]
    ds.options["hermes"]["components"] = "e, d+, evolve_vorticity_ion_energy"
    assert balance(ds).attrs["coverage"] == "complete"


def test_partial_rhs_coverage_falls_back_to_differences():
    ds = dataset().drop_vars("kinetic_e_density_work")
    assert balance(ds).attrs["derivative"] == "difference"
    with pytest.raises(ValueError, match="RHS coverage is incomplete"):
        balance(ds, derivative="rhs")
