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
            radial_polarisation_inner=0.6,
            radial_polarisation_outer=0.4,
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
        if quantity == "energy":
            assert_allclose(result.input_ion, 10)
            assert_allclose(result.input_electron, 8)
            frame = table(result)
            assert list(frame.index[:6]) == [
                "input_power",
                "output_power",
                "content_rate",
                "power_imbalance",
                "input_ion",
                "input_electron",
            ]
            assert_allclose(frame.loc["power_imbalance", "value"], 0)
            assert_allclose(
                frame.loc[["input_ion", "input_electron"], "value"], [10, 8]
            )
            assert (frame.loc[["input_ion", "input_electron"], "units"] == "W").all()
            assert_allclose(result.radial_polarisation_inner, 0.6)
            assert_allclose(result.radial_polarisation_outer, 0.4)
            assert_allclose(result.bulk_sources, -6)
            assert_allclose(result.bulk_transport_reclassification, 6)
        assert_allclose(result.output, outgoing)
        assert_allclose(result.sheath_output + result.remaining_output, result.output)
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


def test_single_saved_state_can_use_rhs():
    ds = dataset().isel(t=[-1])
    assert_allclose(balance(ds).residual, 0, atol=1e-13)
    with pytest.raises(ValueError, match="Differencing requires"):
        balance(ds, derivative="difference")


def test_electrical_work_diagnostics_do_not_change_the_balance():
    ds = dataset()
    for quantity, term, value in (
        ("ion_energy", "electron_parallel_work", -3),
        ("kinetic_e", "electric_work", 1),
        ("thermal_e", "parallel_electric_transport", 1.5),
    ):
        ds[quantity + "_" + term] = xr.full_like(
            ds.ion_energy_input, value
        ).assign_attrs(balance_quantity=quantity, balance_term=term)
    result = balance(ds)
    assert_allclose(result.parallel_electric_mismatch, -0.5)
    assert_allclose(result.output, 16)
    assert_allclose(result.residual, 0, atol=1e-13)


@pytest.mark.parametrize("targets", [2, 4])
def test_sheath_electrical_power_is_counted_once(targets):
    ds = dataset(targets=targets)
    for index, side in enumerate((
        "lower_y",
        "upper_y",
        "lower_y_inner",
        "upper_y_inner",
    )):
        ds["electrical_target_" + side] = xr.full_like(
            ds.ion_energy_input, 1 / targets if index < targets else 0
        ).assign_attrs(balance_quantity="electrical", balance_term="target_" + side)
    ds["electrical_perpendicular"] = xr.full_like(ds.ion_energy_input, 2).assign_attrs(
        balance_quantity="electrical", balance_term="perpendicular"
    )
    ds["ion_energy_out_electric"] = xr.full_like(ds.ion_energy_out_electric, 3)
    # An unbalanced bulk source changes the content rate, not external input.
    ds["ion_energy_sources"] = xr.full_like(ds.ion_energy_sources, 5.68e3)
    ds["ion_energy_rhs"] = xr.full_like(ds.ion_energy_rhs, 3 + 5.68e3 - 2)
    result = balance(ds)
    assert_allclose(result.output, 18)
    assert_allclose(result.sheath_output, 13)
    assert_allclose(result.remaining_output, 5)
    assert_allclose(result.out_electric_perpendicular, 2)
    assert_allclose(result.sheath_electric_lower_y, 1 / targets)
    assert_allclose(result.target_lower_y, 13 / targets)
    assert (
        len([name for name in result if name.startswith("sheath_electric_")]) == targets
    )
    # The power imbalance must expose bulk work even when the ledger closes.
    frame = table(result)
    assert_allclose(frame.loc["power_imbalance", "value"], -5.68e3)
    assert_allclose(frame.loc["residual", "value"], 0)
    assert frame.index.get_loc("sheath_output") < frame.index.get_loc("bulk")


@pytest.mark.parametrize("mz", [1, 4])
def test_radial_powers_from_saved_production_faces(mz):
    ds = dataset(mz).drop_vars([
        "ion_energy_radial_polarisation_inner",
        "ion_energy_radial_polarisation_outer",
    ])
    ds = ds.reindex(x=[-1, 0, 1, 2], fill_value=1e9)
    ds.attrs["metadata"] = {**ds.metadata, "MXG": 1, "keep_xboundaries": True}
    flow = np.zeros((len(ds.t), 4, 3, mz))
    flow[:, 0, :, :] = -0.6 / (3 * mz)
    flow[:, 2, :, :] = 0.4 / (3 * mz)
    ds["polarisation_flux_x"] = xr.DataArray(flow, dims=("t", "x", "y", "z"))
    ds["polarisation_wall_energy_weight"] = xr.ones_like(ds.polarisation_flux_x)
    result = balance(ds)
    assert_allclose(result.radial_polarisation_inner, 0.6)
    assert_allclose(result.radial_polarisation_outer, 0.4)
    assert_allclose(result.output, 16)
    assert_allclose(result.residual, 0, atol=1e-13)


@pytest.mark.parametrize("legacy_inner", [False, True])
def test_radial_powers_from_regional_ledgers(legacy_inner):
    ds = dataset(diagnose=False)
    if legacy_inner:
        # Regional ledgers take precedence over a conflicting legacy total.
        ds["ion_energy_radial_polarisation_inner"] = xr.full_like(
            ds.ion_energy_radial_polarisation_inner, 123
        )
    else:
        ds = ds.drop_vars("ion_energy_radial_polarisation_inner")
    for side, value in (("core", 0.8), ("pf", -0.2)):
        term = "radial_polarisation_" + side
        ds["ion_energy_" + term] = xr.full_like(
            ds.ion_energy_input, value
        ).assign_attrs(balance_quantity="ion_energy", balance_term=term)
    result = balance(ds)
    assert result.attrs["derivative"] == "difference"
    assert_allclose(result.radial_polarisation_core, 0.8)
    assert_allclose(result.radial_polarisation_pf, -0.2)
    assert_allclose(result.radial_polarisation_inner, 0.6)
    assert_allclose(result.radial_polarisation_outer, 0.4)
    assert_allclose(result.output, 16)
    assert_allclose(result.residual, 0, atol=1e-13)
    frame = table(result)
    assert_allclose(frame.loc["radial_polarisation_core", "value"], 0.8)
    assert_allclose(frame.loc["radial_polarisation_pf", "value"], -0.2)
    assert frame.loc["radial_polarisation_pf", "units"] == "W"
