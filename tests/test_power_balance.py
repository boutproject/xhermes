"""Observable energy and conservation properties, independent of plotting."""

import warnings

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose
from test_balance import dataset

from xhermes import (
    inventory,
    perpendicular_energy,
    power_balance,
    power_balance_parts,
    pressure_potential,
)
from xhermes.balance import _kinetic, _target_outputs, _terms
from xhermes.power_balance import interval_balance


def kinetic_dataset():
    ds = dataset(mz=7).reindex(x=range(6), fill_value=1)
    ds.attrs["metadata"].update(
        MXG=1,
        keep_xboundaries=True,
        Tnorm=1,
        topology="lower-single-null",
        ixseps1=3,
        jyseps1_1g=0,
        jyseps2_1g=1,
        jyseps1_2g=1,
        jyseps2_2g=1,
    )
    ds.options["evolve_vorticity_ion_energy:average_atomic_mass"] = 2
    ds.options["evolve_vorticity_ion_energy:core_psi_wall"] = "surface_mean_dc"
    x, z = ds.x, ds.z
    ds["phi"] = (0.2 * x**2 + np.cos(z)).broadcast_like(ds.Eion)
    ds["phi"].attrs.update(units_type="SI", conversion=1)
    ds["Tion"] = xr.ones_like(ds.phi).assign_attrs(units_type="SI", conversion=1)
    ds["Nd+"] = xr.ones_like(ds.phi).assign_attrs(units_type="SI", conversion=1)
    ds.Eion.attrs["conversion"] = 1.602176634e-19
    ds.Pe.attrs["conversion"] = ds.Eion.attrs["conversion"]
    for name, value in (("Bxy", 1), ("g11", 2 + 0.1 * x), ("g33", 1), ("g13", 0.1)):
        ds[name] = xr.ones_like(ds.phi.isel(t=0, drop=True)) * value
    for name in ("Bxy", "g11", "g33", "g13", "J", "dx", "dy", "dz"):
        ds[name].attrs.update(units_type="SI", conversion=1)
    return ds


def test_perpendicular_energy_gauge_scaling_and_constant():
    ds = kinetic_dataset()
    reference = perpendicular_energy(ds, ds.phi)
    assert float(reference.sum()) > 0
    assert_allclose(perpendicular_energy(ds, ds.phi + 13), reference, atol=1e-30)
    assert_allclose(perpendicular_energy(ds, 3 * ds.phi), 9 * reference, atol=1e-30)
    assert_allclose(perpendicular_energy(ds, xr.ones_like(ds.phi)), 0)
    assert_allclose(reference.isel(x=[0, -1]), 0)
    # The explicit-potential primitive also works without the Eion reservoir.
    assert_allclose(
        perpendicular_energy(ds.drop_vars("Eion"), ds.phi, average_atomic_mass=2),
        reference,
    )


def test_density_floor_velocity_and_nonnegative_state():
    ds = dataset()
    ds = ds.drop_vars("Ve")
    ds.options["e:density_floor"] = 0.25
    ds["Ne"] = xr.full_like(ds.Ne, 0.1)
    mass = 1.67262192369e-27 / 1836
    ds["NVe"] = xr.full_like(ds.Ne, mass)
    expected = 0.5 * mass * 0.1 / (0.1 + 0.25 * np.exp(-0.1 / 0.25)) ** 2
    assert_allclose(_kinetic(ds, "e"), expected)
    # Extra diagnosed velocity must not change the ordinary NV/N reconstruction.
    ds["Ve"] = xr.full_like(ds.Ne, 10)
    assert_allclose(_kinetic(ds, "e"), expected)
    ds["Ne"] = -ds.Ne
    assert_allclose(_kinetic(ds, "e"), 0)


def test_inventory_preserves_stored_energy_and_floor_defect():
    ds = kinetic_dataset()
    # A floored recovered pressure must not be used to replace the stored energy.
    ds["Tion"] = xr.zeros_like(ds.Tion).assign_attrs(ds.Tion.attrs)
    result = inventory(ds, split_ions=True)
    assert_allclose(
        result.ion_thermal + result.ion_parallel + result.ion_perpendicular,
        result.ion_energy,
    )
    assert_allclose(
        result.energy,
        result.ion_energy + result.electron_thermal + result.electron_parallel,
    )
    assert_allclose(result.ion_pressure_thermal, 0)
    assert float(abs(result.ion_reconstruction_error).max()) > 0


def test_pressure_inventory_matches_energy_form_and_retains_recovery_defect():
    ds = kinetic_dataset()
    ds.options["evolve_vorticity_ion_energy:core_psi_wall"] = "neumann"
    ds.options["vorticity:average_atomic_mass"] = 2
    pnorm = ds.Eion.attrs["conversion"]
    pressure = (pnorm * ds.Tion * ds["Nd+"]).assign_attrs(
        units_type="SI", conversion=pnorm
    )
    ds["Eion"] = (1.5 * pressure + perpendicular_energy(ds)).assign_attrs(ds.Eion.attrs)
    native = inventory(ds, split_ions=True)
    evolved_pressure = ds.drop_vars(["Eion", "Tion"]).assign({"Pd+": pressure})
    reconstructed = inventory(evolved_pressure, split_ions=True)
    for name in ("ion_pressure_thermal", "ion_perpendicular", "ion_energy", "energy"):
        assert_allclose(reconstructed[name], native[name], atol=1e-28)
    assert_allclose(native.ion_reconstruction_error, 0, atol=1e-28)
    # Temperature is not normally saved by evolve_pressure. Recover the same
    # N*T state from raw P using its soft density floor, and retain the defect.
    evolved_pressure["Nd+"] = (1e-8 * evolved_pressure["Nd+"]).assign_attrs(
        ds["Nd+"].attrs
    )
    recovered = inventory(evolved_pressure, split_ions=True)
    fraction = 1e-8 / (1e-8 + 1e-7 * np.exp(-0.1))
    assert_allclose(
        recovered.ion_pressure_thermal, fraction * reconstructed.ion_pressure_thermal
    )
    assert float(recovered.ion_pressure_recovery_error.max()) < 0
    assert_allclose(
        pressure_potential(evolved_pressure), fraction * pressure_potential(ds)
    )


@pytest.mark.parametrize("targets", [2, 4])
def test_target_aggregation_and_interval_mean_identities(targets):
    ds = dataset(targets=targets)
    target = _target_outputs(
        _terms(ds), ["ion_energy", "thermal_e"], xr.zeros_like(ds.t), energy=True
    )
    assert len([n for n in target if n.startswith("target_")]) == targets
    assert_allclose(target.sheath_output, 12)
    energy = xr.DataArray(20 + 2 * ds.t.values, dims="t", coords={"t": ds.t})
    native = xr.Dataset({
        "input": 18 + ds.t,
        "targets": target.sheath_output,
        "core": xr.full_like(ds.t, 1),
        "outer": 3 + ds.t,
    })
    history, means = interval_balance(native, energy)
    assert_allclose(history.imbalance, 0, atol=1e-14)
    assert_allclose(means.storage, -(energy[-1] - energy[0]) / (ds.t[-1] - ds.t[0]))
    assert_allclose(means.imbalance, sum(means[n] for n in means if n != "imbalance"))
    assert_allclose(means.input, 19.5)
    # Missing boundary export remains a measurable defect, never a residual wall flux.
    broken, _ = interval_balance(native.assign(targets=native.targets - 5), energy)
    assert_allclose(broken.imbalance - history.imbalance, 5)
    assert_allclose(broken.outer, history.outer)
    with pytest.raises(ValueError, match="strictly increasing"):
        interval_balance(native.isel(t=[0, 0]), energy.isel(t=[0, 0]))


def power_parts_dataset(topology):
    targets = 4 if "double" in topology else 2
    ds = dataset(targets=targets).reindex(y=range(12), fill_value=0)
    ds.metadata.update(topology=topology, ny_inner=6)
    t = ds.t

    def ledger(q, term, value):
        ds[q + "_" + term] = (xr.zeros_like(t) + value).assign_attrs(
            balance_quantity=q, balance_term=term, units_type="SI"
        )

    ledger("ion_energy", "input", 10 + t)
    ledger("thermal_e", "input", 8 + 2 * t)
    for j, side in enumerate(
        ["lower_y", "upper_y", "lower_y_inner", "upper_y_inner"][:targets]
    ):
        weight = j + 1
        ledger("ion_energy", "target_" + side, weight * (2 + t))
        ledger("thermal_e", "target_" + side, weight * (3 - 0.2 * t))
        ledger("kinetic_e", "target_" + side, weight * 0.01 * (1 + t))
        ledger("electrical", "target_" + side, weight * (-0.4 + 0.3 * t))
        ledger("thermal_d+", "heat_" + side, 0)
        ledger("thermal_e", "heat_" + side, weight * 0.7)
    ledger("ion_energy", "radial_polarisation_core", -(1 + 0.1 * t))
    ledger("ion_energy", "radial_polarisation_pf", -(2 + 0.1 * t))
    ledger("ion_energy", "radial_polarisation_outer", 4 + 0.5 * t)
    ledger("electrical", "perpendicular", 2 - 0.4 * t)
    energy = xr.Dataset({
        "ion_energy": 20 + 2 * t,
        "electron_thermal": 10 - 0.5 * t,
        "electron_parallel": 0.1 + 0.02 * t,
    })
    energy["energy"] = sum(energy.values())
    return ds, energy


@pytest.mark.parametrize(
    "topology", ["lower-single-null", "upper-single-null", "double-null"]
)
def test_power_segments_preserve_totals_signs_weighting_and_target_locations(topology):
    ds, energy = power_parts_dataset(topology)
    targets = 4 if "double" in topology else 2
    weight = targets * (targets + 1) / 2
    budget = _target_outputs(
        _terms(ds), ["ion_energy", "thermal_e"], xr.zeros_like(ds.t), energy=True
    )
    native = xr.Dataset({
        "input": ds.ion_energy_input + ds.thermal_e_input,
        "targets": budget.sheath_output,
        "core": ds.ion_energy_radial_polarisation_core,
        "outer": ds.ion_energy_radial_polarisation_pf
        + ds.ion_energy_radial_polarisation_outer
        + ds.electrical_perpendicular,
    })
    _, means = interval_balance(native, energy.energy)
    for mode in ["species", "location", "process"]:
        parts = power_balance_parts(ds, energy, target_breakdown=mode)
        assert list(parts.channel.values) == list(means)
        assert_allclose(
            parts.sum("component"), [float(means[n]) for n in means], atol=1e-13
        )
        assert_allclose(parts.sel(channel="input", component="Ion energy"), 11.5)
        assert_allclose(parts.sel(channel="input", component="Electron energy"), 11)
        assert_allclose(parts.sel(channel="outer", component="PF polarisation"), 2.15)
        assert_allclose(parts.sel(channel="outer", component="SOL polarisation"), -4.75)
        assert_allclose(parts.sel(channel="targets").sum(), -6.975 * weight)
        assert parts.attrs["units"] == "W"
        if mode == "species":
            assert_allclose(
                parts.sel(channel="targets", component="Ion energy"), -3.5 * weight
            )
            assert_allclose(
                parts.sel(channel="targets", component="Electron energy"),
                -3.425 * weight,
            )
            assert not any("kinetic" in n.lower() for n in parts.component.values)
        elif mode == "process":
            assert_allclose(
                parts.sel(channel="targets", component="Additional ion sheath heat"), 0
            )
        else:
            if "double" in topology:
                labels = {
                    "Inner lower target": 1,
                    "Outer lower target": 2,
                    "Inner upper target": 4,
                    "Outer upper target": 3,
                }
            elif "lower" in topology:
                labels = {"Inner divertor target": 1, "Outer divertor target": 2}
            else:
                labels = {"Inner divertor target": 2, "Outer divertor target": 1}
            for label, w in labels.items():
                assert_allclose(
                    parts.sel(channel="targets", component=label), -6.975 * w
                )
    with pytest.raises(ValueError, match="Missing measured power ledger"):
        power_balance_parts(ds.drop_vars("electrical_target_upper_y"), energy)
    bad = ds.copy(deep=True)
    bad.thermal_e_input.values[1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        power_balance_parts(bad, energy)
    with pytest.raises(ValueError, match="output times differ"):
        power_balance_parts(ds, energy.assign_coords(t=energy.t + 0.1))


def test_storage_segments_retain_stored_energy_and_combine_electron_kinetic():
    ds, energy = power_parts_dataset("lower-single-null")
    energy["ion_thermal"] = -3 + 0.5 * energy.t
    energy["ion_parallel"] = 10 - energy.t
    energy["ion_perpendicular"] = 4 + 0.25 * energy.t
    energy["ion_pressure_thermal"] = xr.zeros_like(energy.t)
    energy["ion_energy"] = (
        energy.ion_thermal + energy.ion_parallel + energy.ion_perpendicular
    )
    energy["energy"] = (
        energy.ion_energy + energy.electron_thermal + energy.electron_parallel
    )
    parts = power_balance_parts(ds, energy).sel(channel="storage")
    assert_allclose(parts.sel(component="Ion energy"), 0.25)
    assert_allclose(parts.sel(component="Electron energy"), 0.48)
    assert_allclose(parts.sum(), 0.73)
    assert_allclose(
        parts.sum(),
        -float(energy.energy[-1] - energy.energy[0])
        / float(energy.t[-1] - energy.t[0]),
    )
    without_kinetic = power_balance_parts(
        ds, energy.assign(electron_parallel=xr.zeros_like(energy.t))
    ).sel(channel="storage")
    assert_allclose(
        parts.sel(component="Electron energy")
        - without_kinetic.sel(component="Electron energy"),
        -0.02,
    )


def closed_power_dataset():
    ds = kinetic_dataset()
    ds.options["hermes:components"] = (
        "e, d+, evolve_vorticity_ion_energy, polarisation_drift, "
        "diamagnetic_drift, sheath_boundary"
    )
    for key, value in {
        "evolve_vorticity_ion_energy:radial_boundary": "no_slip_core_zero_current",
        "evolve_vorticity_ion_energy:core_diamagnetic_face": "surface_mean",
        "evolve_vorticity_ion_energy:core_reynolds_ac": "closed",
        "evolve_vorticity_ion_energy:diamagnetic_target_current": "closed",
        "evolve_vorticity_ion_energy:phi_solver": "fv",
        "polarisation_drift:implementation": "conservative",
        "polarisation_drift:chi_solver": "fv",
        "diamagnetic_drift:form": "divergence",
        "diamagnetic_drift:radial_boundary": "closed_average",
        "e:type": "quasineutral, evolve_pressure, evolve_momentum",
        "d+:type": "evolve_density, evolve_momentum",
        "e:bndry_flux": "false",
        "d+:bndry_flux": "false",
        "e:poloidal_flows": "false",
        "d+:poloidal_flows": "false",
    }.items():
        ds.options[key] = value
    ds["Vd+"] = xr.zeros_like(ds.Ve).assign_attrs(units_type="SI")

    def ledger(q, term, value=0):
        ds[q + "_" + term] = (xr.zeros_like(ds.t) + value).assign_attrs(
            balance_quantity=q, balance_term=term, units_type="SI"
        )

    for q in ["ion_energy", "thermal_e"]:
        ledger(q, "out_exb")
        ledger(q, "out_diamagnetic")
    for region in ["core", "pf", "outer"]:
        ledger("ion_energy", "radial_polarisation_" + region)
    ledger("electrical", "perpendicular")
    for side in ["lower_y", "upper_y", "lower_y_inner", "upper_y_inner"]:
        ledger("electrical", "target_" + side)
        ledger("thermal_d+", "heat_" + side)
    for channel in ["chi", "reynolds", "viscous", "other"]:
        for weight in ["phi", "psi_dc", "psi_ac"]:
            ds[f"wall_power_core_{channel}_{weight}"] = xr.zeros_like(ds.t)
    return ds


def test_exb_warning_abort_and_single_imbalance_contribution():
    baseline = closed_power_dataset()
    with warnings.catch_warnings(record=True) as caught:
        _, reference, _ = power_balance(baseline)
    assert not caught
    tiny = baseline.copy(deep=True)
    tiny.ion_energy_out_exb.values[:] = 1e-9
    with warnings.catch_warnings(record=True) as caught:
        power_balance(tiny)
    assert not caught
    from xhermes.balance import _integral

    volume = _integral(baseline.isel(x=slice(1, -1)), xr.ones_like(baseline.Eion)).isel(
        t=0
    )
    for ion, electron in [(0.002, 0.003), (-0.002, -0.003), (500, 500)]:
        ds = baseline.copy(deep=True)
        ds.ion_energy_out_exb.values[:] = ion
        ds.thermal_e_out_exb.values[:] = electron
        # The measured inventory loses (or gains) the supplied ExB power.
        ds["Eion"] = (ds.Eion - (ion + electron) * ds.t / volume).assign_attrs(
            ds.Eion.attrs
        )
        with pytest.warns(RuntimeWarning, match="ExB conservation residual") as caught:
            history, means, energy = power_balance(ds)
        assert len(caught) == 1
        assert len(history) == 6
        assert_allclose(
            means.imbalance - reference.imbalance, ion + electron, atol=1e-10
        )
        assert_allclose(means.attrs["exb_mean_W"], ion + electron)
        assert_allclose(means.attrs["exb_total_max_W"], abs(ion + electron))
        parts = power_balance_parts(ds, energy)
        assert_allclose(
            parts.sum("component"), [float(means[n]) for n in means], atol=1e-10
        )
    for ion, electron in [(1001, 0), (600, 500), (1500, -1500)]:
        ds = baseline.copy(deep=True)
        ds.ion_energy_out_exb.values[1] = ion
        ds.thermal_e_out_exb.values[1] = electron
        with pytest.raises(ValueError, match="1000 W abort threshold"):
            power_balance(ds)
    bad = baseline.copy(deep=True)
    bad.ion_energy_out_exb.values[1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite ExB"):
        power_balance(bad)
