"""Observable energy and conservation properties, independent of plotting."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose
from test_balance import dataset

from xhermes import inventory, perpendicular_energy, pressure_potential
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
