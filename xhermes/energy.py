"""Ion kinetic energy using the production finite-volume X-Z face stencil."""

import numpy as np

from .load import species_metadata


def _normalised(ds, name):
    field = ds[name]
    if field.attrs.get("units_type") == "SI":
        if "conversion" not in field.attrs:
            raise ValueError(f"Missing normalisation conversion for {name}")
        return field / field.attrs["conversion"]
    return field


def _ion_options(ds):
    section = "evolve_vorticity_ion_energy" if "Eion" in ds else "vorticity"
    return ds.options[section]


def _ion_pressure(ds, species):
    """Recovered ion pressure in normalized units, including density floors."""
    n = _normalised(ds, "N" + species).clip(min=0)
    temperature = "Tion" if "Eion" in ds else "T" + species
    if temperature in ds:
        return n * _normalised(ds, temperature)
    options = ds.options[species]
    floor = (
        options.evaluate_scalar("density_floor") if "density_floor" in options else 1e-7
    )
    limited = n + floor * np.exp(-n / floor)
    return n * _normalised(ds, "P" + species).clip(min=0) / limited


def _core_indices(ds):
    """Physical core Y indices from xBOUT's guard-adjusted topology metadata."""
    m = ds.metadata
    if m.get("ixseps1", m.get("ixseps1g", 0)) <= 0:
        return np.array([], dtype=int)

    # Without toroidal geometry, raw dump indices already exclude Y guards.
    # The two ranges meet for single-null and remain separate for double-null.
    def index(name):
        return m[name + "g"] if name + "g" in m else m[name]

    return np.r_[
        np.arange(index("jyseps1_1") + 1, index("jyseps2_1") + 1),
        np.arange(index("jyseps1_2") + 1, index("jyseps2_2") + 1),
    ]


def pressure_potential(ds):
    """Reconstruct psi in dataset potential units, including physical X guards.

    Use Tion for total energy, or recovered species temperatures for pressure
    evolution. If temperatures are not saved, reconstruct the recovered
    pressure from P/N using the production pressure and density floors.
    Only adjacent physical densities enter the wall guard reconstruction.
    """
    x, y, z = (ds.metadata["bout_" + dim + "dim"] for dim in "xyz")
    mxg = ds.metadata.get("MXG", 0)
    if not ds.metadata.get("keep_xboundaries", True) or mxg < 1:
        raise ValueError(
            "Reconstruct kinetic energy with keep_xboundaries=True and MXG>=1"
        )
    if ds.metadata.get("keep_yboundaries", False):
        raise ValueError("Reconstruct kinetic energy with keep_yboundaries=False")
    options = _ion_options(ds)
    abar = options.evaluate_scalar("average_atomic_mass")
    psi = sum(
        ds.options[s].evaluate_scalar("AA")
        / ds.options[s].evaluate_scalar("charge")
        * _ion_pressure(ds, s)
        / abar
        for s in species_metadata(ds)["ion_species"]
    )
    psi = psi.copy(deep=True)
    # Array assignment avoids coordinate alignment between cell and guard rows.
    dims = psi.dims
    psi = psi.transpose(..., x, y, z)
    data = psi.values.copy()
    data[..., :mxg, :, :] = data[..., mxg : mxg + 1, :, :]
    data[..., -mxg:, :, :] = data[..., -mxg - 1 : -mxg, :, :]
    mode = options["core_psi_wall"].strip() if "core_psi_wall" in options else "neumann"
    if mode == "surface_mean_dc":
        core = _core_indices(ds)
        if core.size:

            def row(name, index):
                return (
                    _normalised(ds, name)
                    .broadcast_like(psi)
                    .transpose(*psi.dims)
                    .values[..., index, :, :]
                )

            area = (
                0.5
                * (row("J", mxg) + row("J", mxg - 1))
                * np.sqrt(0.5 * (row("g11", mxg) + row("g11", mxg - 1)))
                * row("dy", mxg)
                * row("dz", mxg)
            )
            wall = data[..., mxg, :, :]
            mean = (area[..., core, :] * wall[..., core, :]).sum(axis=(-2, -1)) / area[
                ..., core, :
            ].sum(axis=(-2, -1))
            guard = wall + 2 * (
                mean[..., None, None] - wall.mean(axis=-1, keepdims=True)
            )
            data[..., :mxg, core, :] = guard[..., None, core, :]
    elif mode != "neumann":
        raise ValueError(f"Unsupported core_psi_wall={mode}")
    psi = psi.copy(data=data).transpose(*dims)
    if ds.phi.attrs.get("units_type") == "SI":
        psi *= ds.metadata["Tnorm"]
    return psi.assign_attrs(ds.phi.attrs)


def perpendicular_energy(ds, potential=None, *, average_atomic_mass=None):
    """Return kinetic energy density [J/m³] for an explicit drift potential.

    The default is phi+psi (total-ion-energy formulation); pass ds.phi for
    the pressure/vorticity ExB comparison. Potential units match ds.phi.
    Uses arithmetic face/corner averages, nonuniform widths and g13, periodic
    Z and saved X-wall gradients. Physical guards are zero in the result.
    Load the full domain with SI units, X guards retained and Y guards removed.
    average_atomic_mass defaults to the ion-energy or vorticity component's
    coefficient. The default phi+psi uses ion pressure only in both forms.
    """
    x, y, z = (ds.metadata["bout_" + dim + "dim"] for dim in "xyz")
    mxg = ds.metadata.get("MXG", 0)
    if not ds.metadata.get("keep_xboundaries", True) or mxg < 1:
        raise ValueError(
            "Reconstruct kinetic energy with keep_xboundaries=True and MXG>=1"
        )
    if ds.metadata.get("keep_yboundaries", False):
        raise ValueError("Reconstruct kinetic energy with keep_yboundaries=False")
    if potential is None:
        potential = ds.phi + pressure_potential(ds)
    f = potential.transpose(..., x, y, z)
    values = f.values
    if ds.phi.attrs.get("units_type") == "SI":
        values = values / ds.metadata["Tnorm"]

    def metric(name):
        return _normalised(ds, name).broadcast_like(f).transpose(*f.dims).values

    j, dx, dy, dz = (metric(name) for name in ("J", "dx", "dy", "dz"))
    g11, g33, g13 = (metric(name) for name in ("g11", "g33", "g13"))
    if average_atomic_mass is None:
        average_atomic_mass = _ion_options(ds).evaluate_scalar("average_atomic_mass")
    a = average_atomic_mass / metric("Bxy") ** 2

    def xp(v):
        return np.roll(v, -1, axis=-3)

    def zp(v):
        return np.roll(v, -1, axis=-1)

    jump_x, jump_z = xp(values) - values, zp(values) - values
    q = (
        0.25
        * (a + xp(a) + zp(a) + xp(zp(a)))
        * 0.25
        * (j * g13 + xp(j * g13) + zp(j * g13) + xp(zp(j * g13)))
    )
    cross_x = 0.5 * q * (jump_z + xp(jump_z))
    cross_z = 0.5 * q * (jump_x + zp(jump_x))
    fx = (
        0.5 * (a + xp(a)) * (j * g11 * dz + xp(j * g11 * dz)) * jump_x / (dx + xp(dx))
        + 0.5 * (cross_x + np.roll(cross_x, 1, axis=-1))
    ) * dy
    fz = (
        0.5 * (a + zp(a)) * (j * g33 * dx + zp(j * g33 * dx)) * jump_z / (dz + zp(dz))
        + 0.5 * (cross_z + np.roll(cross_z, 1, axis=-3))
    ) * dy
    work_x, work_z = jump_x * fx, jump_z * fz
    result = (
        work_x + np.roll(work_x, 1, axis=-3) + work_z + np.roll(work_z, 1, axis=-1)
    ) / (4 * j * dx * dy * dz)
    result[..., :mxg, :, :] = 0
    result[..., -mxg:, :, :] = 0
    # Use the production energy conversion, including its physical constants.
    pnorm = ds["Eion" if "Eion" in ds else "Pe"].attrs["conversion"]
    return (
        f
        .copy(data=result * pnorm)
        .transpose(*potential.dims)
        .assign_attrs(
            units="J m^-3",
            units_type="SI",
            cell_location="CELL_CENTRE",
            direction_y="Standard",
            long_name="Finite-volume perpendicular kinetic energy",
        )
    )
