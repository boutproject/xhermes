"""Six-channel power balance for the closed-core ion-energy turbulence example."""

import numpy as np
import xarray as xr

from .balance import _polarisation_radial, _target_outputs, _terms, inventory
from .load import species_metadata

CHANNEL_LABELS = {
    "input": "External input",
    "targets": "Divertor targets",
    "core": "Core boundary",
    "outer": "Outer boundaries (PF + SOL)",
    "storage": "Energy accumulation (−dE/dt)",
    "imbalance": "Imbalance",
}


def _option(ds, section, key, default):
    if section not in ds.options or key not in ds.options[section]:
        return default
    value = ds.options[section][key]
    if isinstance(default, bool):
        if isinstance(value, str) and value.strip().lower() in (
            "true",
            "false",
            "yes",
            "no",
            "1",
            "0",
        ):
            return value.strip().lower() in ("true", "yes", "1")
        return bool(ds.options[section].evaluate_scalar(key))
    return (
        value.strip()
        if isinstance(default, str)
        else ds.options[section].evaluate_scalar(key)
    )


def _validate_options(ds):
    ions = species_metadata(ds)["ion_species"]
    if len(ions) != 1:
        raise ValueError("This power balance supports exactly one ion species")
    components = {
        c.strip()
        for c in _option(ds, "hermes", "components", "").strip(" ()\t\n").split(",")
    }
    supported = {
        "e",
        *ions,
        "sound_speed",
        "evolve_vorticity_ion_energy",
        "polarisation_drift",
        "sheath_boundary",
        "braginskii_collisions",
        "braginskii_friction",
        "braginskii_heat_exchange",
        "diamagnetic_drift",
        "classical_diffusion",
        "braginskii_conduction",
    }
    unknown = components - supported
    if unknown:
        raise ValueError(f"Unaccounted components: {sorted(unknown)}")
    required_components = {
        "e",
        *ions,
        "evolve_vorticity_ion_energy",
        "polarisation_drift",
        "diamagnetic_drift",
        "sheath_boundary",
    }
    if not required_components <= components:
        raise ValueError("Missing required ion-energy, drift or sheath components")
    requirements = {
        ("evolve_vorticity_ion_energy", "radial_boundary"): (
            "no_slip_core_zero_current",
            "default",
        ),
        ("evolve_vorticity_ion_energy", "core_psi_wall"): (
            "surface_mean_dc",
            "neumann",
        ),
        ("evolve_vorticity_ion_energy", "core_diamagnetic_face"): (
            "surface_mean",
            "open",
        ),
        ("evolve_vorticity_ion_energy", "core_reynolds_ac"): ("closed", "open"),
        ("evolve_vorticity_ion_energy", "diamagnetic_target_current"): (
            "closed",
            "open",
        ),
        ("evolve_vorticity_ion_energy", "phi_solver"): ("fv", "spectral"),
        ("polarisation_drift", "implementation"): ("conservative", "legacy"),
        ("polarisation_drift", "chi_solver"): ("fv", "spectral"),
        ("polarisation_drift", "polarisation_ac_boundary"): ("neumann", "neumann"),
        ("diamagnetic_drift", "form"): ("divergence", "legacy"),
        ("e", "p_div_v"): (False, False),
    }
    for (section, key), (required, default) in requirements.items():
        if _option(ds, section, key, default) != required:
            raise ValueError(f"Power balance requires {section}:{key}={required}")
    if _option(ds, "diamagnetic_drift", "radial_boundary", "open") not in (
        "closed",
        "closed_average",
    ):
        raise ValueError("Power balance requires closed diamagnetic radial transport")
    poloidal = _option(ds, "evolve_vorticity_ion_energy", "poloidal_flows", False)
    for s in ["e", *ions]:
        if _option(ds, s, "bndry_flux", True):
            raise ValueError(f"Power balance requires {s}:bndry_flux=false")
        if _option(ds, s, "poloidal_flows", True) != poloidal:
            raise ValueError(f"Inconsistent {s}:poloidal_flows")
        kinds = {v.strip() for v in _option(ds, s, "type", "").split(",")}
        expected = (
            {"quasineutral", "evolve_pressure", "evolve_momentum"}
            if s == "e"
            else {"evolve_density", "evolve_momentum"}
        )
        if kinds != expected:
            raise ValueError(
                f"Power balance requires {s}:type={','.join(sorted(expected))}"
            )
    return components


def interval_balance(native, energy):
    """Signed interval powers [W] and duration-weighted means [W].

    Native boundary powers are outward-positive; input is inward-positive.
    Storage is the negative secant derivative of the actual total energy [J].
    Coordinates t are seconds. No full-torus extrapolation is applied.
    """
    times = np.asarray(energy.t)
    dt = np.diff(times)
    if len(times) < 2 or not np.isfinite(times).all() or not (dt > 0).all():
        raise ValueError(
            "Require at least two finite, strictly increasing output times"
        )
    if not np.array_equal(native.t, energy.t):
        raise ValueError("Power and energy output times differ")
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite domain energy")
    values = {}
    for name in ("input", "targets", "core", "outer"):
        power = np.asarray(native[name])
        if not np.isfinite(power).all():
            raise ValueError(f"Missing or nonfinite power: {name}")
        values[name] = (
            "t",
            (power[:-1] + power[1:]) / 2 * (1 if name == "input" else -1),
        )
    values["storage"] = ("t", -np.diff(energy.values) / dt)
    history = xr.Dataset(values, coords={"t": (times[:-1] + times[1:]) / 2})
    history["imbalance"] = sum(history.values())
    means = (history * xr.DataArray(dt, dims="t", coords={"t": history.t})).sum(
        "t"
    ) / dt.sum()
    for result in (history, means):
        for name in result:
            result[name].attrs = {"units": "W", "long_name": CHANNEL_LABELS[name]}
        result.attrs = {
            "start_time_s": float(times[0]),
            "end_time_s": float(times[-1]),
            "domain": "simulated",
        }
    history.t.attrs["units"] = "s"
    return history, means


def power_balance(ds):
    """Return (interval powers, weighted means, energy histories) in SI units.

    Supports the example's electrostatic, conservative FV, single-ion model
    with closed radial ExB/diamagnetic transport and common-core zero current.
    X guards must be retained and Y guards removed. Processes one output at
    a time; only ordinary energy/kinetic fields and scalar ledgers are loaded.
    Target-export discrepancies are returned in attrs and never patched into
    the balance. Unsupported nonzero boundary channels raise ValueError.
    """
    components = _validate_options(ds)
    m = ds.metadata
    if not m.get("keep_xboundaries", True) or m.get("keep_yboundaries", False):
        raise ValueError(
            "Load the full domain with X guards retained and Y guards removed"
        )
    for dim, key in (("x", "nx"), ("y", "ny"), ("z", "nz")):
        if key in m and ds.sizes[m["bout_" + dim + "dim"]] != m[key]:
            raise ValueError(f"Mesh/output layout mismatch in {dim}")
    times = np.asarray(ds.t)
    if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError(
            "Require at least two finite, strictly increasing output times"
        )
    ions = species_metadata(ds)["ion_species"]
    fields = ["Eion", "Pe", "phi", "Tion", "Ne"]
    fields += ["N" + s for s in ions]
    fields += ["NV" + s for s in ["e", *ions] if "NV" + s in ds]
    fields += ["V" + s for s in ["e", *ions] if "NV" + s not in ds and "V" + s in ds]
    if any("NV" + s not in ds and "V" + s not in ds for s in ["e", *ions]):
        raise ValueError("Power balance requires saved parallel momentum or velocity")
    fields += [
        n for n in ("J", "Bxy", "g11", "g33", "g13", "dx", "dy", "dz") if n in ds
    ]
    fields += [
        n
        for n, v in ds.items()
        if v.dims == ("t",)
        and (v.attrs.get("balance_quantity") or n.startswith("wall_power_core_"))
    ]
    energies, budgets = [], []
    mismatches = {
        "ion_target_export_W": 0.0,
        "electron_target_export_W": 0.0,
        "parallel_target_export_W": 0.0,
    }
    targets = None
    closed_terms = [(q, "out_exb") for q in ("ion_energy", "thermal_e")]
    for component, term, reservoirs in (
        ("diamagnetic_drift", "out_diamagnetic", ("ion_energy", "thermal_e")),
        ("classical_diffusion", "out_classical", ("ion_energy", "thermal_e")),
        ("braginskii_conduction", "out_conduction", ("thermal_e",)),
    ):
        if component in components:
            closed_terms.extend((q, term) for q in reservoirs)
    for i in range(len(times)):
        record = (
            ds[list(dict.fromkeys(fields))].isel(t=[i]).load(scheduler="synchronous")
        )
        energies.append(
            inventory(record, split_ions=True).compute(scheduler="synchronous")
        )
        terms = _terms(record)
        zero = xr.zeros_like(record.t)
        budget = _target_outputs(terms, ["ion_energy", "thermal_e"], zero, energy=True)
        budget.update(_polarisation_radial(record, terms, zero))
        try:
            budget["input"] = terms["ion_energy", "input"] + terms["thermal_e", "input"]
            budget["out_electric_perpendicular"] = terms["electrical", "perpendicular"]
        except KeyError as error:
            raise ValueError(f"Missing measured power ledger: {error}") from error
        names = [n for n in budget if n.startswith("target_")]
        if len(names) not in (2, 4) or (targets is not None and names != targets):
            raise ValueError("Require two or four consistently present mesh targets")
        targets = names
        required_targets = [
            (q, n)
            for n in names
            for q in ("ion_energy", "thermal_e", "kinetic_e", "electrical")
        ]
        required_targets += [
            ("thermal_" + s, "heat_" + n.removeprefix("target_"))
            for n in names
            for s in ["e", *ions]
        ]
        if any(key not in terms for key in required_targets):
            raise ValueError(
                "Missing target advection, heat or electrical power ledgers"
            )
        discrepancies = []
        for key, q in (
            ("ion_target_export_W", "ion_energy"),
            ("electron_target_export_W", "thermal_e"),
        ):
            exported = sum(terms[q, n] for n in names)
            discrepancies.append(terms[q, "out_parallel"] - exported)
            mismatches[key] = max(
                mismatches[key], float(abs(terms[q, "out_parallel"] - exported).max())
            )
        mismatches["parallel_target_export_W"] = max(
            mismatches["parallel_target_export_W"], float(abs(sum(discrepancies)).max())
        )
        scale = max(
            1.0, float(abs(budget.input).max()), float(abs(budget.sheath_output).max())
        )
        tolerance = 1e-6 + 1e-10 * scale
        if any(key not in terms for key in closed_terms):
            raise ValueError("Missing closed-boundary power ledgers")
        for (q, term), value in terms.items():
            if (
                q in ("ion_energy", "thermal_e")
                and term
                in (
                    "out_exb",
                    "out_diamagnetic",
                    "out_classical",
                    "out_conduction",
                    "out_other",
                )
                and float(abs(value).max()) > tolerance
            ):
                raise ValueError(f"Unaccounted nonzero boundary channel {q}:{term}")
        for weight in ("phi", "psi_dc", "psi_ac"):
            work = [
                f"wall_power_core_{c}_{weight}"
                for c in ("chi", "reynolds", "viscous", "other")
            ]
            if any(n not in record for n in work):
                raise ValueError("Missing common-core electrical work diagnostics")
            if float(abs(sum(record[n] for n in work)).max()) > tolerance:
                raise ValueError(f"Nonzero summed core {weight} work")
        required = (
            "input",
            "sheath_output",
            "radial_polarisation_core",
            "radial_polarisation_pf",
            "radial_polarisation_outer",
            "out_electric_perpendicular",
        )
        if any(n not in budget for n in required):
            raise ValueError("Missing regional power ledgers")
        budgets.append(
            xr.Dataset({
                "input": budget.input,
                "targets": budget.sheath_output,
                "core": budget.radial_polarisation_core,
                "outer": budget.radial_polarisation_pf
                + budget.radial_polarisation_outer
                + budget.out_electric_perpendicular,
            })
        )
    energy = xr.concat(energies, dim="t")
    native = xr.concat(budgets, dim="t")
    history, means = interval_balance(native, energy.energy)
    for result in (history, means, energy):
        result.attrs.update(mismatches, targets=targets)
    return history, means, energy
