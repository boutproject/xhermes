"""Six-channel power balance for the closed-core ion-energy turbulence example."""

import warnings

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


def _target_labels(ds, targets):
    """Physical target labels using xhermes's guard-free poloidal indices."""
    m = ds.metadata
    ny = ds.sizes[m["bout_ydim"]]
    topology = m.get("topology", "")
    native = {"target_lower_y": 0, "target_upper_y": ny - 1}
    if "single-null" in topology and len(targets) == 2:
        if "lower" in topology:
            inner, outer = 0, ny - 1
        elif "upper" in topology:
            inner, outer = ny - 1, 0
        else:
            raise ValueError(
                "Target locations require lower/upper single-null topology"
            )
        physical = {"Inner divertor target": inner, "Outer divertor target": outer}
    elif "double-null" in topology and len(targets) == 4:
        cut = m["ny_inner"]
        native.update(target_upper_y_inner=cut - 1, target_lower_y_inner=cut)
        physical = {
            "Inner lower target": 0,
            "Outer lower target": ny - 1,
            "Inner upper target": cut - 1,
            "Outer upper target": cut,
        }
    else:
        raise ValueError("Target locations require a matching single/double-null mesh")
    if len(set(physical.values())) != len(targets):
        raise ValueError("Physical target indices are not distinct")
    if set(native) != set(targets) or any(i < 0 or i >= ny for i in physical.values()):
        raise ValueError("Target ledgers do not match physical Y boundaries")
    return {
        name: next(t for t in targets if native[t] == index)
        for name, index in physical.items()
    }


def power_balance_parts(ds, energy, *, target_breakdown="species"):
    """Signed mean-power segments [W] for the six power_balance channels.

    Pass the energy inventory returned by power_balance. Only scalar ledgers
    are read again; no 3D fields are reloaded. Targets can be grouped by species
    (ion/electron energy and electrical work), physical location, or process
    (advection, additional sheath heat, and electrical work). Electron kinetic
    export is included in electron energy/advection. Storage uses stored Eion
    and electron thermal plus parallel kinetic energy, without pressure floors.
    Return a channel-by-component DataArray; unused row components are zero.
    """
    if target_breakdown not in ("species", "location", "process"):
        raise ValueError("Select target_breakdown=species, location, or process")
    if ds.metadata.get("keep_yboundaries", False):
        raise ValueError("Power segments require keep_yboundaries=False")
    times = np.asarray(energy.t)
    if len(times) < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Require finite, strictly increasing output times")
    if not np.array_equal(ds.t, times):
        raise ValueError("Power and energy output times differ")
    dt = np.diff(times)
    duration = times[-1] - times[0]
    ions = species_metadata(ds)["ion_species"]
    if len(ions) != 1:
        raise ValueError("Power segments require exactly one ion species")
    scalar = ds[
        [
            n
            for n, v in ds.items()
            if v.dims == ("t",) and v.attrs.get("balance_quantity")
        ]
    ].load(scheduler="synchronous")
    terms = _terms(scalar)

    def measured(quantity, term):
        if (quantity, term) not in terms:
            raise ValueError(f"Missing measured power ledger: {quantity}:{term}")
        values = np.asarray(terms[quantity, term])
        if values.shape != times.shape or not np.isfinite(values).all():
            raise ValueError(f"Nonfinite or invalid power ledger: {quantity}:{term}")
        return values

    def mean(power):
        return float(np.sum((power[:-1] + power[1:]) / 2 * dt) / duration)

    budget = _target_outputs(
        terms, ["ion_energy", "thermal_e"], xr.zeros_like(scalar.t), energy=True
    )
    targets = [n for n in budget if n.startswith("target_")]
    if len(targets) not in (2, 4):
        raise ValueError("Require two or four present mesh targets")
    target_parts = {}
    for target in targets:
        heat = "heat_" + target.removeprefix("target_")
        target_parts[target] = {
            "Ion enthalpy + parallel kinetic": measured("ion_energy", target),
            "Electron advected energy": measured("thermal_e", target)
            + measured("kinetic_e", target),
            "Additional ion sheath heat": measured("thermal_" + ions[0], heat),
            "Additional electron sheath heat": measured("thermal_e", heat),
            "Electrical work": measured("electrical", target),
        }
    processes = {
        name: sum(p[name] for p in target_parts.values())
        for name in next(iter(target_parts.values()))
    }
    if target_breakdown == "species":
        target_values = {
            "Ion energy": processes["Ion enthalpy + parallel kinetic"]
            + processes["Additional ion sheath heat"],
            "Electron energy": processes["Electron advected energy"]
            + processes["Additional electron sheath heat"],
            "Electrical work": processes["Electrical work"],
        }
    elif target_breakdown == "location":
        target_values = {
            label: sum(target_parts[t].values())
            for label, t in _target_labels(ds, targets).items()
        }
    else:
        target_values = processes
    parts = {
        "input": {
            "Ion energy": mean(measured("ion_energy", "input")),
            "Electron energy": mean(measured("thermal_e", "input")),
        },
        "targets": {name: -mean(value) for name, value in target_values.items()},
        "core": {
            "Core polarisation": -mean(
                measured("ion_energy", "radial_polarisation_core")
            )
        },
        "outer": {
            "PF polarisation": -mean(measured("ion_energy", "radial_polarisation_pf")),
            "SOL polarisation": -mean(
                measured("ion_energy", "radial_polarisation_outer")
            ),
            "Electrical work": -mean(measured("electrical", "perpendicular")),
        },
    }
    stored = energy[["ion_energy", "electron_thermal", "electron_parallel"]].compute()
    if not np.isfinite(stored.to_array()).all():
        raise ValueError("Nonfinite energy inventory")
    parts["storage"] = {}
    for label, value in (
        ("Ion energy", stored.ion_energy),
        ("Electron energy", stored.electron_thermal + stored.electron_parallel),
    ):
        parts["storage"][label] = -float(value[-1] - value[0]) / duration
    parts["imbalance"] = {"Residual": sum(sum(p.values()) for p in parts.values())}
    components = list(dict.fromkeys(name for p in parts.values() for name in p))
    return xr.DataArray(
        [
            [parts[channel].get(name, 0.0) for name in components]
            for channel in CHANNEL_LABELS
        ],
        dims=("channel", "component"),
        coords={"channel": list(CHANNEL_LABELS), "component": components},
        attrs={
            "units": "W",
            "long_name": "Signed mean power components",
            "domain": "simulated",
            "target_breakdown": target_breakdown,
            "start_time_s": float(times[0]),
            "end_time_s": float(times[-1]),
        },
    )


def power_balance(ds):
    """Return (interval powers, weighted means, energy histories) in SI units.

    Supports the example's electrostatic, conservative FV, single-ion model
    with closed radial ExB/diamagnetic transport and common-core zero current.
    X guards must be retained and Y guards removed. Processes one output at
    a time; only ordinary energy/kinetic fields and scalar ledgers are loaded.
    Target-export discrepancies are returned in attrs and never patched into
    the balance. Nonzero closed-domain ExB power warns above the numerical
    tolerance and aborts above 1000 W for either species or their sum. It stays
    in the measured energy imbalance, rather than becoming an extra boundary
    loss. ExB peak magnitudes and signed mean power are returned in attrs.
    Other unsupported nonzero boundary channels raise ValueError.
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
        "exb_ion_max_W": 0.0,
        "exb_electron_max_W": 0.0,
        "exb_total_max_W": 0.0,
    }
    exb_warning = False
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
        exb_values = [terms[q, "out_exb"] for q in ("ion_energy", "thermal_e")]
        if not all(bool(np.isfinite(v).all()) for v in exb_values):
            raise ValueError("Nonfinite ExB power ledger")
        exb_power = sum(exb_values)
        exb_peaks = [float(abs(v).max()) for v in [*exb_values, exb_power]]
        peak = max(exb_peaks)
        if peak > 1000:
            raise ValueError(
                f"ExB conservation residual reaches {peak:.6g} W at "
                f"t={times[i] * 1e3:.6g} ms, exceeding the 1000 W abort threshold"
            )
        exb_warning |= peak > tolerance
        for key, value in zip(
            ("exb_ion_max_W", "exb_electron_max_W", "exb_total_max_W"), exb_peaks
        ):
            mismatches[key] = max(mismatches[key], value)
        for (q, term), value in terms.items():
            if (
                q in ("ion_energy", "thermal_e")
                and term
                in (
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
                "out_exb": exb_power,
            })
        )
    energy = xr.concat(energies, dim="t")
    native = xr.concat(budgets, dim="t")
    history, means = interval_balance(native, energy.energy)
    dt = np.diff(times)
    exb = np.asarray(native.out_exb)
    mismatches["exb_mean_W"] = float(np.sum((exb[:-1] + exb[1:]) / 2 * dt) / dt.sum())
    if exb_warning:
        warnings.warn(
            "Nonzero ExB conservation residual in a nominally closed domain: "
            f"peak |ion|={mismatches['exb_ion_max_W']:.6g} W, "
            f"|electron|={mismatches['exb_electron_max_W']:.6g} W, "
            f"|sum|={mismatches['exb_total_max_W']:.6g} W. "
            "This exceeds the numerical tolerance and remains in the energy "
            "imbalance. Analysis is allowed up to 1000 W.",
            RuntimeWarning,
            stacklevel=2,
        )
    for result in (history, means, energy):
        result.attrs.update(mismatches, targets=targets)
    return history, means, energy
