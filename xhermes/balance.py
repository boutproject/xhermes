"""Domain particle and power balances from saved production terms, in SI units."""

import numpy as np
import xarray as xr

from .load import species_metadata


def _domain(ds):
    if ds.metadata.get("keep_yboundaries", False):
        raise ValueError("Load balances with keep_yboundaries=False")
    if ds.metadata.get("keep_xboundaries", True):
        mxg = ds.metadata["MXG"]
        if mxg:
            ds = ds.isel({ds.metadata["bout_xdim"]: slice(mxg, -mxg)})
    return ds


def _integral(ds, field):
    # Arithmetic expressions need the cell-location annotations used by xBOUT.
    field = field.assign_attrs(cell_location="CELL_CENTRE", direction_y="Standard")
    return ds.hermes.integrate_midpoints(field)


def _kinetic(ds, species):
    n = ds["N" + species]
    positive = n.clip(min=0)
    mass = 1.67262192369e-27 * ds.options[species].evaluate_scalar("AA")
    if "NV" + species in ds:
        options = ds.options[species]
        floor = (
            options.evaluate_scalar("density_floor")
            if "density_floor" in options
            else 1e-7
        ) * ds.metadata["Nnorm"]
        limited = positive + floor * np.exp(-positive / floor)
        velocity = ds["NV" + species] / (mass * limited)
        return 0.5 * mass * positive * velocity**2
    if "V" + species in ds:
        return 0.5 * mass * positive * ds["V" + species] ** 2
    return xr.zeros_like(n)


def inventory(ds, *, split_ions=None):
    """Energy [J] and ion particle content, excluding physical guard cells.

    Eion already includes all ion kinetic energy. With phi, Tion and X guards,
    also reconstruct ion kinetic energies and the unfloored thermal remainder.
    Set split_ions=True to require this decomposition, or False to skip it.
    Without Eion, require kinetic reconstruction and assemble ion energy from
    recovered pressure and kinetic energies. ion_pressure_thermal always uses
    recovered N*T, while ion_thermal retains the Eion remainder when available.
    Load with SI conversion enabled and keep_yboundaries=False.
    The toroidal extent is that of the simulation, including when MZ=1.
    """
    full = ds
    ds = _domain(ds)
    native = "Eion" in ds
    if ds["Eion" if native else "Pe"].attrs.get("units_type") != "SI":
        raise ValueError("Load with unnormalise=True to obtain SI balances")
    species = species_metadata(ds)
    values = {
        "electron_thermal": _integral(ds, 1.5 * ds.Pe),
    }
    if native:
        values["ion_energy"] = _integral(ds, ds.Eion)
    for ion in species["ion_species"]:
        values["particles_" + ion] = _integral(ds, ds["N" + ion])
    kinetic = [
        v
        for v in ds.values()
        if v.attrs.get("balance_quantity") == "kinetic_e"
        and v.attrs.get("balance_term") == "content"
    ]
    values["electron_parallel"] = (
        sum(kinetic) if kinetic else _integral(ds, _kinetic(ds, "e"))
    )
    if split_ions is None:
        split_ions = (
            "phi" in full
            and ("Tion" in full or not native)
            and full.metadata.get("keep_xboundaries", True)
            and full.metadata.get("MXG", 0) > 0
        )
    if not native and not split_ions:
        raise ValueError(
            "Pressure-form total energy requires kinetic reconstruction with X guards"
        )
    if split_ions:
        from .energy import _ion_pressure, perpendicular_energy

        values["ion_parallel"] = sum(
            _integral(ds, _kinetic(ds, ion)) for ion in species["ion_species"]
        )
        x = ds.metadata["bout_xdim"]
        mxg = full.metadata["MXG"]
        values["ion_perpendicular"] = _integral(
            ds, perpendicular_energy(full).isel({x: slice(mxg, -mxg)})
        )
        pnorm = full["Eion" if native else "Pe"].attrs["conversion"]
        pressure = pnorm * sum(_ion_pressure(ds, ion) for ion in species["ion_species"])
        values["ion_pressure_thermal"] = _integral(ds, 1.5 * pressure)
        if all("P" + ion in ds for ion in species["ion_species"]):
            raw = sum(ds["P" + ion] for ion in species["ion_species"])
            values["ion_pressure_recovery_error"] = _integral(
                ds, 1.5 * (pressure - raw)
            )
        values["ion_reassembled"] = (
            values["ion_pressure_thermal"]
            + values["ion_parallel"]
            + values["ion_perpendicular"]
        )
        if native:
            values["ion_reconstruction_error"] = (
                values["ion_reassembled"] - values["ion_energy"]
            )
            values["ion_thermal"] = (
                values["ion_energy"]
                - values["ion_parallel"]
                - values["ion_perpendicular"]
            )
        else:
            values["ion_energy"] = values["ion_reassembled"]
            values["ion_thermal"] = values["ion_pressure_thermal"]
    values["energy"] = (
        values["ion_energy"] + values["electron_thermal"] + values["electron_parallel"]
    )
    result = xr.Dataset(values)
    for name, field in result.items():
        field.attrs = {"units": "particles" if name.startswith("particles_") else "J"}
    result.attrs = {
        "domain": "simulated",
        "zperiod": ds.metadata.get("zperiod", 1),
        "formulation": "ion-energy" if native else "ion-pressure",
    }
    return result


def _terms(ds):
    terms = {}
    for field in ds.values():
        q, term = field.attrs.get("balance_quantity"), field.attrs.get("balance_term")
        if q and term:
            if field.attrs.get("units_type") != "SI":
                raise ValueError("Balance outputs must be converted to SI")
            terms[q, term] = terms.get((q, term), 0) + field
    return terms


def _polarisation_radial(ds, terms, zero):
    # Older diagnosed dumps contain the production current and energy weights.
    # Their inner face is in an X guard; no operator is reconstructed here.
    mxg = ds.metadata.get("MXG", 0)
    xdim = ds.metadata["bout_xdim"]
    options = ds.attrs.get("options")
    periodic = (
        options is not None
        and "mesh" in options
        and "periodicX" in options["mesh"]
        and options["mesh"].evaluate_scalar("periodicX")
    )
    have_faces = (
        ds.metadata.get("keep_xboundaries", True)
        and mxg > 0
        and "polarisation_flux_x" in ds
        and "polarisation_wall_energy_weight" in ds
    )
    values = {}
    for side in ("core", "pf"):
        term = "radial_polarisation_" + side
        if ("ion_energy", term) in terms:
            values[term] = terms["ion_energy", term] + zero
    # Prefer the regional ledgers; inner remains a compatibility total.
    if "radial_polarisation_core" in values and "radial_polarisation_pf" in values:
        values["radial_polarisation_inner"] = (
            values["radial_polarisation_core"] + values["radial_polarisation_pf"]
        )
    for side, sign, index in (("inner", -1, mxg - 1), ("outer", 1, -mxg - 1)):
        term = "radial_polarisation_" + side
        if term in values:
            continue
        if ("ion_energy", term) in terms:
            value = terms["ion_energy", term]
        elif periodic:
            value = zero
        elif have_faces:
            flow = (ds.polarisation_flux_x * ds.polarisation_wall_energy_weight).isel(
                {xdim: index}, drop=True
            )
            value = sign * flow.sum([dim for dim in flow.dims if dim != "t"])
        else:
            value = xr.full_like(zero, np.nan)
        values[term] = value + zero
    return values


def _target_outputs(terms, quantities, zero, *, energy):
    """Assemble each present target once, including heat and electrical work."""
    result = xr.Dataset()
    target_quantities = quantities + (["kinetic_e", "electrical"] if energy else [])
    for q, term in terms:
        if q in target_quantities and term.startswith("target_"):
            result[term] = result.get(term, zero) + terms[q, term]
            if q == "electrical":
                result["sheath_electric_" + term.removeprefix("target_")] = terms[
                    q, term
                ]
        elif energy and q.startswith("thermal_") and term.startswith("heat_"):
            name = "target_" + term.removeprefix("heat_")
            result[name] = result.get(name, zero) + terms[q, term]
    # Presence is set by mesh iterators independently of nonzero target flow.
    for name in list(result):
        if name.startswith("target_"):
            side = name.removeprefix("target_")
            present = zero + sum(
                value
                for (q, term), value in terms.items()
                if q in target_quantities and term == "present_" + side
            )
            if not bool((present > 0).any().compute()):
                result = result.drop_vars(
                    [name, "sheath_electric_" + side], errors="ignore"
                )
    targets = [name for name in result if name.startswith("target_")]
    if targets:
        result["sheath_output"] = sum(result[name] for name in targets)
    return result


def balance(ds, quantity="energy", *, derivative="auto"):
    """Input, outward transport, bulk work and content rate as time series.

    ``residual = input - output + bulk - rate``. ``boundary_residual`` omits
    bulk terms, so internal work or numerical defects remain visible.
    ``derivative`` is 'auto', 'difference' or 'rhs'; auto uses saved RHS
    integrals only when all required reservoirs have them. Older dumps report
    missing coverage and NaN residuals rather than infer missing fluxes.

    When core and private-flux radial powers are supplied, inner is their sum.
    These regional diagnostics do not add to total output power.
    """
    if derivative not in ("auto", "difference", "rhs"):
        raise ValueError("derivative must be auto, difference or rhs")
    content = inventory(ds, split_ions=False)[quantity].compute()
    if bool((content.t.diff("t") <= 0).any()):
        raise ValueError("Balances require strictly increasing output times")
    terms = _terms(ds)
    zero = xr.zeros_like(content)
    missing = []
    inputs = {}
    bulk_parts = {}

    def get(q, term):
        if (q, term) not in terms:
            sources = {
                "ion_energy": ("ion_external_heating", 1),
                "thermal_e": ("Pe_src", 1.5),
                quantity: ("S" + quantity.removeprefix("particles_") + "_src", 1),
            }
            if term == "input" and q in sources:
                field, factor = sources[q]
                if field in ds:
                    return _integral(_domain(ds), factor * ds[field]) + zero
            missing.append(q + ":" + term)
            return xr.full_like(content, np.nan)
        return terms[q, term]

    if quantity.startswith("particles_"):
        incoming = get(quantity, "input")
        outgoing = sum(
            get(quantity, term) for term in ("out_exb", "out_parallel", "out_other")
        )
        bulk = get(quantity, "sources")
        transports = sum(
            value
            for (q, term), value in terms.items()
            if q == quantity
            and term in ("out_polarisation", "out_diamagnetic", "out_classical")
        )
        outgoing += transports
        bulk += transports
        rhs = terms.get((quantity, "rhs"))
        quantities = [quantity]
    elif quantity == "energy":
        quantities = ["ion_energy", "thermal_e"]
        inputs = {
            "input_ion": get("ion_energy", "input"),
            "input_electron": get("thermal_e", "input"),
        }
        incoming = sum(inputs.values())
        outgoing = zero + sum(
            value
            for (q, term), value in terms.items()
            if q in quantities and term.startswith("out_")
        )
        # The electron kinetic reservoir receives momentum work and the
        # charge-weighted density-rate contribution from evolved densities.
        bulk_parts = {
            "bulk_sources": get("ion_energy", "sources") + get("thermal_e", "sources"),
            "bulk_electron_exchange": get("ion_energy", "electron_work"),
            "bulk_pressure_work": get("thermal_e", "pressure_work"),
            "bulk_electron_kinetic": get("kinetic_e", "momentum_work")
            + get("kinetic_e", "density_work"),
            "bulk_numerical_heat": get("thermal_e", "numerical_heat"),
            "bulk_transport_reclassification": get("thermal_e", "out_electric")
            + sum(
                value
                for (q, term), value in terms.items()
                if q in quantities
                and term in ("out_diamagnetic", "out_classical", "out_conduction")
            ),
        }
        kinetic_out = sum(
            value
            for (q, term), value in terms.items()
            if q == "kinetic_e" and term.startswith("target_")
        )
        outgoing += kinetic_out
        heat = sum(
            value
            for (q, term), value in terms.items()
            if q.startswith("thermal_") and term.startswith("heat_")
        )
        outgoing += heat
        # These losses already occur in species sources or kinetic work.
        bulk_parts["bulk_transport_reclassification"] += kinetic_out + heat
        bulk = sum(bulk_parts.values())
        rhs = None
        rhs_terms = [(q, "rhs") for q in quantities] + [
            ("kinetic_e", "momentum_work"),
            ("kinetic_e", "density_work"),
        ]
        if all(key in terms for key in rhs_terms):
            rhs = sum(terms[key] for key in rhs_terms)
        for q, required in {
            "ion_energy": (
                "out_exb",
                "out_electric",
                "out_parallel",
                "out_polarisation",
            ),
            "thermal_e": ("out_exb", "out_electric", "out_parallel", "out_other"),
        }.items():
            for term in required:
                get(q, term)
        components = ds.attrs.get("components", {})
        if not components and ds.attrs.get("options") is not None:
            components = ds.options["hermes"]["components"].strip(" ()\t").split(",")
        if any("sheath" in name for name in components) and not any(
            term.startswith("heat_") for q, term in terms
        ):
            missing.append("sheath heat outputs")
    else:
        raise ValueError("Select energy or particles_<species>")

    if any(":out_" in name for name in missing):
        outgoing = xr.full_like(content, np.nan)

    if derivative == "rhs" and rhs is None:
        raise ValueError(
            "Saved RHS coverage is incomplete; use derivative='difference'"
        )
    use_rhs = rhs is not None and derivative != "difference"
    if not use_rhs and content.sizes["t"] < 2:
        raise ValueError("Differencing requires at least two output times")
    rate = (
        rhs
        if use_rhs
        else content.differentiate("t", edge_order=2 if content.sizes["t"] > 2 else 1)
    )
    result = xr.Dataset({
        "content": content,
        "input": incoming,
        **inputs,
        "output": outgoing,
        "bulk": bulk,
        **bulk_parts,
        "rate": rate,
    })
    result["boundary_residual"] = incoming - outgoing - rate
    result["residual"] = incoming - outgoing + bulk - rate
    if missing:
        result["residual"] = xr.full_like(content, np.nan)
        result["boundary_residual"] = xr.full_like(content, np.nan)
    result.update(_target_outputs(terms, quantities, zero, energy=quantity == "energy"))
    for term in sorted({
        term for q, term in terms if q in quantities and term.startswith("out_")
    }):
        result[term] = sum(
            value
            for (q, name), value in terms.items()
            if q in quantities and name == term
        )
    if "sheath_output" in result:
        result["remaining_output"] = outgoing - result.sheath_output
    if quantity == "energy":
        result.update(_polarisation_radial(ds, terms, zero))
        if ("electrical", "perpendicular") in terms:
            result["out_electric_perpendicular"] = terms["electrical", "perpendicular"]
        for name, keys in {
            "parallel_electric_mismatch": (
                ("ion_energy", "electron_parallel_work"),
                ("kinetic_e", "electric_work"),
                ("thermal_e", "parallel_electric_transport"),
            ),
            "diamagnetic_electric_mismatch": (
                ("ion_energy", "electron_diamagnetic_work"),
                ("thermal_e", "diamagnetic_electric_work"),
                ("thermal_e", "diamagnetic_electric_transport"),
            ),
        }.items():
            if all(key in terms for key in keys):
                result[name] = sum(terms[key] for key in keys)
        if ("kinetic_e", "polarisation_density_work") in terms:
            result["polarisation_electron_density_work"] = terms[
                "kinetic_e", "polarisation_density_work"
            ]
        if ("thermal_e", "numerical_heat_available") in terms:
            result["electron_numerical_heat_available"] = terms[
                "thermal_e", "numerical_heat_available"
            ]
    if rhs is not None:
        result["rhs"] = rhs
        result["rhs_residual"] = incoming - outgoing + bulk - rhs
    for name in result:
        result[name].attrs = {
            "units": ("particles" if quantity.startswith("particles_") else "J")
            if name == "content"
            else ("s^-1" if quantity.startswith("particles_") else "W")
        }
    result.attrs = {
        "quantity": quantity,
        "coverage": "incomplete" if missing else "complete",
        "missing_terms": sorted(set(missing)),
        "derivative": "rhs" if use_rhs else "difference",
        "domain": "simulated",
        "zperiod": ds.metadata.get("zperiod", 1),
    }
    return result


def table(result, *, time=-1):
    """A selected-record table; energy lists the power balance before diagnostics.

    ``power_imbalance = input_power - output_power - content_rate`` excludes
    bulk work, so conservation defects remain visible rather than cancelling.
    """
    data = result.isel(t=time).drop_vars("t", errors="ignore")
    if result.attrs["quantity"] == "energy":
        if result.attrs["derivative"] == "rhs":
            data = data.drop_vars(["rhs", "rhs_residual"], errors="ignore")
        first = ["input", "output", "rate", "boundary_residual"]
        first += [name for name in data if name.startswith("input_")]
        first += [name for name in data if name.startswith("radial_")]
        first += ["sheath_output"] if "sheath_output" in data else []
        first += [
            name for name in data if name.startswith(("target_", "sheath_electric_"))
        ]
        first += ["remaining_output"] if "remaining_output" in data else []
        first += sorted(name for name in data if name.startswith("out_"))
        bulk = [name for name in data if name.startswith("bulk")]
        bulk += [
            name for name in data if name.endswith(("_work", "_mismatch", "_available"))
        ]
        other = [name for name in data if name not in first + bulk]
        data = data[first + other + bulk]
    frame = data.to_array("term").to_series().to_frame("value")
    frame["units"] = [result[name].attrs["units"] for name in frame.index]
    if result.attrs["quantity"] == "energy":
        frame = frame.rename(
            index={
                "input": "input_power",
                "output": "output_power",
                "rate": "content_rate",
                "boundary_residual": "power_imbalance",
            }
        )
    return frame


def plot_balance(result):
    """Plot content, input/output/rate, and residual; return the matplotlib figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(7, 9), constrained_layout=True)
    marker = "o" if result.sizes["t"] == 1 else None
    result.content.plot.line(ax=axes[0], marker=marker)
    for name in ("input", "output", "rate", "bulk"):
        result[name].plot.line(ax=axes[1], label=name, marker=marker)
    axes[1].legend()
    axes[1].set_ylabel(f"Rate [{result.input.attrs['units']}]")
    for name in ("boundary_residual", "residual"):
        result[name].plot.line(ax=axes[3], label=name, marker=marker)
    for name in result:
        if name.startswith("target_"):
            result[name].plot.line(
                ax=axes[2], label=name.removeprefix("target_"), marker=marker
            )
    if axes[2].lines:
        axes[2].legend()
    axes[2].set_ylabel(result.input.attrs["units"])
    axes[2].set_title("Sheath boundaries")
    axes[3].legend()
    for ax in axes[:-1]:
        ax.set_xlabel("")
    axes[3].set_xlabel("Time [s]")
    fig.suptitle(
        f"{result.attrs['quantity']}: {result.attrs['coverage']} ({result.attrs['derivative']})"
    )
    return fig
