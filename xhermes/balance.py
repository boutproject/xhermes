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
    mass = 1.67262192369e-27 * ds.options[species].evaluate_scalar("AA")
    if "V" + species in ds:
        return 0.5 * mass * n * ds["V" + species] ** 2
    if "NV" + species in ds:
        options = ds.options[species]
        floor = (
            options.evaluate_scalar("density_floor")
            if "density_floor" in options
            else 1e-7
        ) * ds.metadata["Nnorm"]
        positive = n.clip(min=0)
        limited = positive + floor * np.exp(-positive / floor)
        velocity = ds["NV" + species] / (mass * limited)
        return 0.5 * mass * n * velocity**2
    return xr.zeros_like(n)


def inventory(ds):
    """Energy [J] and ion particle content, excluding physical guard cells.

    Eion already includes all ion kinetic energy. No discrete operator is
    reconstructed. Load with SI conversion enabled and keep_yboundaries=False.
    The toroidal extent is that of the simulation, including when MZ=1.
    """
    ds = _domain(ds)
    if ds.Eion.attrs.get("units_type") != "SI":
        raise ValueError("Load with unnormalise=True to obtain SI balances")
    species = species_metadata(ds)
    values = {
        "ion_energy": _integral(ds, ds.Eion),
        "electron_thermal": _integral(ds, 1.5 * ds.Pe),
    }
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
    values["energy"] = (
        values["ion_energy"] + values["electron_thermal"] + values["electron_parallel"]
    )
    result = xr.Dataset(values)
    for name, field in result.items():
        field.attrs = {"units": "particles" if name.startswith("particles_") else "J"}
    result.attrs = {"domain": "simulated", "zperiod": ds.metadata.get("zperiod", 1)}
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


def balance(ds, quantity="energy", *, derivative="auto"):
    """Input, outward transport, bulk work and content rate as time series.

    ``residual = input - output + bulk - rate``. ``boundary_residual`` omits
    bulk terms, so internal work or numerical defects remain visible.
    ``derivative`` is 'auto', 'difference' or 'rhs'; auto uses saved RHS
    integrals only when all required reservoirs have them. Older dumps report
    missing coverage and NaN residuals rather than infer missing fluxes.
    """
    if derivative not in ("auto", "difference", "rhs"):
        raise ValueError("derivative must be auto, difference or rhs")
    content = inventory(ds)[quantity].compute()
    if content.sizes["t"] < 2 or bool((content.t.diff("t") <= 0).any()):
        raise ValueError(
            "Balances require at least two strictly increasing output times"
        )
    terms = _terms(ds)
    zero = xr.zeros_like(content)
    missing = []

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
        incoming = sum(get(q, "input") for q in quantities)
        outgoing = zero + sum(
            value
            for (q, term), value in terms.items()
            if q in quantities and term.startswith("out_")
        )
        bulk = get("ion_energy", "sources") + get("ion_energy", "electron_work")
        bulk += (
            get("thermal_e", "sources")
            + get("thermal_e", "pressure_work")
            + get("thermal_e", "numerical_heat")
        )
        # The electron kinetic reservoir receives momentum work and the
        # charge-weighted density-rate contribution from evolved densities.
        bulk += get("kinetic_e", "momentum_work") + get("kinetic_e", "density_work")
        bulk += get("thermal_e", "out_electric")
        bulk += sum(
            value
            for (q, term), value in terms.items()
            if q in quantities
            and term in ("out_diamagnetic", "out_classical", "out_conduction")
        )
        kinetic_out = sum(
            value
            for (q, term), value in terms.items()
            if q == "kinetic_e" and term.startswith("target_")
        )
        outgoing += kinetic_out
        bulk += kinetic_out
        heat = sum(
            value
            for (q, term), value in terms.items()
            if q.startswith("thermal_") and term.startswith("heat_")
        )
        outgoing += heat
        bulk += heat  # Remove sheath losses already included in species sources.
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
    rate = (
        rhs
        if use_rhs
        else content.differentiate("t", edge_order=2 if content.sizes["t"] > 2 else 1)
    )
    result = xr.Dataset({
        "content": content,
        "input": incoming,
        "output": outgoing,
        "bulk": bulk,
        "rate": rate,
    })
    result["boundary_residual"] = incoming - outgoing - rate
    result["residual"] = incoming - outgoing + bulk - rate
    if missing:
        result["residual"] = xr.full_like(content, np.nan)
        result["boundary_residual"] = xr.full_like(content, np.nan)
    for q, term in terms:
        if (
            q in quantities or quantity == "energy" and q == "kinetic_e"
        ) and term.startswith("target_"):
            result[term] = result.get(term, zero) + terms[q, term]
        elif (
            quantity == "energy"
            and q.startswith("thermal_")
            and term.startswith("heat_")
        ):
            name = "target_" + term.removeprefix("heat_")
            result[name] = result.get(name, zero) + terms[q, term]
    # Target presence comes from mesh iterators, independently of nonzero flow.
    for name in list(result):
        if name.startswith("target_"):
            side = name.removeprefix("target_")
            present = zero + sum(
                value
                for (q, term), value in terms.items()
                if (q in quantities or quantity == "energy" and q == "kinetic_e")
                and term == "present_" + side
            )
            if not bool((present > 0).any().compute()):
                result = result.drop_vars(name)
    for term in sorted({
        term for q, term in terms if q in quantities and term.startswith("out_")
    }):
        result[term] = sum(
            value
            for (q, name), value in terms.items()
            if q in quantities and name == term
        )
    targets = [name for name in result if name.startswith("target_")]
    if targets:
        result["sheath_output"] = sum(result[name] for name in targets)
        result["radial_output"] = outgoing - result.sheath_output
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
    """A pandas table of the selected record (default: last output)."""
    data = result.isel(t=time).drop_vars("t", errors="ignore")
    frame = data.to_array("term").to_series().to_frame("value")
    frame["units"] = [result[name].attrs["units"] for name in frame.index]
    return frame


def plot_balance(result):
    """Plot content, input/output/rate, and residual; return the matplotlib figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(7, 9), constrained_layout=True)
    result.content.plot(ax=axes[0])
    for name in ("input", "output", "rate", "bulk"):
        result[name].plot(ax=axes[1], label=name)
    axes[1].legend()
    axes[1].set_ylabel(f"Rate [{result.input.attrs['units']}]")
    for name in ("boundary_residual", "residual"):
        result[name].plot(ax=axes[3], label=name)
    for name in result:
        if name.startswith("target_"):
            result[name].plot(ax=axes[2], label=name.removeprefix("target_"))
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
