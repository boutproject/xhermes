"""Reference-field errors for uniform X-Z slabs and observed refinement orders."""

import numpy as np
import xarray as xr
from scipy.interpolate import CubicSpline

from .balance import _domain, _integral


def _slab_field(ds, name):
    ds = _domain(ds)
    x, y, z = (ds.metadata["bout_" + dim + "dim"] for dim in "xyz")
    field = ds[name].transpose(x, y, z)
    if ds.sizes[y] != 1 or field.attrs.get("units_type") != "SI":
        raise ValueError("Select one SI output on a Y-invariant X-Z slab")
    metrics = {}
    for key in ("dx", "dz", "g11", "g33", "g13"):
        values = np.asarray(ds[key])
        if not np.isfinite(values).all() or not np.allclose(
            values, values.flat[0], rtol=1e-12, atol=0
        ):
            raise ValueError("Reference interpolation requires uniform slab metrics")
        metrics[key] = float(values.flat[0])
    if metrics["g13"] != 0 or any(
        metrics[key] <= 0 for key in ("dx", "dz", "g11", "g33")
    ):
        raise ValueError(
            "Reference interpolation requires positive, orthogonal slab metrics"
        )
    sizes = field.sizes[x], field.sizes[z]
    lengths = (
        sizes[0] * metrics["dx"] / np.sqrt(metrics["g11"]),
        sizes[1] * metrics["dz"] / np.sqrt(metrics["g33"]),
    )
    return ds, field, sizes, lengths


def field_errors(ds, reference, field="phi"):
    """Return volume-weighted RMS and maximum errors in the field's SI units.

    Select the same output time from each dataset before calling. Interpolate
    the finest reference onto coarse cell centres using cubic X splines and
    periodic cubic Z splines. BOUT's symmetric X coordinate is cell-centred;
    Z starts at index zero. Require uniform, orthogonal, identity-transform
    slabs of the same size and gauge. Physical guards are excluded from norms.
    """
    ds, coarse, (nx, nz), lengths = _slab_field(ds, field)
    _, fine, (nxf, nzf), fine_lengths = _slab_field(reference, field)
    if not np.allclose(lengths, fine_lengths, rtol=1e-12, atol=0):
        raise ValueError("Reference and coarse physical domains differ")
    if nx > nxf or nz > nzf:
        raise ValueError("Reference must be at least as fine in X and Z")
    for data in (ds, reference):
        options = data.attrs.get("options")
        if options is not None and "mesh" in options:
            mesh = options["mesh"]
            if "symmetricGlobalX" in mesh and str(
                mesh["symmetricGlobalX"]
            ).lower() not in ("true", "1"):
                raise ValueError(
                    "Reference interpolation requires symmetricGlobalX=true"
                )
            if (
                "paralleltransform" in mesh
                and "type" in mesh["paralleltransform"]
                and mesh["paralleltransform"]["type"] != "identity"
            ):
                raise ValueError(
                    "Reference interpolation requires the identity transform"
                )
            if "symmetricGlobalZ" in mesh and str(
                mesh["symmetricGlobalZ"]
            ).lower() not in ("false", "0"):
                raise ValueError(
                    "Reference interpolation requires symmetricGlobalZ=false"
                )
    values = np.asarray(fine)[:, 0, :]
    if not np.isfinite(values).all() or not np.isfinite(coarse).all():
        raise ValueError("Nonfinite reference or coarse field")
    if (nx, nz) == (nxf, nzf):
        interpolated = values
    else:
        xfine = (np.arange(nxf) + 0.5) / nxf
        xcoarse = (np.arange(nx) + 0.5) / nx
        along_x = CubicSpline(xfine, values, axis=0, extrapolate=False)(xcoarse)
        periodic = np.concatenate([along_x, along_x[:, :1]], axis=1)
        interpolated = CubicSpline(
            np.arange(nzf + 1) / nzf, periodic, axis=1, bc_type="periodic"
        )(np.arange(nz) / nz)
    difference = coarse.copy(data=np.asarray(coarse) - interpolated[:, None, :])
    volume = _integral(ds, xr.ones_like(difference))
    rms = np.sqrt(_integral(ds, difference**2) / volume)
    return {"l2": float(rms.compute()), "linf": float(abs(difference).max().compute())}


def convergence_order(resolutions, errors):
    """Observed order from the two finest non-reference errors.

    Supply increasing physical resolutions including the finest reference;
    its last error must be zero and is excluded. Zero/nonfinite fitted errors
    cannot define an order and raise ValueError.
    """
    resolutions, errors = np.asarray(resolutions), np.asarray(errors)
    if resolutions.ndim != 1 or errors.shape != resolutions.shape or len(errors) < 3:
        raise ValueError("An order fit needs three resolutions including the reference")
    if (
        not np.isfinite(resolutions).all()
        or not (resolutions > 0).all()
        or not (np.diff(resolutions) > 0).all()
    ):
        raise ValueError("Resolutions must be finite, positive and increasing")
    if (
        errors[-1] != 0
        or not np.isfinite(errors[-3:-1]).all()
        or not (errors[-3:-1] > 0).all()
    ):
        raise ValueError(
            "Require two positive finite errors and a zero reference error"
        )
    return float(
        np.log(errors[-3] / errors[-2]) / np.log(resolutions[-2] / resolutions[-3])
    )
