"""
Interpolate a Hermes-3 solution in a set of BOUT++ restart files from one tokamak grid
onto another, for example to restart a simulation at a different resolution.
"""

import warnings
from pathlib import Path

import numpy as np
from boutdata import collect
from netCDF4 import Dataset as ncDataset
from xbout import open_boutdataset

from .interpolation import (
    METHODS,
    _interpolate_geometry,
    _make_interpolator,
    _ParallelInterpolation,
)
from .load import HypnotoadGrid

# Sources of Field2D variables in restart files which are geometry rather than part of
# the solution. These are not written to the new restart files: BOUT++ reads the
# geometry from the grid file.
_GEOMETRY_SOURCES = ("Coordinates", "ShiftedMetric")

# Scalars in restart files which describe the grid or the processor decomposition
_GRID_SCALARS = (
    "nx",
    "ny",
    "ny_inner",
    "ixseps1",
    "ixseps2",
    "jyseps1_1",
    "jyseps2_1",
    "jyseps1_2",
    "jyseps2_2",
)


def interpolate_restart(
    old_restart_dir,
    old_gridfile,
    new_restart_dir,
    new_gridfile,
    *,
    nxpe=None,
    nype=None,
    nz=None,
    method="pchip",
    overwrite=False,
):
    """
    Interpolate the solution in a set of restart files onto a different grid, and write
    restart files for the new grid.

    The grids must have the same magnetic topology (e.g. both connected double null),
    and are expected to be for the same equilibrium, but can have any resolution and any
    distribution of cells between the regions. Works for 2D (axisymmetric) and 3D
    simulations.

    Positions on the two grids are matched using the normalised poloidal flux and the
    normalised poloidal distance along the flux surface within each region, so the
    X-points and targets of the two grids line up. Each flux surface of the old grid is
    interpolated along its whole flux tube (from target to target, or around the core),
    in field-aligned coordinates for 3D simulations, and the result is interpolated
    linearly in poloidal flux between the two nearest flux surfaces of the old grid.
    The x-boundary cells of the old grid are used, so any part of the new grid outside
    the radial domain of the old grid takes the values set by the old radial boundary
    conditions, and values beyond those are held constant. Values between the final cell
    and a target are also held constant (along the magnetic field in 3D).

    Parameters
    ----------
    old_restart_dir : str or pathlib.Path
        Directory containing the BOUT.restart.*.nc files to interpolate. These can be
        for any processor decomposition, including a single squashed file.
    old_gridfile : str or pathlib.Path
        Grid file used by the simulation that wrote the restart files
    new_restart_dir : str or pathlib.Path
        Directory to write the new restart files to. It is created if it does not exist.
    new_gridfile : str or pathlib.Path
        Grid file for the new simulation
    nxpe, nype : int, optional
        Number of processors in x and y for the new restart files. Defaults to the
        decomposition of the old restart files. If both are 1, a single restart file is
        written, which can be split up with ``boutdata.restart.redistribute``.
    nz : int, optional
        Number of points in z for the new restart files. Defaults to the number in the
        old restart files. The toroidal domain size (zperiod) must be the same.
    method : str, optional
        Interpolation method along the magnetic field, one of "pchip" (default),
        "makima", "akima", "linear", "cubic", "quadratic" or "nearest". "pchip",
        "makima", "akima" and "linear" do not overshoot, so they keep densities and
        pressures positive.
    overwrite : bool, optional
        Overwrite existing restart files in new_restart_dir. Default is False.

    Returns
    -------
    list of pathlib.Path
        The restart files that were written
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got '{method}'")

    old_restart_dir = Path(old_restart_dir)
    new_restart_dir = Path(new_restart_dir)
    if new_restart_dir.resolve() == old_restart_dir.resolve():
        raise ValueError("new_restart_dir must be different from old_restart_dir")

    old = _read_restart(old_restart_dir)

    nxpe = old["scalars"].get("NXPE", 1) if nxpe is None else nxpe
    nype = old["scalars"].get("NYPE", 1) if nype is None else nype

    old_grid = _open_grid(old_gridfile)
    if Path(new_gridfile).resolve() == Path(old_gridfile).resolve():
        new_grid = old_grid
    else:
        new_grid = _open_grid(new_gridfile)

    mxg = int(old["scalars"].get("MXG", 2))
    myg = int(old["scalars"].get("MYG", 2))
    _check_decomposition(new_gridfile, new_grid, nxpe, nype, mxg)

    # Check for existing files before doing any work
    new_restart_dir.mkdir(parents=True, exist_ok=True)
    paths = [new_restart_dir / f"BOUT.restart.{i}.nc" for i in range(nxpe * nype)]
    existing = [str(p) for p in new_restart_dir.glob("BOUT.restart.*.nc")]
    if existing and not overwrite:
        raise FileExistsError(
            f"Restart files already exist in {new_restart_dir}. Pass overwrite=True "
            "to overwrite them."
        )

    fields = _interpolate_fields(
        old["fields"],
        old_grid,
        new_grid,
        zlength=_toroidal_length(old["scalars"]),
        nz=nz,
        method=method,
    )

    for path in existing:
        Path(path).unlink()

    scalars = dict(old["scalars"])
    for name in _GRID_SCALARS:
        if name in new_grid.metadata:
            scalars[name] = int(new_grid.metadata[name])
    if nz is not None:
        for name in ("nz", "MZ", "MZSUB"):
            if name in scalars:
                scalars[name] = int(nz)

    _write_restart(
        paths,
        fields,
        old["attrs"],
        scalars,
        _y_blocks(new_grid)[1],
        nxpe=nxpe,
        nype=nype,
        mxg=mxg,
        myg=myg,
        file_format=old["format"],
    )
    return paths


def _read_restart(path):
    """
    Read the scalars and the fields to interpolate from a set of restart files. The
    fields are collected into global arrays including the x-boundary cells but not the
    y-boundary cells.
    """
    files = sorted(path.glob("BOUT.restart.*.nc"))
    if not files:
        raise FileNotFoundError(f"No BOUT.restart.*.nc files found in {path}")

    scalars, attrs, skipped = {}, {}, []
    with ncDataset(files[0], "r") as f:
        file_format = f.data_model
        for name, var in f.variables.items():
            var_attrs = {a: var.getncattr(a) for a in var.ncattrs()}
            if var.ndim == 0:
                value = var[...]
                if isinstance(value, np.ma.MaskedArray):
                    value = value.data
                scalars[name] = value.item() if hasattr(value, "item") else value
            elif var.dimensions in (("x", "y", "z"), ("x", "y")):
                if var_attrs.get("source") in _GEOMETRY_SOURCES:
                    continue
                attrs[name] = var_attrs
            elif var_attrs.get("source") not in _GEOMETRY_SOURCES:
                skipped.append(name)

    if skipped:
        warnings.warn(
            f"Variables {skipped} in the restart files are not 2D or 3D fields, so they "
            "are not interpolated and are not in the new restart files"
        )

    fields = {}
    for name in attrs:
        data = collect(
            name,
            path=str(path),
            prefix="BOUT.restart",
            xguards=True,
            yguards=False,
            info=False,
        )
        fields[name] = np.asarray(data, dtype=float)

    return {"scalars": scalars, "fields": fields, "attrs": attrs, "format": file_format}


def _open_grid(gridfile):
    """Open a grid file with xBOUT, without any y-boundary cells"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = open_boutdataset(
            gridfile,
            geometry="toroidal",
            keep_xboundaries=True,
            keep_yboundaries=False,
            info=False,
        )
    if "ShiftAngle" in grid.data_vars:
        grid = grid.set_coords("ShiftAngle")
    return grid


def _toroidal_length(scalars):
    """Length of the z domain from the restart file scalars"""
    if "ZMAX" in scalars and "ZMIN" in scalars:
        return 2.0 * np.pi * (scalars["ZMAX"] - scalars["ZMIN"])
    if "zperiod" in scalars:
        return 2.0 * np.pi / scalars["zperiod"]
    return 2.0 * np.pi


def _y_blocks(grid):
    """
    Ranges of y-indices of the regions, which all cover the whole radial domain. Returns
    a dict mapping region name to the index of its block, and a list of (start, stop)
    for each block.
    """
    ranges = sorted({(r.ylower_ind, r.yupper_ind) for r in grid.regions.values()})
    block_of = {
        name: ranges.index((r.ylower_ind, r.yupper_ind))
        for name, r in grid.regions.items()
    }
    return block_of, ranges


class _GridGeometry:
    """
    Flux tubes of a grid, with the poloidal distance along them on each flux surface.
    """

    def __init__(self, grid):
        self.grid = grid
        self.interpolation = _ParallelInterpolation(grid, 1)
        self.tubes = self.interpolation.tubes
        self.nx = grid.sizes["x"]
        self.ny = grid.sizes[grid.metadata["bout_ydim"]]
        xdim, ydim = grid.metadata["bout_xdim"], grid.metadata["bout_ydim"]

        def values(name):
            return np.asarray(grid[name].transpose(xdim, ydim).values, dtype=float)

        # Poloidal length of each cell
        if "hthe" in grid:
            hthe = values("hthe")
        elif "J" in grid and "Bpxy" in grid:
            hthe = values("J") * values("Bpxy")
        else:
            warnings.warn(
                "The grid has no hthe, so poloidal distances are taken to be "
                "proportional to dy"
            )
            hthe = np.ones((self.nx, self.ny))
        self.length = np.abs(hthe * values("dy"))

        # Distance of the cell centres from the lower faces of the cells along the flux
        # surface. Cell centres are generally not half way between the cell faces.
        if "poloidal_distance" in grid and "poloidal_distance_ylow" in grid:
            offset = np.abs(
                values("poloidal_distance") - values("poloidal_distance_ylow")
            )
            self.centre_offset = np.clip(offset, 0.0, self.length)
        else:
            self.centre_offset = 0.5 * self.length

        # Normalised poloidal flux
        psi = values("psi_poloidal")
        m = grid.metadata
        if "psi_axis" in m and "psi_bdry" in m and m["psi_bdry"] != m["psi_axis"]:
            psi = (psi - m["psi_axis"]) / (m["psi_bdry"] - m["psi_axis"])
        self.psi = psi

        self.block_of, self.blocks = _y_blocks(grid)
        self.topology = m.get("topology")

        # For each flux tube, the positions of the cell centres and lower cell faces along
        # the tube on each of its flux surfaces, and the start and length of each of its
        # regions
        self.position = []
        self.faces = []
        self.region_start = {}
        self.region_length = {}
        for tube in self.tubes:
            lengths = self.length[tube.xslice][:, tube.cells]
            faces = np.cumsum(lengths, axis=1) - lengths
            self.faces.append(faces)
            self.position.append(faces + self.centre_offset[tube.xslice][:, tube.cells])
            if len(tube.segments) != len(tube.regions):
                raise ValueError("Inconsistent regions in flux tube")
            for region, segment in zip(tube.regions, tube.segments):
                self.region_start[region.name] = faces[:, segment[0]]
                self.region_length[region.name] = lengths[:, segment].sum(axis=1)

    def tube_of_row(self, x):
        """Index of the flux tube containing the radial index x in each region"""
        return {
            region.name: i
            for i, tube in enumerate(self.tubes)
            for region in tube.regions
            if tube.xslice.start <= x < tube.xslice.stop
        }

    def normalised_position(self):
        """
        Position of each cell centre along the flux surface within its region,
        normalised to the poloidal length of the region on that flux surface.
        """
        result = np.full((self.nx, self.ny), np.nan)
        for tube, position in zip(self.tubes, self.position):
            for region, segment in zip(tube.regions, tube.segments):
                start = self.region_start[region.name][:, None]
                length = self.region_length[region.name][:, None]
                result[tube.xslice, tube.cells[segment]] = (
                    position[:, segment] - start
                ) / length
        return result

    def region_index(self):
        """Name of the region containing each cell, as an (x, y) array of indices"""
        names = list(self.grid.regions)
        result = np.full((self.nx, self.ny), -1)
        for i, region in enumerate(self.grid.regions.values()):
            result[
                region.xinner_ind : region.xouter_ind,
                region.ylower_ind : region.yupper_ind,
            ] = i
        return names, result


def _interpolate_fields(
    fields, old_grid, new_grid, *, zlength, nz=None, method="pchip"
):
    """
    Interpolate fields from one grid to another.

    Parameters
    ----------
    fields : dict of ndarray
        Global (x, y, z) or (x, y) arrays on the old grid, including x-boundary cells but
        not y-boundary cells
    old_grid, new_grid : xarray.Dataset
        Grids opened with _open_grid
    zlength : float
        Length of the z domain
    nz : int, optional
        Number of z points in the result
    method : str
        Interpolation method along the magnetic field

    Returns
    -------
    dict of ndarray
        Fields on the new grid
    """
    old = _GridGeometry(old_grid)
    new = _GridGeometry(new_grid)

    for name, data in fields.items():
        if data.shape[:2] != (old.nx, old.ny):
            raise ValueError(
                f"{name} has shape {data.shape[:2]} in (x, y), which does not match "
                f"the old grid ({old.nx}, {old.ny})"
            )

    if old.topology != new.topology:
        raise ValueError(
            f"The grids have different topologies: {old.topology} and {new.topology}"
        )
    if old.block_of != new.block_of:
        raise ValueError("The regions of the two grids do not match")

    # Position of each new cell: block, normalised flux and normalised position along
    # the flux surface within the region
    region_names, new_region = new.region_index()
    new_block = np.vectorize(lambda i: new.block_of[region_names[i]])(new_region)
    new_position = new.normalised_position()

    # Each new cell is interpolated linearly in flux between two flux surfaces of the
    # old grid. Find the old flux surfaces and weights for each new cell.
    old_row = np.zeros((2, new.nx, new.ny), dtype=int)
    weight = np.zeros((2, new.nx, new.ny))
    for b, (start, stop) in enumerate(new.blocks):
        old_start = old.blocks[b][0]
        old_psi = old.psi[:, old_start]
        new_psi = new.psi[:, start]
        if not np.all(np.diff(old_psi) > 0):
            raise ValueError("Poloidal flux does not increase with x in the old grid")
        upper = np.clip(np.searchsorted(old_psi, new_psi), 1, old.nx - 1)
        lower = upper - 1
        w = (new_psi - old_psi[lower]) / (old_psi[upper] - old_psi[lower])
        w = np.clip(w, 0.0, 1.0)  # Hold values beyond the old grid
        old_row[0, :, start:stop] = lower[:, None]
        old_row[1, :, start:stop] = upper[:, None]
        weight[0, :, start:stop] = (1.0 - w)[:, None]
        weight[1, :, start:stop] = w[:, None]

    three_d = {n: d.ndim == 3 and d.shape[2] > 1 for n, d in fields.items()}
    if any(three_d.values()):
        # Old zShift along each flux tube, made continuous across the branch cut
        zshift = _continuous_zshift(old)
        if zshift is None:
            raise ValueError("The old grid has no zShift, needed for 3D variables")

    result = {n: np.zeros((new.nx, new.ny) + d.shape[2:]) for n, d in fields.items()}

    # Work through the flux surfaces of the old grid, interpolating along each to the
    # positions of the new cells which use it
    for x in range(old.nx):
        uses = old_row == x
        new_x, new_y = np.nonzero(uses.any(axis=0))
        if len(new_x) == 0:
            continue
        w = np.where(uses, weight, 0.0).sum(axis=0)[new_x, new_y]

        # Region of the old grid on this flux surface in the y-block of each new cell
        tube_of = old.tube_of_row(x)
        old_region = {
            b: _region_in_block(old, x, b) for b in np.unique(new_block[new_x, new_y])
        }
        regions = [old_region[b] for b in new_block[new_x, new_y]]
        tubes = np.array([tube_of[r] for r in regions])

        # Position along the old flux tube with the same normalised position within the
        # region
        rows = np.array([x - old.tubes[t].xslice.start for t in tubes])
        start = np.array([old.region_start[r][i] for r, i in zip(regions, rows)])
        length = np.array([old.region_length[r][i] for r, i in zip(regions, rows)])
        positions = start + new_position[new_x, new_y] * length

        for t in np.unique(tubes):
            select = tubes == t
            tube = old.tubes[t]
            row = x - tube.xslice.start
            tube_positions = old.position[t][row]
            # Hold the final values between the last cell centres and the targets. In
            # 3D, the values are held along the magnetic field, so zShift is still
            # evaluated at the actual positions.
            s = np.clip(positions[select], tube_positions[0], tube_positions[-1])
            target = (new_x[select], new_y[select])

            for name, data in fields.items():
                values = data[x][tube.cells]
                if three_d[name]:
                    # Interpolate along the magnetic field
                    values = _shift_z(values, zshift[t]["cells"][row], zlength)
                interpolated = _make_interpolator(method, tube_positions, values, 0)(s)
                if three_d[name]:
                    shift = _interpolate_geometry(
                        zshift[t]["positions"][row],
                        zshift[t]["values"][row][None],
                        positions[select],
                    )[0]
                    interpolated = _shift_z(interpolated, -shift, zlength)
                shape = (-1,) + (1,) * (interpolated.ndim - 1)
                result[name][target] += w[select].reshape(shape) * interpolated

    if nz is not None:
        for name, data in result.items():
            if data.ndim == 3:
                result[name] = _resample_z(data, nz)

    return result


def _region_in_block(geometry, x, block):
    """Name of the region of a grid containing radial index x in a y-block"""
    for name, region in geometry.grid.regions.items():
        if geometry.block_of[name] == block and (
            region.xinner_ind <= x < region.xouter_ind
        ):
            return name
    raise ValueError(f"No region contains x={x} in y-block {block}")


def _continuous_zshift(geometry):
    """
    zShift along each flux tube on each flux surface, made continuous across the branch
    cut of the closed flux surfaces, at the cell centres ("cells"), and at the cell
    centres and lower faces together with their positions along the tube ("positions",
    "values").
    """
    interpolation = geometry.interpolation
    centre = interpolation._coord_values("zShift")
    if centre is None:
        return None
    ylow = interpolation._coord_values("zShift_CELL_YLOW")
    jump = interpolation._x_values("ShiftAngle")
    if jump is None:
        warnings.warn(
            "The old grid has no ShiftAngle, so the twist-shift at the branch cut of the "
            "closed flux surfaces is estimated from zShift"
        )

    result = []
    for tube, position, faces in zip(geometry.tubes, geometry.position, geometry.faces):
        tube_centre = centre[tube.xslice][:, tube.cells]
        tube_ylow = None if ylow is None else ylow[tube.xslice][:, tube.cells]
        offsets, _ = tube.continuous_offsets(
            tube_centre, tube_ylow, None if jump is None else jump[tube.xslice]
        )
        positions, values = position, tube_centre + offsets
        if tube_ylow is not None:
            positions = np.concatenate([positions, faces], axis=1)
            values = np.concatenate([values, tube_ylow + offsets], axis=1)
            order = np.argsort(positions[0])
            positions, values = positions[:, order], values[:, order]
        result.append({
            "cells": tube_centre + offsets,
            "positions": positions,
            "values": values,
        })
    return result


def _shift_z(values, shift, zlength):
    """Shift values (..., z) in z by shift (...) using FFTs: returns f(z + shift)"""
    nz = values.shape[-1]
    kz = 2.0 * np.pi * np.arange(nz // 2 + 1) / zlength
    return np.fft.irfft(
        np.fft.rfft(values, axis=-1) * np.exp(1j * shift[..., None] * kz), n=nz, axis=-1
    )


def _resample_z(data, nz):
    """Change the number of points in z of (x, y, z) data using FFTs"""
    old_nz = data.shape[-1]
    if nz == old_nz:
        return data
    fourier = np.fft.rfft(data, axis=-1)
    nmodes = min(fourier.shape[-1], nz // 2 + 1)
    resampled = np.zeros(data.shape[:-1] + (nz // 2 + 1,), dtype=complex)
    resampled[..., :nmodes] = fourier[..., :nmodes]
    return np.fft.irfft(resampled, n=nz, axis=-1) * (nz / old_nz)


def _check_decomposition(gridfile, grid, nxpe, nype, mxg):
    """Check that the new grid can be split between nxpe x nype processors"""
    nx = grid.sizes["x"]
    ny = grid.sizes[grid.metadata["bout_ydim"]]
    if (nx - 2 * mxg) % nxpe != 0:
        raise ValueError(
            f"nxpe={nxpe} does not divide the {nx - 2 * mxg} radial cells of the new grid"
        )
    if ny % nype != 0:
        raise ValueError(f"nype={nype} does not divide ny={ny} of the new grid")
    if nxpe * nype == 1:
        return
    valid, message = HypnotoadGrid(gridfile).check_decomposition(nxpe, nxpe * nype)
    if not valid:
        raise ValueError(
            f"nxpe={nxpe}, nype={nype} is not valid for the new grid: {message}"
        )


def _write_restart(
    paths, fields, attrs, scalars, ranges, *, nxpe, nype, mxg, myg, file_format
):
    """
    Split global fields between processors and write them to restart files.

    Guard cells in y are filled from the neighbouring cells in the same y-block (ranges
    gives the y-indices of each block), or copied from the cell next to them at a
    y-block boundary or target. BOUT++ sets the guard cells itself when the simulation
    starts.
    """
    nx, ny = next(iter(fields.values())).shape[:2]
    mxsub = (nx - 2 * mxg) // nxpe
    mysub = ny // nype

    def y_indices(yproc):
        """Global y-indices of a processor's cells, including guard cells"""
        start, stop = yproc * mysub, (yproc + 1) * mysub
        block_start, block_stop = next((a, b) for a, b in ranges if a <= start < b)
        lower = [max(j, block_start) for j in range(start - myg, start)]
        upper = [min(j, block_stop - 1) for j in range(stop, stop + myg)]
        return np.r_[lower, np.arange(start, stop), upper].astype(int)

    for yproc in range(nype):
        yindex = y_indices(yproc)
        for xproc in range(nxpe):
            xslice = slice(xproc * mxsub, (xproc + 1) * mxsub + 2 * mxg)
            path = paths[yproc * nxpe + xproc]
            with ncDataset(path, "w", format=file_format) as f:
                f.createDimension("x", mxsub + 2 * mxg)
                f.createDimension("y", mysub + 2 * myg)
                nzs = {d.shape[2] for d in fields.values() if d.ndim == 3}
                if nzs:
                    f.createDimension("z", nzs.pop())

                processor_scalars = {
                    **scalars,
                    "NXPE": nxpe,
                    "NYPE": nype,
                    "MXSUB": mxsub,
                    "MYSUB": mysub,
                    "PE_XIND": xproc,
                    "PE_YIND": yproc,
                    "MYPE": yproc * nxpe + xproc,
                }
                for name, value in processor_scalars.items():
                    _write_scalar(f, name, value)

                for name, data in fields.items():
                    block = data[xslice][:, yindex]
                    dims = ("x", "y", "z")[: block.ndim]
                    var = f.createVariable(name, "f8", dims)
                    var[...] = block
                    var.setncatts(attrs[name])


def _write_scalar(f, name, value):
    if isinstance(value, str):
        var = f.createVariable(name, str)
        var[0] = value
    elif isinstance(value, (bool, np.bool_, int, np.integer)):
        var = f.createVariable(name, "i4")
        var.assignValue(int(value))
    else:
        var = f.createVariable(name, "f8")
        var.assignValue(float(value))
