"""
Interpolation in the parallel direction for Hermes-3 simulations in tokamak geometry.

This is a Hermes-3 specific version of xBOUT's ``interpolate_parallel``, used through
``da.hermes.interpolate_parallel()`` and ``ds.hermes.interpolate_parallel()``. It
increases the poloidal resolution of a dataset in post-processing by interpolating along
the magnetic field.

Differences from the xBOUT version:

- Each flux tube is interpolated in one piece, from target to target in the SOL and PFR
  or all the way around the core, rather than region by region. The result is smooth
  across the region boundaries at the X-points.
- 3D fields are interpolated along the magnetic field everywhere, including across the
  branch cut of the closed flux surfaces, where zShift jumps by the twist-shift angle
  ``ShiftAngle``. The fine grid zShift is interpolated using its values at the cell faces
  as well as at the cell centres.
- The cell corners are calculated for the fine grid, so that polygon plots of the result
  work (e.g. ``animate2d``).
- Values next to the targets are not extrapolated. Either the target value implied by
  the y-guard cells is used (the convention used by Hermes-3 boundary conditions), or the
  value of the final cell is held up to the target.
- The xHermes metadata, e.g. ``nyg`` and ``jyseps1_1g``, are updated for the fine grid,
  and the geometry calculated by ``extract_2d_tokamak_geometry`` (``dv``, ``dpol``, ...)
  is recalculated on the fine grid rather than interpolated.
"""

import uuid
import warnings
from copy import deepcopy
from itertools import pairwise

import dask.array
import numpy as np
import xarray as xr
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator, make_interp_spline
from xbout.geometries import apply_geometry
from xbout.utils import _set_attrs_on_all_vars

METHODS = ("cubic", "linear", "quadratic", "pchip", "akima", "makima", "nearest")
TARGET_VALUES = ("guards", "hold")

# Number of cells copied from each end of a closed flux tube (the core) to the other
# end, so that the interpolation is smooth where the end of the tube joins its start
_LOOP_PADDING = 8

# Cell corners, as (corner on the lower y face, corner on the upper y face) of the same
# cell edge
_CELL_EDGES = (
    ("Rxy_lower_left_corners", "Rxy_upper_left_corners"),
    ("Rxy_lower_right_corners", "Rxy_upper_right_corners"),
    ("Zxy_lower_left_corners", "Zxy_upper_left_corners"),
    ("Zxy_lower_right_corners", "Zxy_upper_right_corners"),
)

# Coordinates integrated along the field line or flux surface, which jump at the branch
# cut of the closed flux surfaces: (values at cell centres, values at lower cell faces,
# jump at the branch cut)
_INTEGRATED_COORDS = (
    ("zShift", "zShift_CELL_YLOW", "ShiftAngle"),
    ("poloidal_distance", "poloidal_distance_ylow", "total_poloidal_distance"),
)

# Variables created by extract_2d_tokamak_geometry, which are recalculated on the fine
# grid instead of being interpolated
DERIVED_GEOMETRY = ("x_idx", "y_idx", "dv", "dr", "hthe", "dpol", "dtor")

# Guard cell aware metadata created by xHermes, with the metadata they are derived from
_GUARD_METADATA = (
    ("nyg", "ny"),
    ("ny_innerg", "ny_inner"),
    ("jyseps1_1g", "jyseps1_1"),
    ("jyseps2_1g", "jyseps2_1"),
    ("jyseps1_2g", "jyseps1_2"),
    ("jyseps2_2g", "jyseps2_2"),
)


def interpolate_parallel_dataarray(
    da,
    region=None,
    *,
    n=None,
    toroidal_points=None,
    method="cubic",
    target_values="guards",
    return_dataset=False,
):
    """
    Interpolate a Hermes-3 variable in the parallel direction onto a grid with n times
    more cells in the poloidal direction.

    See ``HermesDataArrayAccessor.interpolate_parallel`` for the arguments.
    """
    name = da.name if da.name is not None else "variable"

    interpolation = _ParallelInterpolation(da, n)
    fine = interpolation.interpolate(
        da, method=method, target_values=target_values, toroidal_points=toroidal_points
    )
    result = interpolation.to_dataset({name: fine}, da.attrs)

    if region is not None:
        result = result[name].bout.from_region(region, with_guards=0)
        result = result.rename(name).bout.to_dataset()

    if return_dataset:
        return result

    return result[name].rename(da.name)


def interpolate_parallel_dataset(
    ds,
    variables,
    *,
    n=None,
    toroidal_points=None,
    method="cubic",
    target_values="guards",
):
    """
    Interpolate Hermes-3 variables in the parallel direction onto a grid with n times
    more cells in the poloidal direction.

    See ``HermesDatasetAccessor.interpolate_parallel`` for the arguments.
    """
    if variables is ...:
        variables = list(ds.data_vars)
    elif isinstance(variables, str):
        variables = [variables]
    else:
        variables = list(variables)

    missing = [v for v in variables if v not in ds.data_vars]
    if missing:
        raise ValueError(f"Variables {missing} are not in the Dataset")

    interpolation = _ParallelInterpolation(ds, n)
    xdim, ydim = interpolation.xdim, interpolation.ydim
    kwargs = {
        "method": method,
        "target_values": target_values,
        "toroidal_points": toroidal_points,
    }

    derived = [v for v in variables if v in DERIVED_GEOMETRY]

    result = {}
    skipped = []
    for name in variables:
        if name in derived:
            continue
        da = ds[name]
        if xdim in da.dims and ydim in da.dims:
            result[name] = interpolation.interpolate(da, **kwargs)
        elif ydim not in da.dims:
            result[name] = da
        else:
            skipped.append(name)

    if skipped:
        warnings.warn(
            f"Variables {skipped} depend on {ydim} but not {xdim}, so cannot be "
            "interpolated. They are not included in the result."
        )

    if derived:
        # Geometry needed to calculate the derived variables on the fine grid
        geometry = {}
        for name in ("J", "Bpxy", "g_33"):
            if name in result:
                geometry[name] = result[name]
            elif name in ds:
                geometry[name] = interpolation.interpolate(ds[name])
        result.update(interpolation.derived_geometry(ds, derived, geometry))

    return interpolation.to_dataset(result, ds.attrs)


def _make_interpolator(method, positions, values, axis):
    """
    Return a function which interpolates values, given at positions along axis, to new
    positions.
    """
    npoints = len(positions)

    if method == "nearest" or npoints == 1:
        midpoints = 0.5 * (positions[1:] + positions[:-1])

        def nearest(new_positions):
            return np.take(values, np.searchsorted(midpoints, new_positions), axis=axis)

        return nearest

    if method in ("linear", "quadratic", "cubic"):
        k = {"linear": 1, "quadratic": 2, "cubic": 3}[method]
        return make_interp_spline(
            positions, values, k=min(k, npoints - 1), axis=axis, check_finite=False
        )

    if method == "pchip":
        return PchipInterpolator(positions, values, axis=axis)

    if method in ("akima", "makima"):
        if npoints < 3:
            return make_interp_spline(positions, values, k=1, axis=axis)
        return Akima1DInterpolator(positions, values, axis=axis, method=method)

    raise ValueError(f"Unrecognised interpolation method '{method}'")


def _interpolate_geometry(positions, values, new_positions):
    """
    Interpolate geometric quantities, which are smooth, along the last axis with a cubic
    spline. Positions where any values are not finite are not used.
    """
    usable = np.all(np.isfinite(values.reshape(-1, values.shape[-1])), axis=0)
    if not np.any(usable):
        return np.full(values.shape[:-1] + (len(new_positions),), np.nan)
    return _make_interpolator("cubic", positions[usable], values[..., usable], axis=-1)(
        new_positions
    )


def _extrapolation_weights(positions, target):
    """
    Weights giving the value at target of the polynomial (of degree up to 3) through
    values at positions
    """
    degree = min(3, len(positions) - 1)
    vandermonde = np.vander(positions, degree + 1)
    return np.vander([target], degree + 1)[0] @ np.linalg.pinv(vandermonde)


class _FluxTube:
    """
    Regions connected in the y-direction, which are interpolated together along their
    whole length. A flux tube is either open, ending on targets at both ends, or closed,
    i.e. periodic in y like the core. In a closed flux tube, cells from each end of the
    tube are copied to the other end ('padding') so that the interpolation is smooth
    across the join.

    The cells of the tube are, in order along the tube: any target guard cells at the
    lower end, the cells of each region (with any padding), and any target guard cells
    at the upper end.
    """

    def __init__(self, regions, closed, *, myg, n, dy, fine_start):
        self.regions = regions
        self.closed = closed

        xinner, xouter = regions[0].xinner_ind, regions[0].xouter_ind
        for region in regions:
            if (region.xinner_ind, region.xouter_ind) != (xinner, xouter):
                raise ValueError(
                    f"Regions {[r.name for r in regions]} are connected in y but do not "
                    "cover the same radial range."
                )
        self.xslice = slice(xinner, xouter)

        # Cells inside the domain, excluding target guard cells
        cells, region_index = [], []
        for i, region in enumerate(regions):
            lower = region.ylower_ind
            if region.connection_lower_y is None:
                lower += myg
            upper = region.yupper_ind
            if region.connection_upper_y is None:
                upper -= myg
            cells.extend(range(lower, upper))
            region_index.extend([i] * (upper - lower))
        cells = np.array(cells, dtype=int)
        region_index = np.array(region_index, dtype=int)
        ncells = len(cells)

        if closed:
            npad = min(_LOOP_PADDING, ncells)
            cells = np.r_[cells[-npad:], cells, cells[:npad]]
            region_index = np.r_[
                region_index[-npad:], region_index, region_index[:npad]
            ]
            loop = np.r_[
                np.full(npad, -1), np.zeros(ncells, dtype=int), np.full(npad, 1)
            ]
            lower_guards = upper_guards = np.array([], dtype=int)
        else:
            npad = 0
            loop = np.zeros(ncells, dtype=int)
            lower = regions[0].ylower_ind
            upper = regions[-1].yupper_ind
            lower_guards = np.arange(lower, lower + myg, dtype=int)
            upper_guards = np.arange(upper - myg, upper, dtype=int)

        self.nlower = len(lower_guards)
        self.nupper = len(upper_guards)
        self.cells = np.r_[lower_guards, cells, upper_guards].astype(int)
        # Cells inside the domain (no padding or guard cells)
        self.main = slice(self.nlower + npad, self.nlower + npad + ncells)
        # Cells used as interpolation points (including padding, but not guard cells)
        self.interior = slice(self.nlower, len(self.cells) - self.nupper)

        # Connections between regions: the tube crosses into a different region after
        # cell self.connections[i]. Connections between the same pair of regions are
        # labelled the same.
        changes = (region_index[1:] != region_index[:-1]) | (loop[1:] != loop[:-1])
        crossings = np.nonzero(changes)[0]
        self.connections = self.nlower + crossings
        self.connection_labels = [
            (region_index[i], region_index[i + 1]) for i in crossings
        ]

        # Indices in self.cells of the cells of each region inside the domain, with
        # the target guard cells of the regions at the ends
        bounds = np.r_[0, self.connections + 1, self.nlower + len(cells) + self.nupper]
        self.segments = [
            np.arange(start, stop)
            for start, stop in pairwise(bounds)
            if start < self.nlower + npad + ncells and stop > self.nlower + npad
        ]

        # Position along the flux tube of the cell centres, and the cell widths
        self.width = dy[self.cells]
        self.position = np.cumsum(self.width) - 0.5 * self.width

        # Fine cells: n in each cell inside the domain. Fine target guard cells have the
        # same width as the fine cells next to them.
        main_width = self.width[self.main]
        main_lower = self.position[self.main] - 0.5 * main_width
        fine_lower = (
            main_lower[:, None] + np.arange(n) / n * main_width[:, None]
        ).ravel()
        fine_width = np.repeat(main_width / n, n)

        if self.nlower > 0:
            width = fine_width[0]
            fine_lower = np.r_[
                fine_lower[0] - width * np.arange(self.nlower, 0, -1), fine_lower
            ]
            fine_width = np.r_[np.full(self.nlower, width), fine_width]
        if self.nupper > 0:
            width = fine_width[-1]
            fine_lower = np.r_[
                fine_lower, fine_lower[-1] + width * np.arange(1, self.nupper + 1)
            ]
            fine_width = np.r_[fine_width, np.full(self.nupper, width)]

        self.fine_lower = fine_lower
        self.fine_position = fine_lower + 0.5 * fine_width
        self.fine_upper = fine_lower + fine_width

        # Index of each fine cell in the global fine arrays
        self.fine_index = np.concatenate([
            fine_start[lower_guards],
            (fine_start[self.cells[self.main], None] + np.arange(n)).ravel(),
            fine_start[upper_guards],
        ]).astype(int)
        # Index in self.cells of the cell containing each fine cell. Fine target guard
        # cells are assigned to the cell next to the target.
        self.fine_parent = np.concatenate([
            np.full(self.nlower, self.main.start),
            np.repeat(np.arange(self.main.start, self.main.stop), n),
            np.full(self.nupper, self.main.stop - 1),
        ]).astype(int)
        # Fine cells inside the domain
        self.fine_main = slice(self.nlower, len(self.fine_index) - self.nupper)

    def continuous_offsets(self, centre, ylow, jump):
        """
        Offsets to add to a quantity integrated along the flux tube, such as zShift, to
        make it continuous along the tube. Only closed flux tubes have a branch cut,
        where the quantity jumps by 'jump' (if given) or by an estimate of the jump.
        Offsets are non-zero beyond the branch cut.

        Parameters
        ----------
        centre : ndarray (x, cells)
            Values at the cell centres
        ylow : ndarray (x, cells) or None
            Values at the lower faces of the cells
        jump : ndarray (x) or None
            Jump at the branch cut, e.g. ShiftAngle for zShift. NaN on open field lines.

        Returns
        -------
        offsets : ndarray (x, cells)
        estimated : bool
            True if the jump at a branch cut was estimated because 'jump' is None
        """
        offsets = np.zeros(centre.shape)
        if not self.closed or len(self.connections) == 0:
            return offsets, False

        position, width = self.position, self.width
        steps = []
        for i in self.connections:
            # Value at the face between cell i and the next cell, in the frame of cell
            # i, extrapolated from cell i and the previous cell if it is in the same
            # region
            sample_cells = [i]
            if i - 1 >= self.nlower and (i - 1) not in self.connections:
                sample_cells = [i - 1, i]
            sample_positions, sample_values = [], []
            for j in sample_cells:
                if ylow is not None:
                    sample_positions.append(position[j] - 0.5 * width[j])
                    sample_values.append(ylow[:, j])
                sample_positions.append(position[j])
                sample_values.append(centre[:, j])
            weights = _extrapolation_weights(
                np.array(sample_positions) - position[i], 0.5 * width[i]
            )
            face_value = weights @ np.array(sample_values)

            # The same face in the frame of the next cell
            if ylow is not None:
                next_face_value = ylow[:, i + 1]
            else:
                sample_cells = [i + 1]
                if i + 2 < len(position) and (i + 1) not in self.connections:
                    sample_cells = [i + 1, i + 2]
                weights = _extrapolation_weights(
                    position[sample_cells] - position[i + 1], -0.5 * width[i + 1]
                )
                next_face_value = weights @ centre[:, sample_cells].T

            steps.append(face_value - next_face_value)

        steps = np.array(steps)  # (connection, x)

        if jump is not None:
            # Jumps are a whole number of 'jump'
            valid = np.isfinite(jump) & (jump != 0.0)
            safe_jump = np.where(valid, jump, 1.0)
            steps = np.where(valid, np.round(steps / safe_jump) * safe_jump, 0.0)
            estimated = False
        else:
            # Assume that the branch cut is at the connection where the jump is largest,
            # which may appear at both ends of the tube because of the padding
            labels = self.connection_labels
            size = {
                label: np.nanmean(
                    np.abs([s for s, l in zip(steps, labels) if l == label])
                )
                for label in set(labels)
            }
            branch_cut = max(size, key=size.get)
            steps = np.array([
                s if l == branch_cut else 0.0 * s for s, l in zip(steps, labels)
            ])
            estimated = True

        steps = np.where(np.isfinite(steps), steps, 0.0)
        for i, step in zip(self.connections, steps):
            offsets[:, i + 1 :] += step[:, None]

        # Offsets are relative to the start of the tube inside the domain
        offsets -= offsets[:, [self.main.start]]

        return offsets, estimated


class _ParallelInterpolation:
    """
    Calculates the fine grid, and interpolates variables onto it.

    Parameters
    ----------
    obj : xarray.DataArray or xarray.Dataset
        Hermes-3 data in toroidal geometry. Its coordinates are used to calculate the
        fine grid.
    n : int or None
        Factor to increase the poloidal resolution by
    """

    def __init__(self, obj, n):
        if obj.attrs.get("geometry") != "toroidal" or "regions" not in obj.attrs:
            raise ValueError(
                "interpolate_parallel requires tokamak data: load the simulation with "
                "geometry='toroidal' and a grid file."
            )

        self.metadata = obj.attrs["metadata"]
        m = self.metadata
        self.xdim = m["bout_xdim"]
        self.ydim = m["bout_ydim"]
        self.zdim = m["bout_zdim"]

        if n is None:
            n = m.get("fine_interpolation_factor", 8)
        if int(n) != n or n < 1:
            raise ValueError(f"n must be a positive integer, got {n}")
        self.n = int(n)

        self.regions = obj.attrs["regions"]
        for region in self.regions.values():
            if region.ylower_ind is None or region.xinner_ind is None:
                raise ValueError(
                    "interpolate_parallel needs data covering the whole grid, not data "
                    "selected with from_region()"
                )

        self.coords = obj.coords
        self.nx = obj.sizes[self.xdim]
        self.ny = obj.sizes[self.ydim]
        self.myg = m["MYG"] if m["keep_yboundaries"] else 0

        dy = self._coord_values("dy")
        if dy is None:
            raise ValueError("The dy coordinate is needed to interpolate in y")
        # dy is the same at all x
        self.dy = dy[self.nx // 2, :]

        # Rows of target guard cells have the same number of cells in the fine grid. All
        # other rows have n times more cells.
        guard_rows = np.zeros(self.ny, dtype=bool)
        for region in self.regions.values():
            if region.connection_lower_y is None:
                guard_rows[region.ylower_ind : region.ylower_ind + self.myg] = True
            if region.connection_upper_y is None:
                guard_rows[region.yupper_ind - self.myg : region.yupper_ind] = True
        self.fine_start = np.r_[0, np.cumsum(np.where(guard_rows, 1, self.n))]
        self.ny_fine = int(self.fine_start[-1])
        # Index of the coarse row each fine row is in
        self.coarse_row = np.repeat(np.arange(self.ny), np.diff(self.fine_start))

        self.tubes = [
            _FluxTube(
                regions,
                closed,
                myg=self.myg,
                n=self.n,
                dy=self.dy,
                fine_start=self.fine_start,
            )
            for regions, closed in self._find_flux_tubes()
        ]

        self.fine_metadata = _fine_metadata(m, self.n)
        self._fine_coords = None
        self._zshift = None

    def _find_flux_tubes(self):
        """
        Group the regions into flux tubes: chains of regions connected in y, in order of
        increasing y.
        """
        regions = self.regions

        def next_region(region):
            return regions.get(region.connection_upper_y)

        tubes = []
        used = set()

        # Open flux tubes start at a region with no lower connection
        for region in regions.values():
            if region.connection_lower_y in regions:
                continue
            tube = [region]
            while (upper := next_region(tube[-1])) is not None:
                if upper in tube:
                    raise ValueError(f"Inconsistent y-connections of {upper.name}")
                tube.append(upper)
            tubes.append((tube, False))
            used.update(r.name for r in tube)

        # All other regions are in closed flux tubes
        for region in regions.values():
            if region.name in used:
                continue
            tube = [region]
            while (upper := next_region(tube[-1])) is not region:
                if upper is None or upper in tube:
                    raise ValueError(f"Inconsistent y-connections of {region.name}")
                tube.append(upper)
            tubes.append((tube, True))
            used.update(r.name for r in tube)

        return tubes

    def _coord_values(self, name):
        """Values of a coordinate depending on x and y as an (x, y) array, or None"""
        if name not in self.coords:
            return None
        coord = self.coords[name]
        if set(coord.dims) != {self.xdim, self.ydim}:
            return None
        return np.asarray(coord.transpose(self.xdim, self.ydim).values, dtype=float)

    def _x_values(self, name):
        """Values of a coordinate depending only on x, or None"""
        if name not in self.coords or self.coords[name].dims != (self.xdim,):
            return None
        return np.asarray(self.coords[name].values, dtype=float)

    def _integrated_coord(self, centre_name, ylow_name, jump_name):
        """
        Interpolate a coordinate which is integrated along the flux tubes, such as
        zShift, using the values at both cell centres and lower cell faces.

        Returns
        -------
        values : list of dict
            For each flux tube, values made continuous along the tube at the tube's cells
            ("cells"), the fine cell centres ("fine") and the fine cell lower faces
            ("fine_ylow"), and the offsets which were added at the fine cells
            ("fine_offsets").
        estimated : bool
            True if the jump at a branch cut had to be estimated
        """
        centre = self._coord_values(centre_name)
        ylow = self._coord_values(ylow_name)
        jump = self._x_values(jump_name)

        result = []
        estimated = False
        for tube in self.tubes:
            tube_centre = centre[tube.xslice][:, tube.cells]
            tube_ylow = None if ylow is None else ylow[tube.xslice][:, tube.cells]
            tube_jump = None if jump is None else jump[tube.xslice]

            offsets, tube_estimated = tube.continuous_offsets(
                tube_centre, tube_ylow, tube_jump
            )
            estimated = estimated or tube_estimated

            positions = tube.position
            values = tube_centre + offsets
            if tube_ylow is not None:
                positions = np.r_[positions, tube.position - 0.5 * tube.width]
                values = np.concatenate([values, tube_ylow + offsets], axis=1)
                order = np.argsort(positions)
                positions, values = positions[order], values[:, order]

            result.append({
                "cells": tube_centre + offsets,
                "fine": _interpolate_geometry(positions, values, tube.fine_position),
                "fine_ylow": _interpolate_geometry(positions, values, tube.fine_lower),
                "fine_offsets": offsets[:, tube.fine_parent],
            })
        return result, estimated

    def zshift(self):
        """zShift along each flux tube, made continuous across the branch cut"""
        if self._zshift is None:
            if self._coord_values("zShift") is None:
                raise ValueError(
                    "zShift is needed to interpolate 3D variables along the magnetic "
                    "field. Load the simulation with geometry='toroidal' and a grid file."
                )
            self._zshift, estimated = self._integrated_coord(*_INTEGRATED_COORDS[0])
            if estimated:
                warnings.warn(
                    "ShiftAngle is not available, so the twist-shift at the branch cut "
                    "of the closed flux surfaces was estimated from zShift. To use the "
                    "exact value, open the simulation with xhermes.open() and a grid "
                    "file containing ShiftAngle."
                )
        return self._zshift

    def fine_coords(self):
        """Coordinates of the fine grid which depend on y, as a dict of DataArrays"""
        if self._fine_coords is not None:
            return self._fine_coords

        xdim, ydim = self.xdim, self.ydim
        result = {}

        def make(name, values, dims):
            coord = self.coords[name]
            return xr.DataArray(values, dims=dims, attrs=dict(coord.attrs)).transpose(
                *coord.dims
            )

        def along_tubes(values):
            """Interpolate (..., x, y) values along the flux tubes"""
            fine = np.full(values.shape[:-1] + (self.ny_fine,), np.nan)
            for tube in self.tubes:
                fine[..., tube.xslice, tube.fine_index] = _interpolate_geometry(
                    tube.position,
                    values[..., tube.xslice, :][..., tube.cells],
                    tube.fine_position,
                )
            return fine

        # Poloidal coordinate and spacing. Cells are split into n, and target guard cells
        # have the spacing of the fine cells next to them.
        theta = np.asarray(self.coords[ydim].values, dtype=float)
        fine_theta = theta[self.coarse_row]
        dy = self._coord_values("dy")
        fine_dy = dy[:, self.coarse_row] / self.n
        for tube in self.tubes:
            parent = tube.fine_parent
            fine_theta[tube.fine_index] = theta[tube.cells[parent]] + (
                tube.fine_position - tube.position[parent]
            )
            fine_dy[tube.xslice, tube.fine_index] = (
                dy[tube.xslice][:, tube.cells[parent]] / self.n
            )
        result[ydim] = make(ydim, fine_theta, (ydim,))
        result["dy"] = make("dy", fine_dy, (xdim, ydim))

        corners = {name for edge in _CELL_EDGES for name in edge}
        integrated = {name for names in _INTEGRATED_COORDS for name in names[:2]}

        for name, coord in self.coords.items():
            if ydim not in coord.dims or name in result:
                continue
            if name in corners or name in integrated:
                continue
            if name == "theta_idx":
                result[name] = make(name, np.arange(self.ny_fine), (ydim,))
            elif xdim not in coord.dims:
                # Use the value of the coarse cell each fine cell is in
                other = [d for d in coord.dims if d != ydim]
                values = np.asarray(coord.transpose(*other, ydim).values)
                result[name] = make(name, values[..., self.coarse_row], (*other, ydim))
            else:
                other = [d for d in coord.dims if d not in (xdim, ydim)]
                values = np.asarray(coord.transpose(*other, xdim, ydim).values, float)
                result[name] = make(name, along_tubes(values), (*other, xdim, ydim))

        # Cell corners: interpolate positions along each cell edge, using the corners as
        # values at the cell faces
        for lower_name, upper_name in _CELL_EDGES:
            lower = self._coord_values(lower_name)
            upper = self._coord_values(upper_name)
            if lower is None or upper is None:
                continue
            fine_lower = np.full((self.nx, self.ny_fine), np.nan)
            fine_upper = np.full((self.nx, self.ny_fine), np.nan)
            for tube in self.tubes:
                # Edges on the boundary with another flux tube (the separatrix) are
                # interpolated separately in each region, because the separatrix has a
                # corner at the X-point, and so that cells on both sides of the boundary
                # share the same edge
                start, stop = tube.xslice.start, tube.xslice.stop
                if "left" in lower_name:
                    separatrix = slice(start, start + 1) if start > 0 else None
                else:
                    separatrix = slice(stop - 1, stop) if stop < self.nx else None
                xslice = tube.xslice
                for segment in [np.arange(len(tube.cells))] + tube.segments:
                    cells = tube.cells[segment]
                    faces = tube.position[segment] - 0.5 * tube.width[segment]
                    positions = np.r_[faces, faces[-1] + tube.width[segment[-1]]]
                    values = np.concatenate(
                        [lower[xslice][:, cells], upper[xslice][:, cells[-1:]]], axis=1
                    )
                    fine = np.isin(tube.fine_parent, segment)
                    index = tube.fine_index[fine]
                    fine_lower[xslice, index] = _interpolate_geometry(
                        positions, values, tube.fine_lower[fine]
                    )
                    fine_upper[xslice, index] = _interpolate_geometry(
                        positions, values, tube.fine_upper[fine]
                    )
                    # After the whole flux tube, only the separatrix is done by region
                    xslice = separatrix
                    if xslice is None:
                        break
            result[lower_name] = make(lower_name, fine_lower, (xdim, ydim))
            result[upper_name] = make(upper_name, fine_upper, (xdim, ydim))

        # Coordinates integrated along the flux tubes. The offsets that made them
        # continuous are removed, so they keep the convention of the original grid.
        for centre_name, ylow_name, jump_name in _INTEGRATED_COORDS:
            if self._coord_values(centre_name) is None:
                continue
            if centre_name == "zShift":
                tubes = self.zshift()
            else:
                tubes, _ = self._integrated_coord(centre_name, ylow_name, jump_name)
            fine_centre = np.full((self.nx, self.ny_fine), np.nan)
            fine_ylow = np.full((self.nx, self.ny_fine), np.nan)
            for tube, values in zip(self.tubes, tubes):
                offsets = values["fine_offsets"]
                fine_centre[tube.xslice, tube.fine_index] = values["fine"] - offsets
                fine_ylow[tube.xslice, tube.fine_index] = values["fine_ylow"] - offsets
            result[centre_name] = make(centre_name, fine_centre, (xdim, ydim))
            if self._coord_values(ylow_name) is not None:
                result[ylow_name] = make(ylow_name, fine_ylow, (xdim, ydim))

        self._fine_coords = result
        return result

    def interpolate(
        self, da, *, method="cubic", target_values="guards", toroidal_points=None
    ):
        """
        Interpolate a variable onto the fine grid. The result has the attributes of the
        original variable, with the coordinates of the fine grid.
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got '{method}'")
        if target_values not in TARGET_VALUES:
            raise ValueError(
                f"target_values must be one of {TARGET_VALUES}, got '{target_values}'"
            )

        xdim, ydim, zdim = self.xdim, self.ydim, self.zdim
        if xdim not in da.dims or ydim not in da.dims:
            raise ValueError(f"{da.name} must depend on {xdim} and {ydim}")
        if (da.sizes[xdim], da.sizes[ydim]) != (self.nx, self.ny):
            raise ValueError(f"{da.name} does not cover the whole grid")

        location = da.attrs.get("cell_location", "CELL_CENTRE")
        if location not in ("CELL_CENTRE", "CELL_ZLOW"):
            raise NotImplementedError(
                f"Interpolation of {location} variables is not implemented"
            )

        if zdim in da.coords and zdim not in da.dims and self.metadata.get("nz", 1) > 1:
            warnings.warn(
                f"{da.name} is a single toroidal slice of a 3D simulation, so it is "
                "interpolated in the poloidal direction rather than along the magnetic "
                f"field. Interpolate before selecting a value of {zdim}."
            )

        three_d = zdim in da.dims and da.sizes[zdim] > 1
        phases = None
        nz = None
        if three_d:
            nz = da.sizes[zdim]
        if three_d and da.attrs.get("direction_y", "Standard") == "Standard":
            if nz != self.metadata.get("nz", nz):
                raise ValueError(
                    f"{da.name} must contain the whole toroidal domain to be "
                    "interpolated along the magnetic field"
                )
            # Fourier phases to transform to and from field-aligned coordinates, using
            # zShift made continuous along each flux tube
            dz = float(np.asarray(self.coords["dz"].values).flat[0])
            kz = 2.0 * np.pi * np.arange(nz // 2 + 1) / (nz * dz)
            phases = [
                (
                    np.exp(1j * values["cells"][..., None] * kz),
                    np.exp(-1j * values["fine"][..., None] * kz),
                )
                for values in self.zshift()
            ]

        core_dims = [xdim, ydim] + ([zdim] if three_d else [])
        other_dims = [d for d in da.dims if d not in core_dims]
        data = da.transpose(*other_dims, *core_dims).data
        nother = len(other_dims)

        if not isinstance(data, dask.array.Array):
            # Work in chunks to limit memory use, as the result is n times bigger
            data = dask.array.from_array(data, chunks=-1)
            if nother > 0:
                data = data.rechunk({0: 1 if three_d else "auto"})
        data = data.rechunk({i: -1 for i in range(nother, data.ndim)})

        out_chunks = data.chunks[:nother] + ((self.nx,), (self.ny_fine,))
        if three_d:
            out_chunks += ((nz,),)
        dtype = da.dtype if np.issubdtype(da.dtype, np.floating) else np.float64

        fine = data.map_blocks(
            _interpolate_block,
            tubes=self.tubes,
            ny_fine=self.ny_fine,
            method=method,
            use_guards=target_values == "guards",
            phases=phases,
            nz=nz,
            three_d=three_d,
            dtype=dtype,
            chunks=out_chunks,
            meta=np.array((), dtype=dtype),
            name=f"hermes-interpolate-parallel-{uuid.uuid4().hex}",
        )

        coords = {
            name: coord.variable
            for name, coord in da.coords.items()
            if ydim not in coord.dims
        }
        for name, coord in self.fine_coords().items():
            if set(coord.dims) <= set(da.dims):
                coords[name] = coord.variable

        result = xr.DataArray(
            fine, dims=(*other_dims, *core_dims), coords=coords, name=da.name
        ).transpose(*da.dims)
        result.attrs = dict(da.attrs)

        if toroidal_points is not None and zdim in result.dims:
            if isinstance(toroidal_points, int):
                stride = (result.sizes[zdim] + toroidal_points - 1) // toroidal_points
                result = result.isel({zdim: slice(None, None, stride)})
            else:
                result = result.isel({zdim: toroidal_points})

        return result

    def derived_geometry(self, ds, names, geometry):
        """
        Calculate variables created by extract_2d_tokamak_geometry on the fine grid.

        Parameters
        ----------
        ds : xarray.Dataset
            Original Dataset
        names : list of str
            Variables to calculate
        geometry : dict of DataArray
            J, Bpxy and g_33 on the fine grid, where available
        """
        xdim, ydim = self.xdim, self.ydim
        coords = self.fine_coords()

        def get(name):
            if name in geometry:
                return geometry[name].variable
            if name in coords:
                return coords[name].variable
            if name in ds.coords and ydim not in ds[name].dims:
                return ds[name].variable
            raise ValueError(f"{name} is needed to calculate {names} on the fine grid")

        shape = (self.nx, self.ny_fine)
        result = {}
        for name in names:
            if name == "x_idx":
                values = np.broadcast_to(np.arange(self.nx)[:, None], shape)
                variable = xr.Variable((xdim, ydim), values.copy())
            elif name == "y_idx":
                values = np.broadcast_to(np.arange(self.ny_fine)[None, :], shape)
                variable = xr.Variable((xdim, ydim), values.copy())
            elif name == "dv":
                variable = get("dx") * get("dy") * get("dz") * get("J")
            elif name == "dr":
                variable = get("dx") / (get("R") * get("Bpxy"))
            elif name == "hthe":
                variable = get("J") * get("Bpxy")
            elif name == "dpol":
                variable = get("dy") * get("J") * get("Bpxy")
            elif name == "dtor":
                variable = get("dz") * np.sqrt(get("g_33"))
            else:
                raise ValueError(f"Unknown derived geometry variable {name}")
            result[name] = xr.DataArray(
                variable.transpose(*ds[name].dims), attrs=dict(ds[name].attrs)
            )
        return result

    def to_dataset(self, variables, attrs):
        """
        Make a Dataset of variables on the fine grid, with the metadata and regions of
        the fine grid.
        """
        ds = xr.Dataset(variables)
        ds.attrs = {
            key: value
            for key, value in attrs.items()
            if key not in ("direction_y", "direction_z", "cell_location")
        }

        metadata = deepcopy(self.fine_metadata)
        topology = metadata.get("topology")
        ds = _set_attrs_on_all_vars(ds, "metadata", metadata)
        for key in ("options", "geometry"):
            if key in attrs:
                ds = _set_attrs_on_all_vars(ds, key, attrs[key])

        # Create the regions of the fine grid
        ds = apply_geometry(ds, attrs["geometry"])

        # xBOUT does not distinguish upper and lower single null, but xHermes does
        if topology is not None:
            ds.metadata["topology"] = topology

        return ds


def _interpolate_block(
    block, *, tubes, ny_fine, method, use_guards, phases, nz, three_d
):
    """
    Interpolate a block of data with dimensions (..., x, y) or (..., x, y, z) onto the
    fine grid, flux tube by flux tube.

    Parameters
    ----------
    block : ndarray
        The data
    tubes : list of _FluxTube
    ny_fine : int
        Size of the fine grid in y
    method : str
        Interpolation method
    use_guards : bool
        Use the target guard cells to get the values at the targets
    phases : list of (ndarray, ndarray) or None
        For each flux tube, the Fourier phases to transform to field-aligned
        coordinates on the original grid, and from field-aligned coordinates on the fine
        grid. None if no transform is needed.
    nz : int or None
        Number of points in z
    three_d : bool
        If True, the last dimension of block is z
    """
    yaxis = -2 if three_d else -1
    dtype = block.dtype if np.issubdtype(block.dtype, np.floating) else np.float64
    out_shape = list(block.shape)
    out_shape[yaxis] = ny_fine
    result = np.full(out_shape, np.nan, dtype=dtype)

    if phases is not None:
        fourier = np.fft.rfft(block, axis=-1)

    def take(a, index):
        return np.take(a, index, axis=yaxis)

    for tube, tube_phases in zip(tubes, phases or [None] * len(tubes)):
        if tube_phases is not None:
            # Transform to field-aligned coordinates
            tube_data = take(fourier[..., tube.xslice, :, :], tube.cells)
            tube_data = np.fft.irfft(tube_data * tube_phases[0], n=nz, axis=-1)
        elif three_d:
            tube_data = take(block[..., tube.xslice, :, :], tube.cells)
        else:
            tube_data = take(block[..., tube.xslice, :], tube.cells)
        tube_data = tube_data.astype(float, copy=False)

        positions = tube.position[tube.interior]
        values = take(tube_data, np.arange(len(tube.cells))[tube.interior])

        # Values at the targets from the guard cells: Hermes-3 boundary conditions
        # set the guard cells so that the average of the final cell and the first
        # guard cell is the value at the target
        lower_value = upper_value = None
        if tube.nlower > 0 and use_guards:
            first = take(tube_data, [tube.main.start])
            lower_value = 0.5 * (take(tube_data, [tube.main.start - 1]) + first)
            lower_value = np.where(np.isfinite(lower_value), lower_value, first)
            face = tube.position[tube.main.start] - 0.5 * tube.width[tube.main.start]
            positions = np.r_[face, positions]
            values = np.concatenate([lower_value, values], axis=yaxis)
        if tube.nupper > 0 and use_guards:
            last = take(tube_data, [tube.main.stop - 1])
            upper_value = 0.5 * (last + take(tube_data, [tube.main.stop]))
            upper_value = np.where(np.isfinite(upper_value), upper_value, last)
            face = (
                tube.position[tube.main.stop - 1] + 0.5 * tube.width[tube.main.stop - 1]
            )
            positions = np.r_[positions, face]
            values = np.concatenate([values, upper_value], axis=yaxis)

        # Hold the final values constant towards the targets rather than
        # extrapolating
        fine_positions = np.clip(
            tube.fine_position[tube.fine_main], positions[0], positions[-1]
        )
        fine = _make_interpolator(method, positions, values, yaxis)(fine_positions)

        # Fine target guard cells, set so that the average of the final cell and the
        # first guard cell is the value at the target
        parts = [fine]
        if tube.nlower > 0:
            if lower_value is None:
                guards = np.repeat(take(fine, [0]), tube.nlower, axis=yaxis)
            else:
                guards = 2.0 * lower_value - take(fine, np.arange(tube.nlower)[::-1])
            parts.insert(0, guards)
        if tube.nupper > 0:
            if upper_value is None:
                guards = np.repeat(take(fine, [-1]), tube.nupper, axis=yaxis)
            else:
                guards = 2.0 * upper_value - take(fine, -1 - np.arange(tube.nupper))
            parts.append(guards)
        fine = np.concatenate(parts, axis=yaxis)

        if tube_phases is not None:
            # Transform back from field-aligned coordinates
            fine = np.fft.irfft(
                np.fft.rfft(fine, axis=-1) * tube_phases[1], n=nz, axis=-1
            )

        if three_d:
            result[..., tube.xslice, tube.fine_index, :] = fine
        else:
            result[..., tube.xslice, tube.fine_index] = fine

    return result


def _fine_metadata(metadata, n):
    """Metadata for a grid with n times more cells in the y-direction"""
    m = deepcopy(metadata)

    for name in ("jyseps1_1", "jyseps2_1", "jyseps1_2", "jyseps2_2"):
        # Negative values (no X-point) are left as they are
        if name in m and m[name] >= 0:
            m[name] = n * (m[name] + 1) - 1

    for name in ("ny", "ny_inner", "MYSUB"):
        if name in m:
            m[name] = n * m[name]

    # The number of guard cells does not change
    for name, base in _GUARD_METADATA:
        if name in m and base in m:
            m[name] = m[base] + (metadata[name] - metadata[base])

    return m
