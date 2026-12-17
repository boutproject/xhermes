import numpy as np
import math
from xarray import register_dataarray_accessor, register_dataset_accessor
from xbout import BoutDataArrayAccessor, BoutDatasetAccessor

from .selectors import _select_region, selector_poloidal, selector_radial


@register_dataset_accessor("hermes")
class HermesDatasetAccessor(BoutDatasetAccessor):
    """
    Methods on Hermes-3 datasets
    """

    def __init__(self, ds):
        super().__init__(ds)

    def select_region(
        self, radial_region=None, poloidal_region=None, custom_selection=None
    ):
        """
        Select a radial/poloidal region from the dataset

        Parameters
        ----------
        poloidal_region : str
            Poloidal region name to select. See xhermes.selectors.get_poloidal_slices.
        radial_region : str
            Radial region name to select. See xhermes.selectors.slice_2d.
        custom_selection : tuple of slices, optional
            Custom selection in the form (slice(x_start, x_end), slice(theta_start, theta_end)).
            If provided, this will override the radial_region and poloidal_region parameters.

        Returns
        -------
        xarray.Dataset
            Dataset with data selected for the specified region.
        """
        return _select_region(
            self.data, radial_region, poloidal_region, custom_selection
        )

    def unnormalise(self):
        """
        In-place modify data, converting to SI units

        Normalisation values set in load.open_hermesdataset
        in attrs['conversion']
        """

        # Un-normalise data arrays
        for key, da in self.data.items():
            da.hermes.unnormalise()

        # Un-normalise coordinates
        for coord in ["dx", "dy", "dz", "t"]:
            units_type = self.data[coord].attrs.get("units_type", "unknown")
            if (units_type == "unknown") or (units_type == "SI"):
                continue
            elif units_type == "hermes":
                # Un-normalise coordinate, modifying in place
                self.data[coord] = (
                    self.data[coord] * self.data[coord].attrs["conversion"]
                )
                self.data[coord].attrs["units_type"] = "SI"
            else:
                raise ValueError("Unrecognised units_type: " + units_type)

    def extract_1d_tokamak_geometry(self, remove_outer=False):
        """
        Process the results to generate 1D relevant geometry data:
        - Reconstruct pos, the cell position in [m] from upstream from dy
        - Calculate cross-sectional area da and volume dv

        Notes
        ----------
        - dy is technically in flux space, but in 1D
          this is the same as in regular space and in units of [m]

        Returns
        ----------
        - Dataset with the new geometry
        """
        ds = self.data.squeeze()  # Get rid of 1-length dimensions
        m = ds.metadata

        if m["geometry_extracted"]:
            raise Exception(
                "extract_1d_tokamak_geometry was called twice! Note: this is now done automatically upon loading"
            )

        # Reconstruct grid position (pos, as in position) from dy
        dy = ds.coords["dy"].values
        n = len(dy)
        pos = np.zeros(n)
        pos[0] = 0.5 * dy[0]

        for i in range(1, n):
            pos[i] = pos[i - 1] + 0.5 * dy[i - 1] + 0.5 * dy[i]

        # Set 0 to be at first cell boundary in domain
        if remove_outer is True:
            pos -= (pos[2] + pos[3]) / 2
        else:
            pos -= (pos[1] + pos[2]) / 2

        ds["pos"] = (["y"], pos)

        # Make pos the main coordinate instead of y
        ds = ds.swap_dims({"y": "pos"})
        ds.coords["pos"].attrs = ds.coords["y"].attrs

        ds["pos"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "parallel position",
            "long_name": "Parallel connection length",
        })

        # Derive and append metadata for the cross-sectional area
        # and volume. The conversions are 1 because the derivation
        # is from already-normalised parameters
        ds["da"] = ds.dx * ds.dz * ds.J / np.sqrt(ds.g_22)
        ds["da"].attrs.update({
            "conversion": 1,
            "units": "m2",
            "standard_name": "cross-sectional area",
            "long_name": "Cell parallel cross-sectional area",
        })

        ds["dv"] = ds.J * ds.dx * ds.dy * ds.dz
        ds["dv"].attrs.update({
            "conversion": 1,
            "units": "m3",
            "standard_name": "cell volume",
            "long_name": "Cell Volume",
        })

        return ds

    def extract_2d_tokamak_geometry(self):
        """
        Process the results to generate 2D relevant geometry data:

        Calculates
        ----------
        - nxg and nyg, versions of ny and nx which always include guard cells
          if they exist in the dataset, and do not include them if they don't
        - jyseps1_1g, jyseps1_2g, ..., versions of jyseps which account for guards in the
          same way as nxg and nyg
        - x_idx, y_idx: arrays of radial and poloidal indices of all cells
        - dv, dr, dthe, dl: cell volume and real space cell dimensions
        - Adds target names to the metadata accounting for single or double null

        Notes
        ----------
        - Adds copies of jyseps1_1 that are shortened to j1_1 etc.
          This is potentially annoying.
        - The reason it's useful to have arrays of coordinate indices
          is because Xarray is surprisingly awkward when it comes to
          obtaining this from the coordinates.
        - This method has a hardcoded requirement for providing the grid file.

        Returns
        ----------
        - Dataset with the new geometry
        """

        ds = self.data.squeeze()
        m = ds.metadata

        if m["geometry_extracted"]:
            raise Exception(
                "extract_2d_tokamak_geometry was called twice! Note: this is now done automatically upon loading"
            )

        if "topology" not in m:
            raise Exception(
                "2D Tokamak topology missing from metadata. Please load model with the flag geometry = 'toroidal' and provide grid"
            )

        # TODO: get rid of the below once xBOUT differentiates
        # between USN and LSN
        if "single-null" in m["topology"]:
            if ds["Rxy"][0, m["jyseps1_1"]] < ds["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "lower-single-null"

            if ds["Rxy"][0, m["jyseps1_1"]] > ds["Rxy"][0, m["jyseps2_2"]]:
                m["topology"] = "upper-single-null"

        # Add theta index to coords so that both X and theta can be accessed index-wise
        # It is surprisingly hard to extract the index of coordinates in Xarray...
        ds.coords["theta_idx"] = (["theta"], range(len(ds.coords["theta"])))

        # Extract target names. This is done here and not in load because load is not
        # tokamak specific.
        if "single-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower"]
        elif "double-null" in m["topology"]:
            m["targets"] = ["inner_lower", "outer_lower", "inner_upper", "outer_upper"]

        num_targets = len(m["targets"])

        # nyg, nxg: cell counts which are always with guard cells
        # if they exist, or not if they don't
        if m["keep_xboundaries"] == 0:
            m["nxg"] = m["nx"] - m["MXG"] * 2
            m["MXG"] = 0
        else:
            m["nxg"] = m["nx"]

        if m["keep_yboundaries"] == 0:
            m["nyg"] = m["ny"]
            m["MYG"] = 0
        else:
            m["nyg"] = m["ny"] + m["MYG"] * num_targets

        # Separatrix indices which account for guard cells in the same way as nxg, nyg
        # TODO: switch these over to xBOUT once available
        m["jyseps1_1g"] = m["jyseps1_1"] + m["MYG"]
        m["jyseps1_2g"] = m["jyseps1_2"] + m["MYG"] * (num_targets - 1)
        m["jyseps2_1g"] = m["jyseps2_1"] + m["MYG"]
        m["jyseps2_2g"] = m["jyseps2_2"] + m["MYG"] * (num_targets - 1)
        m["ny_innerg"] = m["ny_inner"] + m["MYG"] * (num_targets - 1)

        # If guard cells have been removed, the separatrix index must be shifted back.
        # This assumes that there are always 2 X guards.
        if m["MXG"] == 0:
            m["ixseps1g"] = m["ixseps1"] - 2
            m["ixseps2g"] = m["ixseps2"] - 2
        else:
            m["ixseps1g"] = m["ixseps1"]
            m["ixseps2g"] = m["ixseps2"]

        # Array of radial (x) indices and of poloidal (y) indices for each cell
        # This is useful because Xarray makes it awkward to extract indices in certain cases
        ds["x_idx"] = (
            ["x", "theta"],
            np.array([np.array(range(m["nxg"]))] * int(m["nyg"])).transpose(),
        )
        ds["y_idx"] = (
            ["x", "theta"],
            np.array([np.array(range(m["nyg"]))] * int(m["nxg"])),
        )

        # Cell volume calculation
        ds["dv"] = (
            ["x", "theta"],
            ds["dx"].data * ds["dy"].data * ds["dz"].data * ds["J"].data,
        )
        ds["dv"].attrs.update({
            "conversion": 1,
            "units": "m3",
            "standard_name": "cell volume",
            "long_name": "Cell volume",
            "source": "xHermes",
        })

        # Cell areas in real space - comes from Jacobian
        # Note: can be calculated from flux space or real space coordinates:
        # dV = (hthe/Bpol) * (R*Bpol*dr) * dy*2pi = hthe * dy * dr * 2pi * R
        ds["dr"] = (["x", "theta"], ds.dx.data / (ds.R.data * ds.Bpxy.data))
        ds["dr"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "radial cell length",
            "long_name": "Length of cell in the radial direction",
            "source": "xHermes",
        })

        ds["hthe"] = (["x", "theta"], ds["J"].data * ds["Bpxy"].data)  # h_theta
        ds["hthe"].attrs.update({
            "conversion": 1,
            "units": "m/radian",
            "standard_name": "h_theta: poloidal arc cell length per radian",
            "long_name": "h_theta: poloidal arc cell length per radian",
            "source": "xHermes",
        })

        ds["dpol"] = (
            ["x", "theta"],
            ds["dy"].data * ds["hthe"].data,
        )  # Poloidal cell length
        ds["dpol"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Poloidal cell length",
            "long_name": "Poloidal cell length",
            "source": "xHermes",
        })

        ds["dtor"] = (
            ["x", "theta"],
            ds["dz"].data * np.sqrt(ds["g_33"].data),
        )  # Toroidal cell length
        ds["dtor"].attrs.update({
            "conversion": 1,
            "units": "m",
            "standard_name": "Toroidal cell length",
            "long_name": "Toroidal cell length",
            "source": "xHermes",
        })

        return ds

    def calculate_radial_E_field(self):
        """Calculates local radial electric field"""
        if "radial_E" not in self.data:
            E_x = -self.data["phi"].bout.ddx() * np.sqrt(self.data['g11']) # need the R B_pol to normalise the gradient to real space. 
            E_x.attrs["standard_name"] = "radial E field"
            E_x.attrs["long_name"] = "radial electric field"
            E_x.attrs["units"] = "V m^-1"
            self.data["radial_E"] = E_x

    def calculate_perpendicular_velocity(self):
        """
        Calcualtes the perpendicular velocity of the particular species, 
        with a diamagnetic component and an ExB component species_list 
        is list of species, ie 'd','e',etc.
        """

        # Get charged species
        all_species = self.data.metadata['species']
        charged_species = []
        for species in all_species:
            if "charge" in self.data.options[species]:
                charged_species.append(species)

        # Get geometric factors    
        g_12 = self.data['g_12']
        g_22 = self.data['g_22']
        g_23 = self.data['g_23']
        g_11 = self.data['g_11']
        g_33 = self.data['g_33']
        g22 = self.data['g22']
        g23 = self.data['g23']
        nu_shift = np.sqrt(g23**2) / g22
        ex_magnitude = np.sqrt(g_11)
        ey_magnitude = np.sqrt(g_22 + 2 * nu_shift * g_23 + nu_shift**2 * g_33)
        ez_magnitude = np.sqrt(g_33)

        # Compute species diamagnetic velocities
        for species in charged_species:

            if "P" + species not in self.data:
                raise Exception("P{} not found in dataset (required to calculate diamagnetic velocities)")
            
            charge_sign = math.copysign(1, self.data.options[species]['charge']) # getting the sign of the charge for the diamagnetic direction
            pressure = self.data['P' + species].bout.to_field_aligned()  # Check we actually need to do this
            density = self.data['N' + species].bout.to_field_aligned()   # Check this is necessary for density too

            # Set direction_y to aligned to make ddy() work
            # TODO: Find out why this is necessary - is the coordinate system as expected in Hermes-3?
            # pressure.attrs["direction_y"] = "Aligned"

            p_ddx = pressure.bout.ddx() 
            p_ddy = pressure.bout.ddy() 
            p_ddz = pressure.bout.ddz() 

            # this is -ve because ExB and diamagnetic need to oppose, and one document says this way, another says the other way, idk what's correct
            V_dia_x = -(charge_sign * (p_ddy * g_23 - p_ddz * g_22) / (density *  1.602e-19 * g_22 )) * ex_magnitude
            V_dia_y = -(charge_sign * (p_ddz * g_12 - p_ddx * g_23) / (density *  1.602e-19 * g_22 )) * ey_magnitude
            V_dia_z = -(charge_sign * (p_ddx * g_22 - p_ddy * g_12) / (density *  1.602e-19 * g_22 )) * ez_magnitude

            sigma_B_pol = 1 # this should be the sigma-b-pol, check what the way to get this is.
    
            V_dia_r = V_dia_x * sigma_B_pol
            V_dia_theta = V_dia_y * np.sqrt(1/(g22 * g_22))
            V_dia_zeta = V_dia_y * (g_23/np.sqrt(g_22 * g_33)) + V_dia_z

            for i, vi in [("x", V_dia_x), 
                          ("y", V_dia_y), 
                          ("z", V_dia_z),
                          ("r", V_dia_r), 
                          ("theta", V_dia_theta), 
                          ("zeta", V_dia_zeta)]:
                vi.attrs['long_name'] = '{} diamagnetic velocity'.format(i)
                vi.attrs['standard_name'] = '{} diamagnetic velocity'.format(i)
                vi.attrs['conversion'] = 1
                vi.attrs['units'] = 'm / s'
                self.data['V_dia_{}_{}'.format(i, species)] = vi

        # Compute ExB velocities
        potential = self.data['phi'].bout.to_field_aligned()   # Check we actually need to do this

        # adding the g11, g22, g33, normalisations for the derivatives in the gradients. pretty sure these are the gij not the g_ij
        # 29/0/2026 - do not need it, check eqn 178 of the BOUT++ docs; these normalisations are absorbed into the g_ij's in the V_ExB expression

        # Set direction_y to aligned to make ddy() work
        # TODO: Find out why this is necessary - is the coordinate system as expected in Hermes-3?
        # potential.attrs["direction_y"] = "Aligned"

        phi_ddx = -potential.bout.ddx() # this is Ex. No need for any conversion
        phi_ddy = -potential.bout.ddy() # this is Ey
        phi_ddz = -potential.bout.ddz() # this is Ez

        # Don't need to convert units because xHermes does it for me
        # -ve in front to be consistent with documentation from the BOUT++ manual : v_ExB = ExB/B**2
        V_ExB_x = ((phi_ddy * g_23 - phi_ddz * g_22) / (g_22)) * ex_magnitude
        V_ExB_y = ((phi_ddz * g_12 - phi_ddx * g_23) / (g_22)) * ey_magnitude
        V_ExB_z = ((phi_ddx * g_22 - phi_ddy * g_12) / (g_22)) * ez_magnitude

        sigma_B_pol = 1 # this should be the sigma-b-pol, check what the way to get this is.
        
        V_ExB_r = V_ExB_x * sigma_B_pol
        V_ExB_theta = V_ExB_y * np.sqrt(1/(g22 * g_22))
        V_ExB_zeta = V_ExB_y * (g_23/np.sqrt(g_22 * g_33)) + V_ExB_z

        for i, vi in [("x", V_ExB_x), 
                      ("y", V_ExB_y), 
                      ("z", V_ExB_z),
                      ("r", V_ExB_r),
                      ("theta", V_ExB_theta), 
                      ("zeta", V_ExB_zeta)]:
            vi.attrs['long_name'] = '{} ExB velocity'.format(i)
            vi.attrs['standard_name'] = '{} ExB velocity'.format(i)
            vi.attrs['conversion'] = 1
            vi.attrs['units'] = 'm / s'
            self.data['V_ExB_{}_{}'.format(i, species)] = vi
                
@register_dataarray_accessor("hermes")
class HermesDataArrayAccessor(BoutDataArrayAccessor):
    """
    Methods on Hermes-3 arrays
    """

    def __init__(self, da):
        super().__init__(da)

    def clear_guards(self):
        """
        Set guard cell values to np.nan
        """

        # Clear radial guards
        xguards = selector_radial(self.data, "xguards")
        ds = self.data.copy()
        ds[{"x": xguards, "theta": slice(None)}] = np.nan

        # Clear target guards if they exist
        if self.data.metadata["MYG"] > 0:
            yguards = selector_poloidal(self.data, "yguards")
            ds[{"x": slice(None), "theta": yguards}] = np.nan

        return ds

    def select_region(
        self, radial_region=None, poloidal_region=None, custom_selection=None
    ):
        """
        Select a radial/poloidal region from the dataarray

        Parameters
        ----------
        poloidal_region : str
            Poloidal region name to select. See xhermes.selectors.get_poloidal_slices.
        radial_region : str
            Radial region name to select. See xhermes.selectors.slice_2d.
        custom_selection : tuple of slices, optional
            Custom selection in the form (slice(x_start, x_end), slice(theta_start, theta_end)).
            If provided, this will override the radial_region and poloidal_region parameters.

        Returns
        -------
        xarray.DataArray
            DataArray with data selected for the specified region.
        """
        return _select_region(
            self.data, radial_region, poloidal_region, custom_selection
        )

    def unnormalise(self):
        """
        In-place modify data, converting to SI units

        Normalisation values set in load.open_hermesdataset
        in attrs['conversion']
        """
        units_type = self.data.attrs.get("units_type", "unknown")

        if units_type == "SI":
            # already un-normalised
            return
        elif ("units" in self.data.attrs) and ("conversion" in self.data.attrs):
            # Normalise using values
            self.data *= self.data.attrs["conversion"]
            self.data.attrs["units_type"] = "SI"
        return self

