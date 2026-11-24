# xHermes

## Particle and power balances (`total-energy` branch)

```python
import xhermes

ds = xhermes.open("data", keep_xboundaries=False, keep_yboundaries=False)
contents = ds.hermes.inventory()  # joules and ion particle counts
power = ds.hermes.balance("energy")
particles = ds.hermes.balance("particles_d+")
print(xhermes.table(power))
xhermes.plot_balance(power).savefig("power.pdf")
```

These routines use xBOUT's spatial midpoint integration and the saved total ion
reservoir, including all ion kinetic energy. They add electron thermal and
parallel kinetic energy. No finite-volume stencil or potential solve is
reproduced in Python. MZ=1 and MZ>1 use the actual simulated toroidal extent;
multiply contents and rates by `zperiod` to report a full torus.

Hermes' `balance_*` outputs contain MPI-reduced scalar integrals of the
production equation terms. Flux fields remain optional. Target flows come
from the production parallel fluxes; additional sheath heat, drift transport
and both species' electrical-power transport are accounted for separately.
Four Y target channels are supported, with only present boundaries reported.
`sheath_output` sums these channels, including ion/electron parallel electrical
power; `sheath_electric_*` shows the electrical part of each target's total when
the dump provides it. `remaining_output` is the remaining transport integral,
including `out_electric_perpendicular` and any volume defects in the transport
operators. Electrical subtotals are already included in `out_electric`.
`radial_polarisation_inner` and `radial_polarisation_outer` are the signed
powers through the physical X boundaries; positive means outward. These are
saved as scalars regardless of diagnostics. Older diagnosed dumps can use
their saved production current faces and energy weights when X guards are
retained; otherwise the two powers are NaN.
The energy reservoir includes Eion, Pe and evolved electron parallel momentum;
closures without the electron momentum-work outputs report incomplete coverage.

The returned dataset has content, input, outward transport, bulk terms, rate
and residuals. The energy table starts with `input_power`, `output_power`,
`content_rate` and `power_imbalance = input_power - output_power - content_rate`.
These are the dataset's `input`, `output`, `rate` and `boundary_residual`; the
latter excludes bulk work so conservation defects remain visible. Next come
`input_ion` (external heating) and `input_electron` (1.5 times the pressure
source), radial and sheath powers, other transport, and the bulk breakdown.
Redundant RHS rows are omitted when saved RHS integrals supply the content rate.
`boundary_residual = input - output - rate` tests a balance
using transport alone. `residual` also includes the net bulk equation terms,
which can contain source conversions, internal work or discrete conservation
defects. A small ledger residual does not establish physical conservation when
`bulk` is nonzero. Component transport integrals are also included in the table.
The `bulk_*` entries sum to `bulk`. Transport reclassification adds back losses
already contained in species sources or kinetic work and listed under output,
so they are counted once. The numerical-heating entry is the applied electron
parallel correction. With diagnostics, `electron_numerical_heat_available`
also shows the calculated correction, including sheath momentum-flux terms,
even when heating is disabled. This signed correction can be negative.
Diagnosed outputs also give `parallel_electric_mismatch` and
`diamagnetic_electric_mismatch`: the sums of electrical work and its reported
transport, which should cancel in a compatible discretisation. These can
contain boundary product-rule differences and are not necessarily volume
energy leaks. `polarisation_electron_density_work` is the electron kinetic
term inherited from the polarisation contribution to the ion density rate.
These diagnostic subsets are already included in `bulk`.
The electron parallel electrical output uses the cross-product sheath flux
implied by the existing centred force/current operators. This corrects the
boundary accounting without changing the equations; it is distinct from the
product of midpoint potential and midpoint current. Older dumps retain their
original electrical-power accounting.

`derivative="auto"` uses saved RHS integrals when diagnostics provide every
required reservoir; otherwise it differences the content history. Select
`"rhs"` or `"difference"` explicitly to compare the two. Old files retain
inventories and saved source inputs, but missing flux coverage is flagged and
unknown powers/residuals are NaN. Load with `keep_yboundaries=False` and SI
conversion enabled. The analysis routines never launch simulations.
One output record is sufficient for a saved-RHS balance; differencing requires
at least two records.

xHermes is a post-processing package for Hermes-3 in 1D, 2D and 3D which provides automatic conversion to SI units and many useful plotting routines.

xHermes a wrapper around [xBOUT](https://github.com/boutproject/xBOUT) to provide [Hermes-3](https://github.com/bendudson/hermes-3) specific 
features. At the moment, xHermes is used for loading in the Hermes-3 results, performing SI unit conversion and calculating some geometry terms.
You may still want to use xBOUT, in particular if you are running 2D and 3D cases and want plotting routines for those.

There is also a collection of Mike Kryjak's personal post-processing scripts [sdtools](https://github.com/mikekryjak/sdtools/tree/main/hermes3) which have extensive additional functionality for 1D and 2D postprocessing.
These scripts are not officially supported, but feel free to take a look.
It is intended for all those additional features to be merged into xHermes over time.

Both xBOUT and xHermes use [Xarray](https://docs.xarray.dev/en/stable/) which provides a scalable and powerful framework
for dealing with large amounts of data while preserving dimensional 
consistency. If you have ever used [Pandas](https://pandas.pydata.org/), you will find Xarray very familiar, as it is effectively Pandas in more dimensions.

While Xarray is based on Numpy arrays under the hood and the data 
can be accessed in this way, Xarray's main benefit comes in its
powerful abilities to select, filter and operate on data. The 
syntax is similar to Pandas and the basics are explained in 
Xarray's excellent documentation.
If you are new to Xarray, it may be useful to start with reviewing the [selection syntax](https://docs.xarray.dev/en/stable/user-guide/indexing.html).

## Installation 

Hermes-3 is pip installable. In the terminal with your Python environment enabled, run:

    pip install xhermes

However, you may not be able to get the latest version this way. For now, it is highly recommended you do an editable install instead:

    git clone https://github.com/boutproject/xhermes
    cd xhermes
    pip install -e .

In this way, pip will install the Python package from the xHermes folder you cloned. If you use git to checkout branches or modify the contents in any way, it will be automatically work.

## Loading simulations

The data from a Hermes-3 run can be loaded with just

    import xhermes
    ds = xhermes.open(hermes_simulation_path)

where the `hermes_simulation_path` directory is assumed to contain the `BOUT.dmp.*.nc`
files and a `BOUT.settings` file. `open` returns an instance of an
`xarray.Dataset` which contains BOUT- and Hermes-specific information
in the `attrs`, so represents a general structure for storing all of
the output of a simulation, including data, input options and (soon)
grid data.

When working with 2D or 3D simulations of tokamaks, it can be useful to 
load the grid along with the simulation file and pass the "toroidal" flag to xBOUT:

    import xhermes
    ds = xhermes.open(hermes_simulation_path, gridfilepath = grid_file_path, geometry = "toroidal")

This loads the metric tensor and grid corner coordinates from the grid which
enables geometrical operations, polygonal plotting routines and additional metadata on topology.

## Working with the data

### Normalisation and geometry extraction

All variables within Hermes-3 are normalised. The normalisation factors, the units and variable names 
are provided in the Hermes-3 output for most variables. 
This information can be accessed for each variable DataArray:

    ds["Pe"].attrs

xHermes automatically applies the unnormalisation when the simulation is loaded in.

When working with 1D and 2D tokamak simulations, it can be useful to extract 
cell lengths, volumes and cross-sectional areas as well as some additional metadata from the model:

    ds = ds.hermes.extract_1D_tokamak_geometry()

or

    ds = ds.hermes.extract_2D_tokamak_geometry()

### The Dataset

The Dataset `ds` contains useful objects:
- A DataArray for each variable: `ds.data_vars` shows a list. `ds["Pe"]` returns the Pe DataArray.
- A DataArray for each coordinate: `ds.coords` shows a list. `ds["t"]` or `ds.coords["t"]` returns the t DataArray.
- A summary of dimensions in the model: `ds.dims`
- Model metadata: `ds.metadata`
- Model input settings: `ds.options`

### The DataArray

The DataArray (e.g. `ds["Pe"]`) contains the array with the variable data, its dimensionality and
attributes as well as metadata and options inherited from the parent dataset.

A visual summary of the DataArray contents and size can be obtained by simply:

    ds["Pe"]

Note that this may be slow due to the Xarray overhead. To access the underlying data as a Numpy array, one can use:

    ds["Pe"].values

or

    ds["Pe"].data

### Plotting
Xarray contains a lot of built-in plotting routines which can be used to prepare [excellent 1D and 2D plots](https://docs.xarray.dev/en/stable/user-guide/plotting.html).
Unfortunately, it is unable to deal with 2D plots in tokamak geometry.
Routines to plot those are available in xBOUT which has some excellent [example notebooks](https://github.com/boutproject/xBOUT-examples).



