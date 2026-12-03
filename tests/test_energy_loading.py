"""Offline metadata and unit regressions for energy analysis."""

import numpy as np
import xarray as xr
from boutdata.data import BoutOptions
from numpy.testing import assert_allclose

from xhermes.load import open, open_hermesdataset, species_metadata


def test_species_without_ion_pressures_and_with_arbitrary_names():
    options = BoutOptions()
    options["hermes:components"] = "e, impurity, atom, evolve_vorticity_ion_energy"
    for name, charge in (("e", -1), ("impurity", 2), ("atom", 0)):
        options.getSection(name)
        options[name]["AA"] = 1
        options[name]["charge"] = str(charge)
    ds = xr.Dataset(
        {"Pe": ("t", [1]), "Nimpurity": ("t", [0.5])}, attrs={"options": options}
    )
    metadata = species_metadata(ds)
    assert metadata["species"] == ["e", "impurity", "atom"]
    assert metadata["ion_species"] == ["impurity"]
    assert metadata["neutral_species"] == ["atom"]


def test_legacy_pressure_species():
    ds = xr.Dataset({"Pe": ("t", [1]), "Pd+": ("t", [1])})
    assert species_metadata(ds)["ion_species"] == ["d+"]


def test_loader_magnetic_field_conversion_and_singleton_fields(monkeypatch):
    ds = xr.Dataset(
        {
            "Bxy": (("x", "y"), np.ones((4, 1))),
            "Pe": (("t", "x", "y", "z"), np.ones((2, 4, 1, 1))),
        },
        coords={
            "t": [0.0, 1.0],
            "z": [0],
            "dx": (("x", "y"), np.ones((4, 1))),
            "dy": (("x", "y"), np.ones((4, 1))),
            "dz": (("x", "y"), np.ones((4, 1))),
        },
        attrs={
            "options": None,
            "geometry": "",
            "metadata": {
                "Cs0": 3.0,
                "Omega_ci": 5.0,
                "rho_s0": 0.2,
                "Nnorm": 10.0,
                "Tnorm": 2.0,
                "Bnorm": 7.0,
            },
        },
    )
    monkeypatch.setattr(
        "xhermes.load.open_boutdataset", lambda **kwargs: ds.copy(deep=True)
    )
    normalised = open_hermesdataset(unnormalise=False)
    physical = open_hermesdataset(unnormalise=True)
    assert normalised.Bxy.attrs["units_type"] == "hermes"
    assert_allclose(physical.Bxy, 7 * normalised.Bxy)
    assert_allclose(physical.t, normalised.t / 5)
    assert_allclose(physical.dy, normalised.dy)
    assert physical.Bxy.attrs["units_type"] == "SI"
    assert physical.dx.attrs["conversion"] == normalised.dx.attrs["conversion"]


def test_open_input_fallback_and_override(monkeypatch, tmp_path):
    monkeypatch.setattr("xhermes.load.open_hermesdataset", lambda **kwargs: kwargs)
    (tmp_path / "BOUT.inp").touch()
    assert open(tmp_path)["inputfilepath"] == str(tmp_path / "BOUT.inp")
    (tmp_path / "BOUT.settings").touch()
    assert open(tmp_path)["inputfilepath"] == str(tmp_path / "BOUT.settings")
    assert (
        open(tmp_path, inputfilepath="explicit.inp")["inputfilepath"] == "explicit.inp"
    )
