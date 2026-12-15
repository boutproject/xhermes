#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# xHermes documentation build configuration file, based on Hermes-3 docs.

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as get_version
import os
from pathlib import Path
import shutil
import sys

# Allow autodoc to import xhermes from the repository root when not installed
sys.path.insert(0, os.path.abspath("../.."))

# -- General configuration ------------------------------------------------

extensions = [
    "sphinx.ext.coverage",
    "sphinx.ext.mathjax",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.todo",
    "myst_nb",
]

# Render example notebooks without executing them until tutorial datasets are hosted
nb_execution_mode = "off"

templates_path = ["_templates"]

master_doc = "index"

# General information about the project.
project = "xHermes"
copyright = "2020-2026, BOUT++ team"
author = "The BOUT++ team and xHermes authors"

try:
    release = get_version("xhermes")
except PackageNotFoundError:
    release = "0.2.0"
version = ".".join(release.split(".")[:2])

language = "en"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

pygments_style = "sphinx"

todo_include_todos = False

primary_domain = "py"
highlight_language = "python"

# Turn on figure numbering
numfig = True

# The default role for text marked up `like this`
default_role = "any"

# Some convenient substitutions:
rst_prolog = """
.. |br| raw:: html

   <br />
"""

# Handle multiple parameters on one line correctly (in Python docs)
napoleon_use_param = False

# -- Options for HTML output ----------------------------------------------

html_theme = "sphinx_book_theme"

html_theme_options = {
    # Expand RHS menu
    "show_toc_level": 2,
    # RHS menu title
    "toc_title": "Contents",
}

html_static_path = ["_static"]

html_css_files = [
    "custom.css",
]

# Prefer svg/gif images to png
from sphinx.builders.html import StandaloneHTMLBuilder

StandaloneHTMLBuilder.supported_image_types = [
    "image/svg+xml",
    "image/gif",
    "image/png",
    "image/jpeg",
]

# -- Options for HTMLHelp output ------------------------------------------

htmlhelp_basename = "xHermesdoc"

# -- Options for LaTeX output ---------------------------------------------

latex_elements = {
    "preamble": r"""
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\makeatletter
\def\UTFviii@defined#1{%
  \ifx#1\relax
      ?%
  \else\expandafter
    #1%
  \fi
}
\makeatother
""",
}

latex_documents = [
    (master_doc, "xhermes.tex", "xHermes Documentation", author, "manual"),
]

# -- Options for manual page output ---------------------------------------

man_pages = [(master_doc, "xhermes", "xHermes Documentation", [author], 1)]

# -- Options for Texinfo output -------------------------------------------

texinfo_documents = [
    (
        master_doc,
        "xhermes",
        "xHermes Documentation",
        author,
        "xHermes",
        "Analyse data from Hermes-3 simulations using xarray.",
        "Miscellaneous",
    ),
]

# -- Copy single-source example notebooks into Sphinx source tree ---------

EXAMPLE_NOTEBOOKS = [
    "1d-postprocessing.ipynb",
]


def _copy_example_notebooks(app) -> None:
    """Copy listed notebooks from repository examples/ into docs/sphinx/tutorials/."""
    srcdir = Path(app.srcdir)
    examples_dir = srcdir.parent.parent / "examples"
    tutorials_dir = srcdir / "tutorials"
    tutorials_dir.mkdir(exist_ok=True)
    for filename in EXAMPLE_NOTEBOOKS:
        src = examples_dir / filename
        dst = tutorials_dir / filename
        shutil.copy2(src, dst)


def setup(app) -> None:
    app.connect("builder-inited", _copy_example_notebooks)
