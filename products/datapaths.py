"""Single source of truth for the project data directory (WP7).

Before WP7 every product module hard-coded ``Path(__file__).parents[2] /
"data"``.  That works from a source checkout but breaks after
``pip install telescope-engineering``: the data files live in the installed
distribution, not next to a repository checkout.

:func:`data_root` resolves the data directory once for the whole package, in
this order:

1. ``TEL_DATA_DIR`` environment variable -- an external data tree.  Use this
   for the *large* assets that are deliberately **not** shipped in the wheel
   (``data/fea_cases`` 11 MB Abaqus CSV exports, ``data/psf`` 5 MB NPY
   stacks), e.g. ``TEL_DATA_DIR=/srv/tel-data`` pointing at a checkout's
   ``data/`` directory;
2. the packaged data directory shipped inside the install (``<install root>/
   data``; identical to the repository ``data/`` directory when running from a
   source checkout).  ``pyproject.toml`` lists ``data`` in
   ``[tool.setuptools] packages`` and the small, versioned, label-bearing
   files (``data/zemax/*.json|csv`` + ``data/fea_cases/manifest.json``) in
   ``[tool.setuptools.package-data]``;
3. the legacy repository-root ``ROOT/data`` fallback (same directory as (2)
   in the source layout; kept explicit so the historical behaviour and error
   messages stay identical).

Writes are *not* routed through :func:`data_root` blindly: callers that write
(``sensitivity/generate_cases.py``, ``jobs/store.py``) keep using the
repository root, or the ``TEL_DATA_DIR`` tree when the operator explicitly
points the package at a writable external data directory.  Read-only callers
use :func:`data_path`.
"""
from __future__ import annotations

import os
from pathlib import Path

#: Environment variable that overrides the data directory.
ENV_VAR = "TEL_DATA_DIR"

#: Repository root from a source checkout, install root after ``pip install``
#: (``products/datapaths.py`` -> ``products`` -> root).
_INSTALL_ROOT = Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    """Directory that contains the Python packages (repo or install root)."""
    return _INSTALL_ROOT


def _env_data_dir() -> Path | None:
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def data_root() -> Path:
    """Return the data directory for reads (see the module docstring)."""
    env = _env_data_dir()
    if env is not None:
        return env
    packaged = _INSTALL_ROOT / "data"
    if packaged.is_dir():
        return packaged
    # Legacy source layout fallback: ROOT/"data" is the same path as
    # ``packaged`` here (products/ is one level below ROOT); returning it
    # keeps the "missing data" error messages pointed at the expected place.
    return _INSTALL_ROOT / "data"


def data_path(*parts: str) -> Path:
    """``data_root() / parts`` -- read-only convenience helper."""
    return data_root().joinpath(*parts)


def write_data_root() -> Path:
    """Root for files the project writes under ``data/``.

    ``TEL_DATA_DIR`` wins (an external, explicitly provided data tree); the
    repository/install root is the fallback so a source checkout keeps writing
    ``ROOT/data`` exactly as before.
    """
    env = _env_data_dir()
    if env is not None:
        return env
    return _INSTALL_ROOT / "data"
