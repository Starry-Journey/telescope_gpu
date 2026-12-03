"""Thin entrypoint.

--worker dispatches to desktop.worker without importing PySide6.
--smoke-test runs a headless products smoke test (no Qt / display needed).
Otherwise imports desktop.gui and starts the Qt window.

WP7: this module is also the console-script target (``telescope-gui`` in
pyproject.toml).  With only the core dependencies installed (no ``[gui]``
extra) PySide6 is missing; instead of a bare ImportError traceback the
entrypoint prints the exact pip command that adds the Qt extra.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_QT_MISSING_HINT = (
    "ERROR: PySide6 (Qt) is not installed, so the desktop GUI cannot start.\n"
    "Install the GUI extra and retry:\n"
    "    pip install 'telescope-engineering[gui]'\n"
    "The pure-compute products still work without the GUI; headless smoke:\n"
    "    telescope-gui --smoke-test"
)


def _qt_missing(exc: BaseException) -> bool:
    name = getattr(exc, "name", "") or ""
    return (name == "PySide6" or name.startswith("PySide6.")
            or "PySide6" in str(exc))


def _import_gui():
    """Import desktop.gui, or print the install hint and return None."""
    try:
        import desktop.gui
    except ImportError as exc:
        if _qt_missing(exc):
            print(_QT_MISSING_HINT, file=sys.stderr)
            return None
        raise
    return desktop.gui


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--worker", default="")
    ap.add_argument("--job", default="")
    ap.add_argument("--result", default="")
    args = ap.parse_args()
    if args.worker:
        from desktop.worker import run_worker
        try:
            run_worker(args.worker, args.job or None, args.result or None)
        except Exception as e:
            if args.result:
                Path(args.result).write_text(
                    json.dumps({"error": str(e) + "\n" + traceback.format_exc()}),
                    encoding="utf-8")
            raise
        return 0
    if args.self_test:
        if _import_gui() is None:
            return 1
        print("Qt frontend imports OK")
        return 0
    if args.smoke_test:
        # Headless: products + numpy only, deliberately no Qt import, so
        # `pip install .` (no [gui] extra) can still prove the core works.
        import numpy as np

        from products.ccd.service import run_ccd_pipeline
        r = run_ccd_pipeline(0.3, 0.1, -0.05, 2.0, 8, [-1, 0, 1])
        print("smoke frames", len(r["psf"]), "shape", np.asarray(r["psf"]).shape)
        return 0
    gui = _import_gui()
    if gui is None:
        return 1
    gui.run_gui(t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
