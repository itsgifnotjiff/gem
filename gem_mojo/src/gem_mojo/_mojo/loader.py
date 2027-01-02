"""Load precompiled `gem_mojo_kernels.so` or JIT-compile via `mojo.importer`.

Mirrors the loader pattern in external/aether and external/genphysx.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Optional

_CACHED_MOD: Optional[Any] = None
_CHECKED: bool = False


def get_kernels() -> Any:
    """Return the loaded `gem_mojo_kernels` Mojo extension module."""
    global _CACHED_MOD, _CHECKED
    if _CHECKED:
        if _CACHED_MOD is None:
            raise ImportError(
                "gem_mojo_kernels Mojo extension is unavailable. "
                "Run `pixi run build-mojo-ext` on Linux HPC (with Modular MAX/Mojo)."
            )
        return _CACHED_MOD

    _CHECKED = True
    src_root = str(Path(__file__).resolve().parents[2])
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    # 1. Try precompiled shared library (gem_mojo_kernels.so)
    # Guard against Python importing the `src/gem_mojo_kernels/` source dir
    # as an empty PEP 420 namespace package when no compiled .so exists.
    try:
        mod = importlib.import_module("gem_mojo_kernels")
        if hasattr(mod, "build_vertical_grid_fislp"):
            _CACHED_MOD = mod
            return _CACHED_MOD
        sys.modules.pop("gem_mojo_kernels", None)
    except Exception:
        sys.modules.pop("gem_mojo_kernels", None)

    # 2. Fallback to mojo.importer JIT in editable dev checkouts
    try:
        import mojo.importer  # type: ignore[import-not-found]  # noqa: F401

        mod = importlib.import_module("gem_mojo_kernels")
        if hasattr(mod, "build_vertical_grid_fislp"):
            _CACHED_MOD = mod
            return _CACHED_MOD
        sys.modules.pop("gem_mojo_kernels", None)
        raise ImportError("gem_mojo_kernels resolved to empty namespace package")
    except Exception as exc:
        _CACHED_MOD = None
        raise ImportError(
            "Failed to load `gem_mojo_kernels` via prebuilt .so or `mojo.importer`. "
            "Ensure Modular MAX/Mojo >=26.7 is active (`pixi install && pixi run build-mojo-ext`)."
        ) from exc


def mojo_available() -> bool:
    try:
        get_kernels()
        return True
    except ImportError:
        return False
