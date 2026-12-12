"""NeDO native inference nodes for ComfyUI."""

import importlib.util
from pathlib import Path
import sys


# ComfyUI can use an absolute Windows path as a custom node package name.
# Warp includes module names in its JIT cache filenames, so load the vendored
# package under a stable Python name before its kernels are registered.
_name = "_comfyui_nedo_vendor"
_package = Path(__file__).resolve().parent / "nedo"
if not _package.is_dir():
    _package = _package.parent.parent / "nedo"
_current = sys.modules.get(_name)
if _current is None:
    _spec = importlib.util.spec_from_file_location(
        _name, _package / "__init__.py", submodule_search_locations=[str(_package)],
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    try:
        _spec.loader.exec_module(_module)
    except Exception:
        sys.modules.pop(_name, None)
        raise
elif Path(_current.__file__).resolve().parent != _package:
    raise RuntimeError("Install one copy of ComfyUI-NeDO per ComfyUI instance")

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
