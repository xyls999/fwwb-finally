"""Test bootstrap for running the agent package directly from the repository."""

from __future__ import annotations

import sys
import types
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))


# The contest image provides this package.  Local unit tests exercise model and
# storage code without booting the platform, so install a deliberately tiny
# compatibility stub only when the real package is unavailable.
try:
    from common_python.utils.common_func import create_cls as _platform_create_cls  # noqa: F401
except ModuleNotFoundError:
    common_python = types.ModuleType("common_python")
    common_utils = types.ModuleType("common_python.utils")
    common_func = types.ModuleType("common_python.utils.common_func")

    def create_cls(name, **defaults):
        def __init__(self, **values):
            for key, default in defaults.items():
                setattr(self, key, values.get(key, default))

        return type(name, (), {"__init__": __init__})

    common_func.create_cls = create_cls
    common_func.Frame = object
    sys.modules["common_python"] = common_python
    sys.modules["common_python.utils"] = common_utils
    sys.modules["common_python.utils.common_func"] = common_func

