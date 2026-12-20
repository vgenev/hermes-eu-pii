"""``python -m eu_pii ...`` shim: load this directory as the ``eu_pii`` package and run its CLI.

The repo root IS the Hermes plugin package (Hermes loads ``__init__.py`` with
``submodule_search_locations=[<plugin dir>]``). Python's ``-m eu_pii`` needs an importable
module named ``eu_pii``, so this tiny shim aliases the directory into ``sys.modules``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _alias() -> None:
    if "eu_pii" in sys.modules:
        return
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location(
        "eu_pii", here / "__init__.py", submodule_search_locations=[str(here)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["eu_pii"] = module
    spec.loader.exec_module(module)


if __name__ == "__main__":
    _alias()
    from eu_pii.cli import main

    raise SystemExit(main())
