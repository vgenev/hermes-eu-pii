"""Pytest bootstrap for the eu-pii plugin.

The repo root IS the Hermes plugin package (Hermes loads ``__init__.py`` with
``submodule_search_locations=[<plugin dir>]``). Tests alias that directory into
``sys.modules`` as ``eu_pii`` so modules import each other with relative imports, exactly
like they do inside Hermes:

    from eu_pii import tier1, gate, receipts, onnx_ner, cli, types
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAME = "eu_pii"
DEFAULT_MODEL_DIR = (
    Path.home() / ".hermes" / "plugin-data" / "eu-pii" / "models" / "ce15d8ff8bf2"
)


def _load_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


_load_package()


@pytest.fixture(scope="session")
def model_dir() -> Path:
    """Directory holding the verified ``bardsai-v1`` ONNX artifacts."""
    raw = os.environ.get("EU_PII_MODEL_DIR")
    return Path(raw) if raw else DEFAULT_MODEL_DIR


@pytest.fixture(scope="session")
def has_model(model_dir: Path) -> bool:
    return (model_dir / "model_quantized.onnx").is_file() and (model_dir / "tokenizer.json").is_file()
