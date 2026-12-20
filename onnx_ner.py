"""Tier 2: pinned INT8 ONNX EU PII NER (zero cloud, zero torch/transformers).

Model artifacts and their verified digests: docs/STEP1-VERIFICATION.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .types import DetectedSpan

__all__ = [
    "PinnedModel",
    "PINNED_MODELS",
    "ModelVerificationError",
    "ModelTimeoutError",
    "model_rev",
    "model_dir",
    "verify_model",
    "fetch_model",
    "OnnxNerDetector",
]


@dataclass(frozen=True)
class PinnedModel:
    """One verified Hugging Face revision (only the 4 files the runtime needs)."""

    name: str
    repo_id: str
    revision: str
    files: Mapping[str, tuple[str, int]]  # path -> (sha256, size_bytes)
    labels: int
    model_type: str


# Pinned presets — digests measured on 2026-12-20 (docs/STEP1-VERIFICATION.md).
PINNED_MODELS: dict[str, PinnedModel] = {
    "bardsai-v1": PinnedModel(
        name="bardsai-v1",
        repo_id="bardsai/eu-pii-anonimization-multilang",
        revision="ce15d8ff8bf2161ab0c04f3346ff951f5dae72d4",
        files={
            "config.json": (
                "33424b38df39e6df478e73b5fee6790367a8fffb45befb911b8d83d49793b3dd", 4979,
            ),
            "tokenizer_config.json": (
                "c019e3e4f7f901adf680dde303c7d964de86675a13e089bcc0f614d3fce75333", 314,
            ),
            "tokenizer.json": (
                "2464f9721707cb3d5edcf9a3d73454b13e8a7b3bb8fdba94b3de3d843f30e946", 16781584,
            ),
            "onnx/model_quantized.onnx": (
                "8c9f555c743ed14eb7e505ff9d9c7785775a1671fd14031af33f424de8bd0e7b", 278736360,
            ),
        },
        labels=69,
        model_type="xlm-roberta",
    ),
    "bardsai-v3": PinnedModel(
        name="bardsai-v3",
        repo_id="bardsai/eu-pii-anonimization-multilang-v3",
        revision="091984b5fbce4c161abc4776ed0f4e3206e1b374",
        files={
            "config.json": (
                "9f34718817db63125b1dcd85b0b6923381ea7c443802675e81dd163d1f12b06c", 6415,
            ),
            "tokenizer_config.json": (
                "02055b886266b1a475bc324da83e273fe96e4974002f9d970f26e94aa73e5885", 573,
            ),
            "tokenizer.json": (
                "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f", 34363188,
            ),
            "onnx/model_quantized.onnx": (
                "762c851fd948915cc40c5b226f0c8d19dd3a48064a171368fbc56ba97a8d1ce5", 308593401,
            ),
        },
        labels=75,
        model_type="modernbert",
    ),
}

DEFAULT_PRESET = "bardsai-v1"


class ModelVerificationError(RuntimeError):
    """A pinned model file is missing, truncated, or has the wrong sha256.

    ``reason`` is ``"missing"`` (no model dir / file absent) or ``"checksum"``
    (size or digest mismatch); the gate maps it to
    ``eu_pii.model_missing.fail_closed`` / ``eu_pii.model_checksum_mismatch.fail_closed``.
    """

    def __init__(self, message: str, *, reason: str = "missing") -> None:
        super().__init__(message)
        self.reason = reason if reason in {"missing", "checksum"} else "missing"


class ModelTimeoutError(TimeoutError):
    """The NER scan exceeded its wall-clock budget (``timeout_ms``)."""


def model_rev(preset: str = DEFAULT_PRESET) -> str:
    """Receipt ``model_rev`` string: ``<repo_id>@<revision[:12]>``."""
    raise NotImplementedError


def model_dir(preset: str = DEFAULT_PRESET, *, base: Path | str | None = None) -> Path:
    """Directory that holds (or will hold) one pinned model's four files.

    ``base`` resolution order:
      1. the ``base`` argument
      2. the ``$EU_PII_MODEL_BASE`` environment variable
      3. ``<plugin data dir>/models`` where <plugin data dir> is
         ``plugins.plugin_storage.plugin_data_dir("eu-pii")`` when importable, else
         ``$HERMES_HOME/plugin-data/eu-pii`` (HERMES_HOME defaults to ``~/.hermes``)

    The returned path is ``<base>/<revision[:12]>``.
    """
    raise NotImplementedError


def verify_model(preset: str = DEFAULT_PRESET, *, base: Path | str | None = None) -> dict[str, Any]:
    """Verify the four pinned files on disk (existence, exact size, sha256).

    Never raises for a missing or corrupt model. Returns::

        {"ok": bool, "preset": str, "dir": str, "revision": str,
         "files": {path: {"ok": bool, "size": int, "sha256": str, "error": str | None}},
         "errors": [str, ...]}
    """
    raise NotImplementedError


def fetch_model(
    preset: str = DEFAULT_PRESET,
    *,
    base: Path | str | None = None,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Download the four pinned files over stdlib ``urllib.request``, verify, atomically rename.

    * URL: ``https://huggingface.co/<repo_id>/resolve/<revision>/<path>``
    * a file that already verifies is skipped unless ``force=True``
    * each download goes to ``<file>.part``; exact byte size + sha256 are checked before
      ``os.replace`` onto the final name
    * writes ``manifest.verified.json`` next to the model files
    * raises :class:`ModelVerificationError` on any size/sha256 mismatch
    * returns the model directory
    """
    raise NotImplementedError


class OnnxNerDetector:
    """Lazily loaded, thread-safe INT8 ONNX NER detector.

    * ``__init__`` only stores configuration; the ``onnxruntime.InferenceSession`` is built on
      the first :meth:`warm` / :meth:`detect` call behind a ``threading.Lock`` (one session
      per process; ``session.run()`` is thread-safe and lock-free).
    * :meth:`detect` returns Tier-2 :class:`~eu_pii.types.DetectedSpan` items with character
      offsets into the exact ``str`` that was passed in. Confidence thresholds are the gate's
      job, not the detector's.
    * Tokenisation: ``tokenizers.Tokenizer`` with truncation / ``max_tokens`` and ``stride``
      overflow windows; probabilities are pooled across overlapping windows per class.
    * Raises :class:`ModelVerificationError` when the model dir is missing or corrupt,
      :class:`ModelTimeoutError` when ``timeout_ms`` is exceeded, and lets unexpected
      runtime errors propagate — the gate maps all of them to a fail-closed decision.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        timeout_ms: int = 1500,
        max_tokens: int = 512,
        stride: int = 128,
        batch_size: int = 8,
        preset: str = DEFAULT_PRESET,
    ) -> None:
        raise NotImplementedError

    @property
    def model_rev(self) -> str:
        raise NotImplementedError

    def warm(self) -> "OnnxNerDetector":
        """Load (and verify) the ONNX session; returns ``self`` for chaining."""
        raise NotImplementedError

    def detect(self, text: str) -> list[DetectedSpan]:
        """Return every Tier-2 entity span detected in ``text`` (may be empty)."""
        raise NotImplementedError
