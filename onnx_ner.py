"""Tier 2: pinned INT8 ONNX EU PII NER (zero cloud, zero torch/transformers).

Model artifacts and their verified digests: docs/STEP1-VERIFICATION.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .vocab import DetectedSpan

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

# Hugging Face stores the graph at ``onnx/model_quantized.onnx``. The runtime cache
# (and ``tests/conftest.py``) keeps the four files flat, so ``model_quantized.onnx``
# sits next to ``tokenizer.json``. Verification accepts either layout.
_CHUNK = 1024 * 1024  # 1 MiB streaming hash / download
# Design §3.2: a word is a maximal run outside this delimiter set. Punctuation
# that used to sit in the same whitespace-delimited group (JSON quotes, CSV
# commas, markdown ``*``) is not part of the word, so an ``O`` token there
# cannot outvote the entity.
_WORD_RE = re.compile(r"[^\s,;|\"<>()\[\]{}*^]+")
# Edge punctuation trimmed from both ends of a word (design §3.2), plus the
# markdown / apostrophe / closing-quote / bracket marks that otherwise stick
# to a span. The Metaspace mark itself is not part of the Python string;
# leading/trailing whitespace is trimmed separately so a span never eats the
# separating space.
_EDGE_PUNCT = frozenset("\u00ab\u00bb\u201e\u201c\u201d\"'().,;:!?[]{}<>*")
# Merge the next word only when it begins with an I- tag: P(B-) below this.
_I_TAG_B_MAX = 0.5
# Right-pad id for a real mini-batch. XLM-RoBERTa's <pad> is 1; the matching
# attention mask stays 0 so those positions never enter pooling.
_PAD_TOKEN_ID = 1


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


def _pinned(preset: str) -> PinnedModel:
    try:
        return PINNED_MODELS[preset]
    except KeyError:
        known = ", ".join(sorted(PINNED_MODELS))
        raise KeyError(f"unknown preset {preset!r}; known: {known}") from None


def _revision_tag(pinned: PinnedModel) -> str:
    return f"{pinned.repo_id}@{pinned.revision[:12]}"


def _plugin_data_dir() -> Path:
    try:
        from plugins.plugin_storage import plugin_data_dir
    except ImportError:
        hermes_home = os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
        return Path(hermes_home) / "plugin-data" / "eu-pii"
    return Path(plugin_data_dir("eu-pii"))


def _resolve_base(base: Path | str | None) -> Path:
    if base is not None:
        return Path(base)
    env = os.environ.get("EU_PII_MODEL_BASE")
    if env:
        return Path(env)
    return _plugin_data_dir() / "models"


def _candidate_paths(root: Path, rel: str) -> list[Path]:
    primary = root / rel
    flat = root / Path(rel).name
    if flat == primary:
        return [primary]
    return [primary, flat]


def _matching_file(root: Path, rel: str, expect_sha: str, expect_size: int) -> Path | None:
    for cand in _candidate_paths(root, rel):
        if not cand.is_file():
            continue
        size, digest = _hash_file(cand)
        if size == expect_size and digest == expect_sha:
            return cand
    return None


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return str(left) == str(right)


def _verify_root(root: Path, pinned: PinnedModel) -> dict[str, Any]:
    """Hash the four pinned files. Never raises for a missing or corrupt model."""
    files: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for rel, (expect_sha, expect_size) in pinned.files.items():
        found: Path | None = None
        for cand in _candidate_paths(root, rel):
            if cand.is_file():
                found = cand
                break
        if found is None:
            expected = root / Path(rel).name
            error = f"missing {expected}"
            files[rel] = {"ok": False, "size": 0, "sha256": "", "error": error}
            errors.append(error)
            continue
        try:
            size, digest = _hash_file(found)
        except OSError as exc:
            error = f"checksum unreadable {found}: {exc}"
            files[rel] = {"ok": False, "size": 0, "sha256": "", "error": error}
            errors.append(error)
            continue
        if size != expect_size or digest != expect_sha:
            error = (
                f"checksum mismatch for {found}: size {size} != {expect_size}, "
                f"sha256 {digest} != {expect_sha}"
            )
            files[rel] = {"ok": False, "size": size, "sha256": digest, "error": error}
            errors.append(error)
            continue
        files[rel] = {"ok": True, "size": size, "sha256": digest, "error": None}
    return {
        "ok": not errors,
        "preset": pinned.name,
        "dir": str(root),
        "revision": pinned.revision,
        "files": files,
        "errors": errors,
    }


def _raise_verification(report: dict[str, Any]) -> None:
    missing = [err for err in report["errors"] if err.startswith("missing")]
    reason = "missing" if missing else "checksum"
    detail = "; ".join(report["errors"]) or "model verification failed"
    raise ModelVerificationError(f"{detail} ({report['dir']})", reason=reason)


def _write_manifest(root: Path, pinned: PinnedModel) -> None:
    payload = {
        "preset": pinned.name,
        "repo_id": pinned.repo_id,
        "revision": pinned.revision,
        "model_rev": _revision_tag(pinned),
        "files": {
            rel: {"sha256": sha, "size": size} for rel, (sha, size) in pinned.files.items()
        },
    }
    target = root / "manifest.verified.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "eu-pii/0.1 (fetch-model)"})
    with urllib.request.urlopen(request, timeout=30) as response, dest.open("wb") as handle:
        while True:
            chunk = response.read(_CHUNK)
            if not chunk:
                break
            handle.write(chunk)


def _download_target(root: Path, rel: str) -> Path:
    primary = root / rel
    flat = root / Path(rel).name
    if primary.exists():
        return primary
    if flat.exists():
        return flat
    return flat


@dataclass
class _Word:
    start: int
    end: int
    entity_class: str
    vectors: list[Any]
    begin_b: float


def _trim_ws(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _trim_edges(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and (text[start].isspace() or text[start] in _EDGE_PUNCT):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in _EDGE_PUNCT):
        end -= 1
    return start, end


def _is_punct_char(ch: str) -> bool:
    """True for delimiter/edge marks and Unicode punctuation (not letters or digits)."""
    if ch.isspace() or ch in _EDGE_PUNCT:
        return True
    return unicodedata.category(ch).startswith("P")


def _content_chars(text: str, start: int, end: int) -> int:
    return sum(1 for ch in text[start:end] if not _is_punct_char(ch))


def _overlap_content(text: str, left: int, right: int, start: int, end: int) -> int:
    lo = left if left > start else start
    hi = right if right < end else end
    if lo >= hi:
        return 0
    return _content_chars(text, lo, hi)


def _word_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _WORD_RE.finditer(text):
        start, end = _trim_edges(text, match.start(), match.end())
        if start < end:
            spans.append((start, end))
    return spans


class _LabelTable:
    """Pooled B-/I- columns. ``B-PERSON_ALIAS`` and ``B-CONTACT_HANDLE`` have no I- label."""

    def __init__(self, id2label: Mapping[int, str]) -> None:
        o_index: int | None = None
        members: dict[str, list[int]] = {}
        order: list[str] = []
        b_of: dict[str, int] = {}
        for idx in sorted(id2label):
            label = id2label[idx]
            if label == "O":
                o_index = idx
                continue
            name = label[2:] if label.startswith(("B-", "I-")) else label
            if name not in members:
                members[name] = []
                order.append(name)
            members[name].append(idx)
            if label.startswith("B-"):
                b_of[name] = idx
        if o_index is None:
            raise RuntimeError("config.json id2label has no O label")
        self.o_index = o_index
        self.classes = order
        self._columns = [members[name] for name in order]
        self._b_index = [b_of.get(name) for name in order]
        self.n_labels = (max(id2label) + 1) if id2label else 0

    def pool(self, label_probs: Any) -> Any:
        import numpy as np

        n_tokens = label_probs.shape[0]
        out = np.empty((n_tokens, 1 + len(self._columns)), dtype=np.float64)
        out[:, 0] = label_probs[:, self.o_index]
        for col, idxs in enumerate(self._columns, start=1):
            out[:, col] = label_probs[:, idxs].sum(axis=1)
        return out

    def begin_probs(self, label_probs: Any) -> Any:
        """Per-token ``P(B-class)``. A class with no B- label (none today) stays 0."""
        import numpy as np

        out = np.zeros((label_probs.shape[0], len(self._b_index)), dtype=np.float64)
        for col, idx in enumerate(self._b_index):
            if idx is not None:
                out[:, col] = label_probs[:, idx]
        return out


def _softmax(logits: Any) -> Any:
    import numpy as np

    shifted = logits.astype(np.float64, copy=False)
    shifted = shifted - shifted.max(axis=-1, keepdims=True)
    np.exp(shifted, out=shifted)
    shifted /= shifted.sum(axis=-1, keepdims=True)
    return shifted


def _shape_fill_id(tokenizer: Any) -> int:
    """Pad id, else unk id, for the synthetic max-shape warm-up."""
    for token in ("<pad>", "<unk>", "[PAD]", "[UNK]"):
        value = tokenizer.token_to_id(token)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 1


def _valid_ner_span(entity_class: str, raw: str) -> bool:
    """Filter out obvious non-code NER guesses on high-severity numeric classes."""
    if entity_class == "PAYMENT_CARD_SECURITY":
        digits = sum(ch.isdecimal() for ch in raw)
        return 3 <= digits <= 4 and all(ch.isdecimal() or ch in " -" for ch in raw)
    return True


def _decode_spans(text: str, tokens: list[tuple[int, int, Any, Any]], classes: list[str]) -> list[DetectedSpan]:
    """Split on the §3.2 delimiter set, score each word from its content tokens, then merge.

    Adjacent words of the same class join only across a single ``" "`` and only when
    the next word begins with an ``I-`` tag (``P(B-) < 0.5``). A newline is never a join.
    """
    import numpy as np

    # tokens: whitespace-trimmed (start, end, pooled class probs, per-class P(B-)).
    words = _word_spans(text)
    grouped: list[list[tuple[int, int, Any, Any]]] = [[] for _ in words]
    for tok in tokens:
        tok_start, tok_end = tok[0], tok[1]
        if tok_start >= tok_end:
            continue
        best_i = -1
        best_n = 0
        for i, (start, end) in enumerate(words):
            if tok_end <= start:
                break
            if tok_start >= end:
                continue
            n = _overlap_content(text, tok_start, tok_end, start, end)
            if n > best_n:
                best_n = n
                best_i = i
        if best_i >= 0:
            grouped[best_i].append(tok)

    built: list[_Word] = []
    for (start, end), group in zip(words, grouped):
        if not group:
            continue
        mean = np.mean(np.stack([tok[2] for tok in group], axis=0), axis=0)
        cls = int(mean.argmax())
        if cls == 0:
            continue
        first = min(group, key=lambda tok: (tok[0], tok[1]))
        begin_b = float(first[3][cls - 1])
        built.append(_Word(start, end, classes[cls - 1], [tok[2] for tok in group], begin_b))

    merged: list[_Word] = []
    for word in built:
        if (
            merged
            and merged[-1].entity_class == word.entity_class
            and text[merged[-1].end : word.start] == " "
            and word.begin_b < _I_TAG_B_MAX
        ):
            prev = merged[-1]
            prev.end = word.end
            prev.vectors.extend(word.vectors)
        else:
            merged.append(word)

    spans: list[DetectedSpan] = []
    for word in merged:
        start, end = _trim_edges(text, word.start, word.end)
        if start >= end:
            continue
        if text[start].isspace() or text[end - 1].isspace():
            continue
        if not _valid_ner_span(word.entity_class, text[start:end]):
            continue
        mean = np.mean(np.stack(word.vectors, axis=0), axis=0)
        cls = classes.index(word.entity_class) + 1
        confidence = round(float(mean[cls]), 4)
        spans.append(DetectedSpan(start, end, word.entity_class, confidence, tier=2))
    spans.sort(key=lambda span: (span.start, span.end))
    return spans


def model_rev(preset: str = DEFAULT_PRESET) -> str:
    """Receipt ``model_rev`` string: ``<repo_id>@<revision[:12]>``."""
    return _revision_tag(_pinned(preset))


def model_dir(preset: str = DEFAULT_PRESET, *, base: Path | str | None = None) -> Path:
    """Directory that holds (or will hold) one pinned model's four files.

    Resolution order:
      1. the ``base`` argument — a parent directory; the path is ``<base>/<revision[:12]>``
      2. ``$EU_PII_MODEL_DIR`` — the full model directory, used as given (no revision suffix).
         An explicit ``base`` wins when both are set.
      3. the ``$EU_PII_MODEL_BASE`` environment variable — a parent, same suffix as ``base``
      4. ``<plugin data dir>/models`` where <plugin data dir> is
         ``plugins.plugin_storage.plugin_data_dir("eu-pii")`` when importable, else
         ``$HERMES_HOME/plugin-data/eu-pii`` (HERMES_HOME defaults to ``~/.hermes``)

    Steps 3 and 4 return ``<parent>/<revision[:12]>``.
    """
    pinned = _pinned(preset)
    if base is not None:
        return Path(base) / pinned.revision[:12]
    override = os.environ.get("EU_PII_MODEL_DIR")
    if override:
        return Path(override)
    return _resolve_base(None) / pinned.revision[:12]


def verify_model(preset: str = DEFAULT_PRESET, *, base: Path | str | None = None) -> dict[str, Any]:
    """Verify the four pinned files on disk (existence, exact size, sha256).

    Never raises for a missing or corrupt model. Returns::

        {"ok": bool, "preset": str, "dir": str, "revision": str,
         "files": {path: {"ok": bool, "size": int, "sha256": str, "error": str | None}},
         "errors": [str, ...]}
    """
    return _verify_root(model_dir(preset, base=base), _pinned(preset))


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
    pinned = _pinned(preset)
    root = model_dir(preset, base=base)
    root.mkdir(parents=True, exist_ok=True)
    for rel, (expect_sha, expect_size) in pinned.files.items():
        if not force and _matching_file(root, rel, expect_sha, expect_size) is not None:
            if progress is not None:
                progress(f"skip {rel}")
            continue
        target = _download_target(root, rel)
        url = f"https://huggingface.co/{pinned.repo_id}/resolve/{pinned.revision}/{rel}"
        if progress is not None:
            progress(f"download {url}")
        part = target.with_name(target.name + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        placed = False
        try:
            _download(url, part)
            size, digest = _hash_file(part)
            if size != expect_size or digest != expect_sha:
                raise ModelVerificationError(
                    f"checksum mismatch for {rel} at {part}: size {size} != {expect_size}, "
                    f"sha256 {digest} != {expect_sha}",
                    reason="checksum",
                )
            os.replace(part, target)
            placed = True
        finally:
            if not placed:
                part.unlink(missing_ok=True)
        if progress is not None:
            progress(f"verified {rel}")
    _write_manifest(root, pinned)
    return root


class OnnxNerDetector:
    """Lazily loaded, thread-safe INT8 ONNX NER detector.

    * ``__init__`` only stores configuration; the ``onnxruntime.InferenceSession`` is built on
      the first :meth:`warm` / :meth:`detect` call behind a ``threading.Lock`` (one session
      per process; ``session.run()`` is thread-safe and lock-free).
    * :meth:`warm` runs one synthetic ``max_tokens`` forward pass before it publishes the
      session, so the first full window does not pay shape-compile cost inside
      :meth:`detect`'s timeout. The logits are discarded and do not affect later results.
    * :meth:`detect` returns Tier-2 :class:`~eu_pii.vocab.DetectedSpan` items with character
      offsets into the exact ``str`` that was passed in. Confidence thresholds are the gate's
      job, not the detector's.
    * Tokenisation: ``tokenizers.Tokenizer`` with truncation / ``max_tokens`` and ``stride``
      overflow windows, forwarded ``batch_size`` at a time (default 1). Each batch is
      padded to its longest row and executed with one ``session.run``; probabilities
      are pooled across overlapping windows per class.
    * Raises :class:`ModelVerificationError` when the model dir is missing or corrupt,
      :class:`ModelTimeoutError` when ``timeout_ms`` is exceeded, and lets unexpected
      runtime errors propagate — the gate maps all of them to a fail-closed decision.
    """

    def __init__(
        self,
        model_dir: Path | str,
        *,
        timeout_ms: int = 5000,
        max_tokens: int = 512,
        stride: int = 128,
        batch_size: int = 1,
        preset: str = DEFAULT_PRESET,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.timeout_ms = timeout_ms
        self.max_tokens = max_tokens
        self.stride = stride
        # Default 1. On CPU EP a padded [B, 512] run does not beat one run per
        # window: [2, 512] only ties two [1, 512] runs, and the short tail
        # window gets padded out to 512. Values above 1 still batch for real.
        self.batch_size = batch_size
        self.preset = preset
        self._lock = threading.Lock()
        self._session: Any = None
        self._tokenizer: Any = None
        self._labels: _LabelTable | None = None
        self._input_names: tuple[str, ...] = ()

    @property
    def model_rev(self) -> str:
        return _revision_tag(_pinned(self.preset))

    def warm(self) -> "OnnxNerDetector":
        """Load (and verify) the ONNX session and compile the max-token shape.

        The synthetic forward pass runs once per process, inside the load lock.
        Returns ``self`` for chaining.
        """
        if self._session is not None:
            return self
        with self._lock:
            if self._session is not None:
                return self
            self._load()
        return self

    def _load(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        pinned = _pinned(self.preset)
        if _same_path(self.model_dir, model_dir(self.preset)):
            report = verify_model(self.preset)
        else:
            report = _verify_root(self.model_dir, pinned)
        if not report["ok"]:
            _raise_verification(report)

        config_path = _require_file(self.model_dir, "config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        id2label = {int(key): value for key, value in config["id2label"].items()}
        labels = _LabelTable(id2label)
        if len(id2label) != pinned.labels:
            raise RuntimeError(
                f"{self.preset} id2label has {len(id2label)} entries, pin says {pinned.labels}"
            )

        tokenizer = Tokenizer.from_file(str(_require_file(self.model_dir, "tokenizer.json")))
        tokenizer.enable_truncation(max_length=self.max_tokens, stride=self.stride)

        onnx_rel = next(rel for rel in pinned.files if rel.endswith(".onnx"))
        session = ort.InferenceSession(
            str(_require_file(self.model_dir, onnx_rel)),
            providers=["CPUExecutionProvider"],
        )
        input_names = tuple(item.name for item in session.get_inputs())
        # Compile the max-token shape before publishing the session. ``warm()``
        # treats ``_session is not None`` as "ready", including the check outside
        # the lock, so a caller must not observe a session whose first 512-token
        # run is still ahead of it.
        self._warm_max_shape(session, tokenizer, input_names)
        self._labels = labels
        self._tokenizer = tokenizer
        self._input_names = input_names
        self._session = session

    def _warm_max_shape(self, session: Any, tokenizer: Any, input_names: tuple[str, ...]) -> None:
        """One ``[1, max_tokens]`` forward pass so onnxruntime compiles that shape once.

        Measured on this model: the first ``session.run`` of a full 512-token window
        costs long enough to exceed the default ``timeout_ms`` (1500). Steady-state
        runs of the same shape do not. Called from :meth:`_load` while the load lock
        is held. Logits are discarded and do not affect :meth:`detect`.
        """
        import numpy as np

        width = int(self.max_tokens)
        if width < 1:
            return
        fill = _shape_fill_id(tokenizer)
        ids = np.full((1, width), fill, dtype=np.int64)
        mask = np.ones((1, width), dtype=np.int64)
        feed: dict[str, Any] = {}
        for name in input_names:
            if name == "input_ids":
                feed[name] = ids
            elif name == "attention_mask":
                feed[name] = mask
            elif name == "token_type_ids":
                feed[name] = np.zeros((1, width), dtype=np.int64)
            else:
                raise RuntimeError(f"unsupported ONNX input {name!r}")
        session.run(None, feed)

    def detect(self, text: str, *, deadline: float | None = None) -> list[DetectedSpan]:
        """Return every Tier-2 entity span detected in ``text`` (may be empty).

        ``deadline`` is an absolute ``time.perf_counter`` limit from the caller
        (the request budget that remains). This call still cannot run longer
        than ``timeout_ms``. Omit it and the window is ``timeout_ms`` from now,
        which is what a direct scan and the latency bench use.
        """
        self.warm()
        if not text:
            return []
        assert self._session is not None and self._tokenizer is not None and self._labels is not None
        window = time.perf_counter() + (self.timeout_ms / 1000.0)
        limit = window if deadline is None else min(window, deadline)
        _raise_if_late(limit, self.timeout_ms)
        encoding = self._tokenizer.encode(text)
        windows = [encoding, *list(encoding.overflowing)]
        observations: list[tuple[int, int, Any, Any]] = []
        step = self.batch_size if self.batch_size > 0 else 1
        for batch_start in range(0, len(windows), step):
            _raise_if_late(limit, self.timeout_ms)
            batch = windows[batch_start : batch_start + step]
            observations.extend(self._windows_batch(text, batch))
            _raise_if_late(limit, self.timeout_ms)
        spans = _spans_from_observations(text, observations, self._labels)
        _raise_if_late(limit, self.timeout_ms)
        return spans

    def _windows_batch(self, text: str, windows: list[Any]) -> list[tuple[int, int, Any, Any]]:
        """One ``session.run`` for ``windows``, padded to the longest row.

        Each row is right-padded to that batch's max length (id ``1``, attention
        mask ``0``, ``token_type_ids`` zeros when the session has that input).
        Logits are sliced back to the window's own length before softmax, so a
        batch of one matches an unpadded per-window forward pass.
        """
        import numpy as np

        assert self._labels is not None and self._session is not None
        if not windows:
            return []
        lengths = [len(window.ids) for window in windows]
        width = max(lengths)
        if width < 1:
            return []
        batch = len(windows)
        ids = np.full((batch, width), _PAD_TOKEN_ID, dtype=np.int64)
        mask = np.zeros((batch, width), dtype=np.int64)
        for row, window in enumerate(windows):
            n = lengths[row]
            ids[row, :n] = window.ids
            mask[row, :n] = window.attention_mask
        feed: dict[str, Any] = {}
        for name in self._input_names:
            if name == "input_ids":
                feed[name] = ids
            elif name == "attention_mask":
                feed[name] = mask
            elif name == "token_type_ids":
                feed[name] = np.zeros((batch, width), dtype=np.int64)
            else:
                raise RuntimeError(f"unsupported ONNX input {name!r}")
        logits = self._session.run(None, feed)[0]
        if logits.ndim != 3 or logits.shape[0] != batch:
            raise RuntimeError(f"expected logits [{batch}, L, C], got {tuple(logits.shape)}")
        if logits.shape[-1] != self._labels.n_labels:
            raise RuntimeError(
                f"logits width {logits.shape[-1]} != id2label size {self._labels.n_labels}"
            )
        found: list[tuple[int, int, Any, Any]] = []
        for row, window in enumerate(windows):
            found.extend(self._window_observations(text, window, logits[row, : lengths[row]]))
        return found

    def _window_observations(self, text: str, window: Any, logits: Any) -> list[tuple[int, int, Any, Any]]:
        assert self._labels is not None
        probs = _softmax(logits)
        pooled = self._labels.pool(probs)
        begins = self._labels.begin_probs(probs)
        found: list[tuple[int, int, Any, Any]] = []
        specials = window.special_tokens_mask
        for index, offset in enumerate(window.offsets):
            if specials[index] or window.attention_mask[index] == 0:
                continue
            start, end = int(offset[0]), int(offset[1])
            if start >= end or start < 0 or end > len(text):
                continue
            found.append((start, end, pooled[index], begins[index]))
        return found


def _require_file(root: Path, rel: str) -> Path:
    for cand in _candidate_paths(root, rel):
        if cand.is_file():
            return cand
    expected = root / Path(rel).name
    raise ModelVerificationError(f"missing {expected}", reason="missing")


def _raise_if_late(deadline: float, timeout_ms: int) -> None:
    if time.perf_counter() >= deadline:
        raise ModelTimeoutError(f"NER scan exceeded timeout_ms={timeout_ms}")


def _spans_from_observations(
    text: str,
    observations: list[tuple[int, int, Any, Any]],
    labels: _LabelTable,
) -> list[DetectedSpan]:
    """Average class and ``P(B-)`` probabilities on characters shared by stride windows, then decode."""
    import numpy as np

    if not observations:
        return []
    width = 1 + len(labels.classes)
    n_classes = len(labels.classes)
    total = np.zeros((len(text), width), dtype=np.float64)
    b_total = np.zeros((len(text), n_classes), dtype=np.float64)
    count = np.zeros((len(text),), dtype=np.int32)
    unique: set[tuple[int, int]] = set()
    for start, end, vec, bvec in observations:
        total[start:end] += vec
        b_total[start:end] += bvec
        count[start:end] += 1
        unique.add((start, end))
    tokens: list[tuple[int, int, Any, Any]] = []
    for start, end in sorted(unique):
        covered = count[start:end]
        if covered.size == 0 or int(covered.min()) <= 0:
            continue
        weights = covered[:, None]
        averaged = (total[start:end] / weights).mean(axis=0)
        b_averaged = (b_total[start:end] / weights).mean(axis=0)
        trimmed_start, trimmed_end = _trim_ws(text, start, end)
        if trimmed_start >= trimmed_end:
            continue
        tokens.append((trimmed_start, trimmed_end, averaged, b_averaged))
    return _decode_spans(text, tokens, labels.classes)
