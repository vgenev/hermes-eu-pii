"""Tier 2 ONNX NER: pinned revision resolution, checksums, Cyrillic offsets, stride windows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eu_pii.onnx_ner import (
    PINNED_MODELS,
    ModelTimeoutError,
    ModelVerificationError,
    OnnxNerDetector,
    fetch_model,
    model_dir,
    model_rev,
    verify_model,
)

pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
pytest.importorskip("onnxruntime")

SAMPLE = (
    "Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — "
    "диагноза инсулинозависим захарен диабет."
)
EDGE = "\u00ab\u00bb\u201e\u201c\"().,;:!?"
_FLAT_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "model_quantized.onnx")
_HEALTH_PHRASE = "диагноза инсулинозависим захарен диабет"


def _need_model(has_model: bool) -> None:
    if not has_model:
        pytest.skip("bardsai-v1 artifacts are not on disk")


def _stage(src: Path, root: Path, *, corrupt_config: bool = False) -> Path:
    dest = root / PINNED_MODELS["bardsai-v1"].revision[:12]
    dest.mkdir(parents=True)
    for name in _FLAT_FILES:
        if name == "config.json" and corrupt_config:
            (dest / name).write_text("{not-the-pinned-config", encoding="utf-8")
            continue
        (dest / name).symlink_to(src / name)
    return dest


def _edge_clean(fragment: str) -> str:
    return fragment.strip().strip(EDGE).strip()


@pytest.fixture(scope="module")
def detector(model_dir: Path, has_model: bool) -> OnnxNerDetector:
    _need_model(has_model)
    # Correctness scans can outlive the 1500 ms production budget on a cold CPU.
    return OnnxNerDetector(model_dir, timeout_ms=30_000).warm()


def test_model_rev_and_unknown_preset() -> None:
    assert model_rev() == "bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2"
    assert model_rev("bardsai-v1") == "bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2"
    assert model_rev("bardsai-v3") == "bardsai/eu-pii-anonimization-multilang-v3@091984b5fbce"
    with pytest.raises((KeyError, ValueError)):
        model_rev("not-a-preset")


def test_model_dir_base_overrides_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    explicit = tmp_path / "explicit"
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(tmp_path / "from-env"))
    monkeypatch.setenv("EU_PII_MODEL_DIR", str(tmp_path / "from-dir"))
    assert model_dir(base=explicit) == explicit / "ce15d8ff8bf2"
    assert model_dir("bardsai-v3", base=explicit) == explicit / "091984b5fbce"


def test_model_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("EU_PII_MODEL_DIR", raising=False)
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(tmp_path))
    assert model_dir() == tmp_path / "ce15d8ff8bf2"
    assert model_dir("bardsai-v3") == tmp_path / "091984b5fbce"


def test_model_dir_env_dir_is_full_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    full = tmp_path / "models" / "custom"
    monkeypatch.setenv("EU_PII_MODEL_DIR", str(full))
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(tmp_path / "base"))
    assert model_dir() == full
    assert model_dir("bardsai-v3") == full
    explicit = tmp_path / "explicit"
    assert model_dir(base=explicit) == explicit / "ce15d8ff8bf2"


def test_model_dir_hermes_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("EU_PII_MODEL_BASE", raising=False)
    monkeypatch.delenv("EU_PII_MODEL_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert model_dir() == tmp_path / "plugin-data" / "eu-pii" / "models" / "ce15d8ff8bf2"


def test_verify_model_ok(model_dir: Path, has_model: bool) -> None:
    _need_model(has_model)
    report = verify_model(base=model_dir.parent)
    assert report["ok"] is True
    assert report["preset"] == "bardsai-v1"
    assert report["errors"] == []
    assert set(report["files"]) == set(PINNED_MODELS["bardsai-v1"].files)
    for info in report["files"].values():
        assert info["ok"] is True
        assert info["error"] is None
        assert info["sha256"]


def test_verify_model_corrupt_config(model_dir: Path, has_model: bool, tmp_path: Path) -> None:
    _need_model(has_model)
    dest = _stage(model_dir, tmp_path, corrupt_config=True)
    report = verify_model(base=tmp_path)
    assert report["ok"] is False
    assert str(dest / "config.json") in " ".join(report["errors"])
    assert report["files"]["config.json"]["ok"] is False


def test_verify_model_missing_dir(tmp_path: Path) -> None:
    report = verify_model(base=tmp_path / "does-not-exist")
    assert report["ok"] is False
    assert report["errors"]
    assert all(not info["ok"] for info in report["files"].values())


def test_fetch_skips_verified_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_dir: Path, has_model: bool) -> None:
    _need_model(has_model)
    dest = _stage(model_dir, tmp_path)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("urlopen called for a file that already verifies")

    monkeypatch.setattr("urllib.request.urlopen", _boom)
    out = fetch_model(base=tmp_path, force=False, progress=lambda _line: None)
    assert out == dest
    manifest = json.loads((dest / "manifest.verified.json").read_text(encoding="utf-8"))
    assert manifest["preset"] == "bardsai-v1"
    assert manifest["model_rev"] == model_rev("bardsai-v1")


def test_fetch_checksum_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _Body:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self._off = 0

        def read(self, n: int = -1) -> bytes:
            if self._off >= len(self._payload):
                return b""
            if n is None or n < 0:
                n = len(self._payload) - self._off
            chunk = self._payload[self._off : self._off + n]
            self._off += len(chunk)
            return chunk

        def __enter__(self) -> "_Body":
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_k: _Body(b"not-the-pinned-bytes"))
    with pytest.raises(ModelVerificationError) as caught:
        fetch_model(base=tmp_path, force=False)
    assert caught.value.reason == "checksum"
    root = tmp_path / PINNED_MODELS["bardsai-v1"].revision[:12]
    assert not (root / "config.json").exists()
    assert not (root / "manifest.verified.json").exists()


def test_detect_bulgarian_sample(detector: OnnxNerDetector) -> None:
    spans = detector.detect(SAMPLE)
    rendered = [(s.entity_class, SAMPLE[s.start : s.end], s.confidence) for s in spans]
    assert any(s.entity_class == "PERSON_NAME" and SAMPLE[s.start : s.end] == "Иван Георгиев" for s in spans), rendered
    assert any(
        s.entity_class == "HEALTH_DATA" and SAMPLE[s.start : s.end] == "инсулинозависим захарен диабет"
        for s in spans
    ), rendered
    for span in spans:
        fragment = SAMPLE[span.start : span.end]
        assert fragment == _edge_clean(fragment)
        assert span.tier == 2
        assert 0.0 <= span.confidence <= 1.0
    assert [s.start for s in spans] == sorted(s.start for s in spans)
    for prev, nxt in zip(spans, spans[1:]):
        assert prev.end <= nxt.start


def test_offset_integrity_cyrillic(detector: OnnxNerDetector) -> None:
    spans = detector.detect(SAMPLE)
    assert spans
    for span in spans:
        fragment = SAMPLE[span.start : span.end]
        assert fragment
        assert not fragment[0].isspace()
        assert not fragment[-1].isspace()
        assert fragment.strip() == fragment


def test_stride_window_sees_health_past_512_tokens(detector: OnnxNerDetector, model_dir: Path, has_model: bool) -> None:
    _need_model(has_model)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_truncation()
    body = ""
    # One sample sentence is ~30 tokens; ~10 copies stay inside the first window.
    while len(tok.encode(body).ids) <= 512:
        body += SAMPLE + " "
        assert body.count(SAMPLE) < 80
    text = body + _HEALTH_PHRASE
    raw = tok.encode(text)
    assert len(raw.ids) > 512
    boundary = raw.token_to_chars(512)[0]
    phrase_at = text.rfind(_HEALTH_PHRASE)
    assert phrase_at >= boundary
    spans = detector.detect(text)
    rendered = [(s.entity_class, text[s.start : s.end]) for s in spans if s.start >= phrase_at]
    assert any(
        s.entity_class == "HEALTH_DATA" and s.start >= phrase_at and "диабет" in text[s.start : s.end]
        for s in spans
    ), rendered


def test_detect_empty(detector: OnnxNerDetector) -> None:
    assert detector.detect("") == []


def test_warm_missing_dir(tmp_path: Path) -> None:
    detector = OnnxNerDetector(tmp_path / "no-such-model")
    with pytest.raises(ModelVerificationError) as caught:
        detector.warm()
    assert caught.value.reason == "missing"


def test_warm_checksum_mismatch(model_dir: Path, has_model: bool, tmp_path: Path) -> None:
    _need_model(has_model)
    dest = _stage(model_dir, tmp_path, corrupt_config=True)
    detector = OnnxNerDetector(dest)
    with pytest.raises(ModelVerificationError) as caught:
        detector.warm()
    assert caught.value.reason == "checksum"


def test_detect_timeout(model_dir: Path, has_model: bool) -> None:
    _need_model(has_model)
    detector = OnnxNerDetector(model_dir, timeout_ms=1)
    detector.warm()
    with pytest.raises(ModelTimeoutError):
        detector.detect(SAMPLE)


def test_compact_json_keeps_person_and_health(detector: OnnxNerDetector) -> None:
    text = '{"patient":"Иван Георгиев","diagnosis":"диабет"}'
    spans = detector.detect(text)
    rendered = [(s.entity_class, text[s.start : s.end], s.confidence) for s in spans]
    person = [s for s in spans if s.entity_class == "PERSON_NAME"]
    health = [s for s in spans if s.entity_class == "HEALTH_DATA"]
    assert len(person) == 1 and text[person[0].start : person[0].end] == "Иван Георгиев", rendered
    assert person[0].start == text.index("Иван Георгиев")
    assert len(health) == 1 and text[health[0].start : health[0].end] == "диабет", rendered
    assert health[0].start == text.index("диабет")
    assert health[0].confidence >= 0.50
    assert all(not any(ch in text[s.start : s.end] for ch in '{}"') for s in spans), rendered


def test_markdown_bold_markers_are_not_part_of_the_span(detector: OnnxNerDetector) -> None:
    text = "Пациент **Иван Георгиев** диагноза **диабет**"
    spans = detector.detect(text)
    rendered = [(s.entity_class, text[s.start : s.end], s.confidence) for s in spans]
    assert any(s.entity_class == "PERSON_NAME" and text[s.start : s.end] == "Иван Георгиев" for s in spans), rendered
    assert any(s.entity_class == "HEALTH_DATA" and text[s.start : s.end] == "диабет" for s in spans), rendered
    assert all("*" not in text[s.start : s.end] for s in spans), rendered
    assert all("Георгиев" not in text[s.start : s.end] or text[s.start : s.end] == "Иван Георгиев" for s in spans)


def test_csv_health_confidence_stays_above_art9_threshold(detector: OnnxNerDetector) -> None:
    text = "Иван Георгиев,8001010008,инсулинозависим захарен диабет"
    spans = detector.detect(text)
    rendered = [(s.entity_class, text[s.start : s.end], s.confidence) for s in spans]
    assert any(s.entity_class == "PERSON_NAME" and text[s.start : s.end] == "Иван Георгиев" for s in spans), rendered
    health = [s for s in spans if s.entity_class == "HEALTH_DATA"]
    assert health, rendered
    assert all(s.confidence >= 0.60 for s in health), rendered
    for span in health:
        fragment = text[span.start : span.end]
        assert "," not in fragment
        assert "8001010008" not in fragment
        assert "Георгиев" not in fragment
        assert fragment in "инсулинозависим захарен диабет"
    covered = " ".join(text[span.start : span.end] for span in health)
    assert "инсулинозависим" in covered and "захарен" in covered and "диабет" in covered, rendered


def test_first_long_detect_after_warm_meets_default_timeout(model_dir: Path, has_model: bool) -> None:
    """``warm()`` compiles the 512-token shape, so the first long scan stays inside 5000 ms."""
    _need_model(has_model)
    from tokenizers import Tokenizer

    detector = OnnxNerDetector(model_dir)
    assert detector.timeout_ms == 5000
    detector.warm()
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    piece = "The clinic reviewed the file and wrote a short note for the morning round. "
    text = ""
    while len(tokenizer.encode(text).ids) <= 512:
        text += piece
        assert text.count(piece) < 80
    assert len(tokenizer.encode(text).ids) > 512
    spans = detector.detect(text)
    assert isinstance(spans, list)


def _text_with_n_windows(model_dir: Path, n_windows: int) -> str:
    """Text that spans at least ``n_windows`` stride windows, last one shorter."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=512, stride=128)
    text = ""
    windows = 0
    lengths = [0]
    while windows < n_windows or max(lengths) == min(lengths):
        text += SAMPLE + " "
        assert text.count(SAMPLE) < 80
        encoding = tok.encode(text)
        parts = [encoding, *list(encoding.overflowing)]
        windows = len(parts)
        lengths = [len(part.ids) for part in parts]
    return text


def test_batched_windows_match_per_window(detector: OnnxNerDetector, model_dir: Path) -> None:
    """A real mini-batch (one ``session.run``, padded) matches the per-window spans."""
    from tokenizers import Tokenizer

    text = _text_with_n_windows(model_dir, 3)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=512, stride=128)
    encoding = tok.encode(text)
    windows = [encoding, *list(encoding.overflowing)]
    lengths = [len(window.ids) for window in windows]
    assert 3 <= len(windows) <= 8
    assert max(lengths) > min(lengths)

    shapes: list[tuple[int, int]] = []
    session = detector._session
    assert session is not None
    real_run = session.run

    def _counting_run(output_names, feed, *args, **kwargs):  # type: ignore[no-untyped-def]
        ids = feed["input_ids"]
        shapes.append((int(ids.shape[0]), int(ids.shape[1])))
        return real_run(output_names, feed, *args, **kwargs)

    saved = detector.batch_size
    session.run = _counting_run
    try:
        detector.batch_size = 1
        shapes.clear()
        per_window = detector.detect(text)
        per_shapes = list(shapes)
        detector.batch_size = 8
        shapes.clear()
        batched = detector.detect(text)
        batched_shapes = list(shapes)
    finally:
        detector.batch_size = saved
        session.run = real_run

    assert per_shapes == [(1, length) for length in lengths]
    assert batched_shapes == [(len(windows), max(lengths))]
    assert per_window and len(per_window) == len(batched)
    for left, right in zip(per_window, batched):
        assert left.entity_class == right.entity_class
        assert abs(left.start - right.start) <= 1
        assert abs(left.end - right.end) <= 1


def test_newline_splits_person_names(detector: OnnxNerDetector) -> None:
    text = "Иван Георгиев\nМария Петрова"
    spans = detector.detect(text)
    rendered = [(s.entity_class, text[s.start : s.end], s.confidence) for s in spans]
    names = [text[s.start : s.end] for s in spans if s.entity_class == "PERSON_NAME"]
    assert names == ["Иван Георгиев", "Мария Петрова"], rendered
    assert all("\n" not in text[s.start : s.end] for s in spans), rendered
    ivan = text.index("Иван Георгиев")
    maria = text.index("Мария Петрова")
    assert any(s.start == ivan and s.end == ivan + len("Иван Георгиев") for s in spans)
    assert any(s.start == maria and s.end == maria + len("Мария Петрова") for s in spans)
