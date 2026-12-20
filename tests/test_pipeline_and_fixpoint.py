"""Cyrillic overlap, fixpoint masking, SessionVault, policy and the local router.

Pipeline cases run the real Tier-1 validators and the verified bardsai-v1 ONNX detector.
They skip when those artifacts are not on disk. Policy, vault and router cases do not.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from eu_pii import cli
from eu_pii.gate import (
    DEFAULT_POLICY_PATH,
    Policy,
    PolicyError,
    PrivacyGate,
    RouteLocalError,
    SessionVault,
    is_local_endpoint,
    resolve_overlaps,
    route_local_chat,
)
from eu_pii.onnx_ner import ModelTimeoutError, ModelVerificationError, OnnxNerDetector
from eu_pii.vocab import Action, DetectedSpan

# Same code points as docs/STEP1-VERIFICATION.md and tests/test_onnx_ner.py.
ART9 = (
    "Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — "
    "диагноза инсулинозависим захарен диабет."
)
_HEALTH_PHRASE = "инсулинозависим захарен диабет"
_SECRET = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"


class _Detector:
    """Stand-in NER. ``detect`` either raises ``error`` or returns ``spans``."""

    def __init__(
        self,
        spans: list[DetectedSpan] | None = None,
        error: BaseException | None = None,
        rev: str = "fake-rev",
    ) -> None:
        self._spans = list(spans or [])
        self._error = error
        self.model_rev = rev

    def detect(self, text: str) -> list[DetectedSpan]:
        del text
        if self._error is not None:
            raise self._error
        return list(self._spans)


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        self.server.payloads.append((self.path, payload))  # type: ignore[attr-defined]
        body = json.dumps(
            {"id": "local", "choices": [{"message": {"role": "assistant", "content": "pong"}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


class _LocalServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    payloads: list


def _corpus() -> list[str]:
    """>= 50 short EN/BG/DE/FR lines, plus the Art. 9 sentence."""
    people = (
        ("EN", "Mary Johnson", "mary.johnson{n}@example.com", "Please review note {n} and reply today."),
        ("DE", "Hans Müller", "hans.mueller{n}@example.de", "Bitte prüfen Sie die Notiz {n} und antworten Sie heute."),
        ("FR", "Jean Dupont", "jean.dupont{n}@example.fr", "Merci de relire la note {n} et de répondre aujourd'hui."),
        ("BG", "Иван Георгиев", "ivan.georgiev{n}@example.bg", "Моля, прегледайте бележка {n} и отговорете днес."),
    )
    lines: list[str] = []
    for n in range(13):
        for _lang, name, email, note in people:
            lines.append(f"{note.format(n=n)} Contact {name} <{email.format(n=n)}>.")
    lines.append(ART9)
    lines.append("The weather in Lisbon is mild and there is nothing to mask here.")
    lines.append("Das Wetter in Leipzig bleibt mild.")
    lines.append("La météo à Lyon reste douce.")
    lines.append("Времето в Пловдив е меко.")
    return lines


@pytest.fixture(scope="module")
def detector(model_dir, has_model: bool) -> OnnxNerDetector:
    if not has_model:
        pytest.skip("bardsai-v1 artifacts are not on disk")
    pytest.importorskip("numpy")
    pytest.importorskip("tokenizers")
    pytest.importorskip("onnxruntime")
    return OnnxNerDetector(model_dir, timeout_ms=60_000).warm()


@pytest.fixture
def gate(detector: OnnxNerDetector) -> PrivacyGate:
    return PrivacyGate(detector=detector)


def test_bulgarian_art9_routes_local(gate: PrivacyGate, detector: OnnxNerDetector) -> None:
    decision = gate.decide(ART9, session_id="art9")
    assert decision.fail_closed is False, decision.rule_id
    spans = decision.spans
    rendered = [(span.entity_class, ART9[span.start : span.end], span.tier) for span in spans]
    egn = [span for span in spans if span.entity_class == "BG_EGN"]
    assert len(egn) == 1 and egn[0].tier == 1, rendered
    assert "8001010008" in ART9[egn[0].start : egn[0].end]
    assert "PERSON_IDENTIFIER" not in decision.entity_classes
    assert any(
        span.entity_class == "PERSON_NAME" and "Иван Георгиев" in ART9[span.start : span.end]
        for span in spans
    ), rendered
    assert any(
        span.entity_class == "HEALTH_DATA" and _HEALTH_PHRASE in ART9[span.start : span.end]
        for span in spans
    ), rendered
    assert decision.verdict == "route_local"
    assert decision.rule_id == "eu_pii.art9_health.detected"
    assert decision.session_id == "art9"
    assert decision.model_rev == detector.model_rev
    masked = decision.masked_text
    assert masked is not None
    assert "[EGN_1]" in masked
    assert "[PERSON_1]" in masked
    assert "[HEALTH_1]" in masked
    assert "8001010008" not in masked
    assert "Пациентът [PERSON_1]" in masked
    person_at = masked.index("[PERSON_1]")
    assert person_at > 0 and masked[person_at - 1] == " "
    assert "ЕГН [EGN_1]" in masked
    assert _HEALTH_PHRASE not in masked
    # Measured bardsai-v1 labels the street as LOCATION (allow); it stays in the clear.
    assert "ул. Шипка 14" in masked
    assert "POSTAL_ADDRESS" not in decision.entity_classes
    # mask_and_forward spans rehydrate; the route_local health span is only a scrub token.
    restored = gate.vault.rehydrate("art9", masked)
    assert "Иван Георгиев" in restored
    assert "8001010008" in restored
    assert "[HEALTH_1]" in restored
    assert _HEALTH_PHRASE not in restored
    for prev, nxt in zip(spans, spans[1:]):
        assert prev.end <= nxt.start


def test_severity_dominance_synthetic() -> None:
    policy = Policy.load()
    secret = DetectedSpan(10, 30, "AUTH_SECRET", 0.4, tier=2)
    address = DetectedSpan(0, 50, "POSTAL_ADDRESS", 0.99, tier=1)
    resolved = resolve_overlaps([address, secret], policy)
    assert [span.entity_class for span in resolved] == ["AUTH_SECRET"]
    assert (resolved[0].start, resolved[0].end) == (10, 30)


def test_secret_in_text_blocks(gate: PrivacyGate) -> None:
    decision = gate.decide(f"paste this into prod: {_SECRET}", session_id="sec")
    assert decision.fail_closed is False
    assert decision.verdict == "block"
    assert decision.rule_id == "eu_pii.secret_key.detected"
    assert any(span.entity_class == "AUTH_SECRET" and span.tier == 1 for span in decision.spans)
    assert decision.masked_text is not None and _SECRET not in decision.masked_text


def test_rule_b_egn_envelope() -> None:
    policy = Policy.load()
    egn = DetectedSpan(4, 14, "BG_EGN", 1.0, tier=1)
    identifier = DetectedSpan(4, 14, "PERSON_IDENTIFIER", 0.91, tier=2)
    resolved = resolve_overlaps([identifier, egn], policy)
    assert len(resolved) == 1
    assert resolved[0].entity_class == "BG_EGN"
    assert resolved[0].tier == 1
    assert resolved[0].confidence == 1.0
    assert (resolved[0].start, resolved[0].end) == (4, 14)

    # Tier 1 covers 10/11 non-space characters of the wider tier-2 envelope (>= 80%).
    wide = "8001010008!"
    resolved_wide = resolve_overlaps(
        [
            DetectedSpan(0, 11, "PERSON_IDENTIFIER", 0.99, tier=2),
            DetectedSpan(0, 10, "BG_EGN", 1.0, tier=1),
        ],
        policy,
        wide,
    )
    assert len(resolved_wide) == 1
    assert resolved_wide[0].entity_class == "BG_EGN"
    assert (resolved_wide[0].start, resolved_wide[0].end) == (0, 11)
    assert resolved_wide[0].tier == 1
    assert resolved_wide[0].confidence == 1.0

    # 10/14 is under 80%, and the longer tier-2 span was accepted first, so its class wins.
    short = "8001010008????"
    resolved_short = resolve_overlaps(
        [
            DetectedSpan(0, 14, "PERSON_IDENTIFIER", 0.99, tier=2),
            DetectedSpan(0, 10, "BG_EGN", 1.0, tier=1),
        ],
        policy,
        short,
    )
    assert len(resolved_short) == 1
    assert resolved_short[0].entity_class == "PERSON_IDENTIFIER"
    assert (resolved_short[0].start, resolved_short[0].end) == (0, 14)


def test_multilingual_fixpoint_and_replay(gate: PrivacyGate) -> None:
    corpus = _corpus()
    assert len(corpus) >= 50
    blob = "\n".join(corpus)
    assert "Please review" in blob
    assert "Bitte prüfen" in blob
    assert "Merci de relire" in blob
    assert "Моля, прегледайте" in blob
    sid = "fixpoint"
    for text in corpus:
        once = gate.mask(text, sid)
        assert gate.mask(once, sid) == once
        assert "[ACCOUNT_1]" not in once
    # Fresh session so the Art. 9 patient is [PERSON_1], then a second turn
    # replays that token beside the same raw name. It must stay [PERSON_1].
    replay_id = "replay"
    first = gate.mask(ART9, replay_id)
    assert "[PERSON_1]" in first
    assert "[ACCOUNT_1]" not in first
    replay = f"{first}\nСъщият човек [PERSON_1] се обади пак, Иван Георгиев."
    second = gate.mask(replay, replay_id)
    assert "[PERSON_1]" in second
    assert "[ACCOUNT_1]" not in second
    assert "Иван Георгиев" not in second
    assert gate.mask(second, replay_id) == second


def test_long_context_health_past_512_tokens(gate: PrivacyGate, model_dir, has_model: bool) -> None:
    if not has_model:
        pytest.skip("bardsai-v1 artifacts are not on disk")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.no_truncation()
    # One Art. 9 sentence is ~30 tokens, so ~10 copies stay inside the first window.
    body = ""
    while len(tok.encode(body).ids) <= 512:
        body += ART9 + " "
        assert body.count(ART9) < 80
    unique = "След границата диагноза инсулинозависим захарен диабет остава видим."
    text = body + unique
    raw = tok.encode(text)
    assert len(raw.ids) > 512
    boundary = raw.token_to_chars(512)[0]
    phrase_at = text.rfind(_HEALTH_PHRASE)
    assert phrase_at >= boundary
    spans = gate.scan(text)
    rendered = [(span.entity_class, text[span.start : span.end]) for span in spans if span.start >= boundary]
    assert any(
        span.entity_class == "HEALTH_DATA" and span.start >= boundary and "диабет" in text[span.start : span.end]
        for span in spans
    ), rendered


def test_session_vault_stable_ids_and_rehydrate() -> None:
    vault = SessionVault()
    first = vault.get_or_mint("s", "PERSON", "Иван Георгиев")
    again = vault.get_or_mint("s", "PERSON", "Иван Георгиев")
    second = vault.get_or_mint("s", "PERSON", "Мария Иванова")
    assert first == again == "[PERSON_1]"
    assert second == "[PERSON_2]"
    masked = f"a {first} b {second}"
    assert vault.rehydrate("s", masked) == "a Иван Георгиев b Мария Иванова"
    # A different session does not reuse the table.
    assert vault.get_or_mint("other", "PERSON", "Иван Георгиев") == "[PERSON_1]"
    vault.evict("s")
    assert vault.rehydrate("s", masked) == masked
    assert len(vault) == 1
    vault.clear()
    assert len(vault) == 0


def test_session_vault_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 1000.0}
    monkeypatch.setattr("eu_pii.gate.time.monotonic", lambda: now["t"])
    vault = SessionVault(idle_ttl_s=10)
    assert vault.get_or_mint("s", "PERSON", "RAW_CANARY") == "[PERSON_1]"
    now["t"] = 1009.0
    assert len(vault) == 1
    assert vault.rehydrate("s", "[PERSON_1]") == "RAW_CANARY"
    now["t"] = 1000.0 + 10.0
    # rehydrate above refreshed last_used to 1009, so expiry is 1019.
    now["t"] = 1019.0
    assert len(vault) == 0
    assert vault.rehydrate("s", "[PERSON_1]") == "[PERSON_1]"
    assert vault.get_or_mint("s", "PERSON", "RAW_CANARY") == "[PERSON_1]"


def test_session_vault_lru_and_repr() -> None:
    vault = SessionVault(max_sessions=2)
    vault.get_or_mint("a", "PERSON", "CANARY_ALPHA")
    vault.get_or_mint("b", "PERSON", "CANARY_BETA")
    vault.get_or_mint("c", "PERSON", "CANARY_GAMMA")
    assert len(vault) == 2
    assert vault.rehydrate("a", "[PERSON_1]") == "[PERSON_1]"
    assert vault.rehydrate("c", "[PERSON_1]") == "CANARY_GAMMA"
    text = repr(vault)
    assert text == "<SessionVault sessions=2>"
    assert "CANARY" not in text
    assert "ALPHA" not in text
    assert str(vault) == text


def test_policy_digest_thresholds_and_defaults(tmp_path) -> None:
    policy = Policy.load()
    digest = hashlib.sha256(DEFAULT_POLICY_PATH.read_bytes()).hexdigest()
    assert policy.version == "eu-pii-default-0.1.0"
    assert policy.version_string == f"eu-pii-default-0.1.0@sha256:{digest[:8]}"
    assert re.fullmatch(r"eu-pii-default-0\.1\.0@sha256:[0-9a-f]{8}", policy.version_string)
    assert policy.threshold_for("HEALTH_DATA") == 0.50
    assert policy.threshold_for("PERSON_NAME") == 0.90
    assert policy.fail_mode == "block"
    assert policy.log_allows is False
    health = policy.rule_for("HEALTH_DATA")
    assert health.action == Action.ROUTE_LOCAL
    assert health.placeholder == "HEALTH"
    assert health.threshold_group == "art9"
    unmapped = policy.rule_for("NOT_A_REAL_CLASS")
    assert unmapped.action == Action.MASK_AND_FORWARD
    assert unmapped.rule_id == "eu_pii.unmapped_entity.detected"
    assert unmapped.placeholder == "NOT_A_REAL_CLASS"
    assert policy.action_for("NOT_A_REAL_CLASS") == Action.MASK_AND_FORWARD
    assert policy.threshold_for("NOT_A_REAL_CLASS") == 0.90
    weird = policy.rule_for("weird class!")
    assert weird.placeholder == "WEIRD_CLASS"
    assert re.fullmatch(r"[A-Z][A-Z0-9_]{1,31}", weird.placeholder)

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
policy_version: "test-0"
defaults:
  unmapped_class_action: mask_and_forward
  unmapped_rule_id: "eu_pii.unmapped_entity.detected"
  fail_mode: block
  log_allows: false
  thresholds:
    default: 0.65
rules:
  FOO:
    action: explode
    placeholder: FOO
    rule_id: "eu_pii.foo.detected"
""",
        encoding="utf-8",
    )
    with pytest.raises(PolicyError):
        Policy.load(bad)
    with pytest.raises(PolicyError):
        Policy.load(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    ("error", "rule_id"),
    [
        (ModelVerificationError("gone", reason="missing"), "eu_pii.model_missing.fail_closed"),
        (ModelVerificationError("bad", reason="checksum"), "eu_pii.model_checksum_mismatch.fail_closed"),
        (ModelTimeoutError("slow"), "eu_pii.model_timeout.fail_closed"),
        (RuntimeError("boom"), "eu_pii.model_error.fail_closed"),
    ],
)
def test_decide_fail_closed(error: BaseException, rule_id: str) -> None:
    decision = PrivacyGate(detector=_Detector(error=error)).decide("hello", session_id="fc")
    assert decision.verdict == "block"
    assert decision.fail_closed is True
    assert decision.rule_id == rule_id
    assert decision.masked_text is None
    assert decision.entity_classes == {}
    assert decision.spans == ()
    assert decision.session_id == "fc"
    assert PrivacyGate(detector=_Detector(error=error)).mask("hello", "fc") == "hello"


def test_missing_detector_fail_closed() -> None:
    decision = PrivacyGate(detector=None).decide("Иван")
    assert decision.verdict == "block"
    assert decision.fail_closed is True
    assert decision.rule_id == "eu_pii.model_missing.fail_closed"
    assert decision.masked_text is None


@pytest.mark.parametrize(
    ("error", "rule_id"),
    [
        (ModelVerificationError("gone", reason="missing"), "eu_pii.model_missing.fail_closed"),
        (ModelVerificationError("bad", reason="checksum"), "eu_pii.model_checksum_mismatch.fail_closed"),
        (ModelTimeoutError("slow"), "eu_pii.model_timeout.fail_closed"),
        (RuntimeError("boom"), "eu_pii.model_error.fail_closed"),
    ],
)
def test_fail_mode_route_local(error: BaseException, rule_id: str) -> None:
    gate = PrivacyGate(detector=_Detector(error=error), fail_mode="route_local")
    decision = gate.decide("hello", session_id="fc")
    again = PrivacyGate(detector=_Detector(error=error), fail_mode="route_local").decide("hello", session_id="fc")
    assert decision.verdict == "route_local"
    assert decision.fail_closed is True
    assert decision.rule_id == rule_id
    assert decision.masked_text is None
    assert (again.verdict, again.rule_id, again.fail_closed) == ("route_local", rule_id, True)


def test_fail_mode_route_local_missing_model() -> None:
    decision = PrivacyGate(detector=None, fail_mode="route_local").decide("Иван", session_id="s")
    again = PrivacyGate(detector=None, fail_mode="route_local").decide("Иван", session_id="s")
    assert decision.verdict == "route_local"
    assert decision.fail_closed is True
    assert decision.rule_id == "eu_pii.model_missing.fail_closed"
    assert decision.masked_text is None
    assert again.verdict == decision.verdict
    assert again.rule_id == decision.rule_id
    assert PrivacyGate(detector=None, fail_mode="nope").decide("x").verdict == "block"


def test_block_placeholder_is_not_rehydrated() -> None:
    secret = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    text = f"my key is {secret}"
    gate = PrivacyGate(policy=Policy.load(), detector=_Detector([]))
    decision = gate.decide(text, session_id="s2")
    assert decision.verdict == "block"
    assert decision.masked_text == "my key is [SECRET_1]"
    assert secret not in (decision.masked_text or "")
    assert gate.vault.rehydrate("s2", "Echo: [SECRET_1]") == "Echo: [SECRET_1]"
    assert gate.mask(decision.masked_text or "", "s2") == decision.masked_text


def test_route_local_span_is_not_rehydrated_but_mask_is() -> None:
    name = "Иван Георгиев"
    phrase = "инсулинозависим"
    text = f"{name} {phrase}"
    gate = PrivacyGate(
        detector=_Detector(
            [
                DetectedSpan(0, len(name), "PERSON_NAME", 0.99, tier=2),
                DetectedSpan(len(name) + 1, len(text), "HEALTH_DATA", 0.99, tier=2),
            ]
        )
    )
    decision = gate.decide(text, session_id="mix")
    assert decision.verdict == "route_local"
    assert decision.masked_text == "[PERSON_1] [HEALTH_1]"
    restored = gate.vault.rehydrate("mix", decision.masked_text or "")
    assert restored == f"{name} [HEALTH_1]"
    assert gate.mask(decision.masked_text or "", "mix") == decision.masked_text


def test_decide_empty_and_non_str() -> None:
    gate = PrivacyGate(detector=None)
    empty = gate.decide("")
    assert empty.verdict == "allow"
    assert empty.fail_closed is False
    assert empty.rule_id == ""
    assert empty.masked_text == ""
    assert empty.spans == ()

    blank = gate.decide(None)
    assert blank.verdict == "allow"
    assert blank.fail_closed is False
    assert blank.masked_text == ""

    empty_bytes = gate.decide(b"")
    assert empty_bytes.verdict == "allow"
    assert empty_bytes.masked_text == ""

    secret = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    coerced = PrivacyGate(detector=_Detector([])).decide(f"my key is {secret}".encode())
    assert coerced.verdict == "block"
    assert coerced.masked_text == "my key is [SECRET_1]"
    assert coerced.fail_closed is False


def test_threshold_and_placeholder_immunity() -> None:
    text = "8001010008 Ivan"
    low = PrivacyGate(detector=_Detector([DetectedSpan(11, 15, "PERSON_NAME", 0.10, tier=2)])).scan(text)
    assert any(span.entity_class == "BG_EGN" for span in low)
    assert not any(span.entity_class == "PERSON_NAME" for span in low)
    mid = PrivacyGate(detector=_Detector([DetectedSpan(11, 15, "PERSON_NAME", 0.65, tier=2)])).scan(text)
    assert not any(span.entity_class == "PERSON_NAME" for span in mid)
    high = PrivacyGate(detector=_Detector([DetectedSpan(11, 15, "PERSON_NAME", 0.90, tier=2)])).scan(text)
    assert any(span.entity_class == "PERSON_NAME" and text[span.start : span.end] == "Ivan" for span in high)

    placeholder = "hello [PERSON_1] bob@example.com"
    gate = PrivacyGate(
        detector=_Detector(
            [DetectedSpan(placeholder.index("[PERSON_1]"), placeholder.index("[PERSON_1]") + len("[PERSON_1]"), "ACCOUNT_IDENTIFIER", 0.99, tier=2)]
        )
    )
    masked = gate.mask(placeholder, "ph")
    assert "[PERSON_1]" in masked
    assert "[ACCOUNT_1]" not in masked
    assert "bob@example.com" not in masked
    assert "[EMAIL_1]" in masked

    allow = PrivacyGate(detector=_Detector([DetectedSpan(0, 5, "LOCATION", 0.9, tier=2)])).decide("София")
    assert allow.verdict == "allow"
    assert allow.rule_id == ""
    assert allow.masked_text == "София"
    assert allow.entity_classes == {"LOCATION": 1}


def test_rule_id_tie_break() -> None:
    # Tier 1 wins even when its rule_id sorts after the tier-2 rule_id.
    tier = PrivacyGate(
        detector=_Detector(
            [
                DetectedSpan(0, 3, "AUTH_SECRET", 1.0, tier=1),
                DetectedSpan(4, 7, "PAYMENT_CARD_SECURITY", 1.0, tier=2),
            ]
        )
    ).decide("aaa bbb")
    assert tier.verdict == "block"
    assert tier.rule_id == "eu_pii.secret_key.detected"
    lexical = PrivacyGate(
        detector=_Detector(
            [
                DetectedSpan(0, 3, "AUTH_SECRET", 1.0, tier=2),
                DetectedSpan(4, 7, "PAYMENT_CARD_SECURITY", 1.0, tier=2),
            ]
        )
    ).decide("aaa bbb")
    assert lexical.verdict == "block"
    assert lexical.rule_id == "eu_pii.payment_cvv.detected"


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1",
        "https://127.255.255.254/v1",
        "http://localhost",
        "http://localhost:11434/v1",
        "http://[::1]:8080/v1",
        "http://10.1.2.3/v1",
        "http://192.168.1.20:8000/v1",
        "http://172.16.5.5/v1",
        "http://172.31.255.255/v1",
    ],
)
def test_is_local_endpoint(url: str) -> None:
    assert is_local_endpoint(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com",
        "http://8.8.8.8/v1",
        "http://172.15.0.1/v1",
        "http://172.32.0.1/v1",
        "http://169.254.1.1/v1",
        "http://example.com",
        "http://localhost.example.com/v1",
        "http://foo.localhost/v1",
        "http://foo.localhost",
        "https://a.b.localhost/v1",
        "http://localhost.localhost/v1",
        "",
        "file://localhost/etc/passwd",
        "file://127.0.0.1/etc/passwd",
        "ftp://127.0.0.1/drop",
        "127.0.0.1:9",
        "localhost",
        "[::1]",
    ],
)
def test_is_not_local_endpoint(url: str) -> None:
    assert not is_local_endpoint(url)


def test_route_local_chat_against_loopback() -> None:
    server = _LocalServer(("127.0.0.1", 0), _Handler)
    server.payloads = []
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}/v1"
    try:
        parsed = route_local_chat(
            {"messages": [{"role": "user", "content": "hi"}]},
            base_url=base,
            model="local-test",
            timeout_s=5,
        )
        via_input = route_local_chat(
            {"input": [{"role": "user", "content": "from-input"}]},
            base_url=base,
            model="local-test",
            timeout_s=5,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert parsed["choices"][0]["message"]["content"] == "pong"
    assert via_input["choices"]
    assert server.payloads[0][0] == "/v1/chat/completions"
    assert server.payloads[0][1]["model"] == "local-test"
    assert server.payloads[0][1]["stream"] is False
    assert server.payloads[0][1]["messages"] == [{"role": "user", "content": "hi"}]
    assert server.payloads[1][1]["messages"] == [{"role": "user", "content": "from-input"}]


def test_route_local_dead_port() -> None:
    with pytest.raises(RouteLocalError):
        route_local_chat(
            {"messages": [{"role": "user", "content": "hi"}]},
            base_url="http://127.0.0.1:9",
            model="local-test",
            timeout_s=2,
        )


def test_route_local_refuses_public_host(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("must not dial a public host")

    monkeypatch.setattr("eu_pii.gate.urllib.request.build_opener", boom)
    with pytest.raises(RouteLocalError):
        route_local_chat(
            {"messages": [{"role": "user", "content": "hi"}]},
            base_url="https://api.openai.com/v1",
            model="gpt",
            timeout_s=2,
        )


def test_route_local_requires_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("must not dial without messages")

    monkeypatch.setattr("eu_pii.gate.urllib.request.build_opener", boom)
    with pytest.raises(RouteLocalError):
        route_local_chat({"messages": []}, base_url="http://127.0.0.1:9", model="m")


def _person_gate(text: str, *spans: tuple[int, int, str]) -> tuple[SessionVault, PrivacyGate]:
    detected = [DetectedSpan(start, end, entity, 0.99, tier=2) for start, end, entity in spans]
    vault = SessionVault()
    return vault, PrivacyGate(detector=_Detector(detected), vault=vault)


def test_mint_vault_false_masks_without_storing() -> None:
    text = "Ivan sees Ivan"
    vault, gate = _person_gate(text, (0, 4, "PERSON_NAME"), (10, 14, "PERSON_NAME"))
    dry = gate.decide(text, session_id="obs", mint_vault=False)
    assert dry.verdict == "mask_and_forward"
    assert dry.masked_text == "[PERSON_1] sees [PERSON_1]"
    assert "Ivan" not in (dry.masked_text or "")
    assert len(vault) == 0
    assert vault.rehydrate("obs", dry.masked_text or "") == dry.masked_text
    # The dry-run must not consume vault counters. A later real mint starts at 1.
    kept = gate.decide("Ivan", session_id="obs", mint_vault=True)
    assert kept.masked_text == "[PERSON_1]"
    assert len(vault) == 1
    assert vault.rehydrate("obs", kept.masked_text or "") == "Ivan"


def test_mint_vault_true_stores_and_rehydrates() -> None:
    text = "Meet Ivan"
    vault, gate = _person_gate(text, (5, 9, "PERSON_NAME"))
    kept = gate.decide(text, session_id="s", mint_vault=True)
    assert kept.verdict == "mask_and_forward"
    assert kept.masked_text == "Meet [PERSON_1]"
    assert len(vault) == 1
    assert vault.rehydrate("s", kept.masked_text or "") == text
    again = gate.decide(text, session_id="s")
    assert again.masked_text == "Meet [PERSON_1]"
    assert len(vault) == 1


def test_mint_vault_false_block_does_not_open_a_session() -> None:
    secret = "sk-live-ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    vault = SessionVault()
    gate = PrivacyGate(
        detector=_Detector([DetectedSpan(0, len(secret), "AUTH_SECRET", 1.0, tier=1)]),
        vault=vault,
    )
    dry = gate.decide(secret, session_id="block", mint_vault=False)
    assert dry.verdict == "block"
    assert dry.masked_text == "[SECRET_1]"
    assert secret not in (dry.masked_text or "")
    assert len(vault) == 0
    assert vault.rehydrate("block", dry.masked_text or "") == dry.masked_text


def test_date_time_and_url_are_allow_rules() -> None:
    policy = Policy.load()
    date_time = policy.rule_for("DATE_TIME")
    assert date_time.action == Action.ALLOW
    assert date_time.placeholder == "DATE_TIME"
    assert date_time.rule_id == "eu_pii.date_time.detected"
    url = policy.rule_for("URL")
    assert url.action == Action.ALLOW
    assert url.placeholder == "URL"
    assert url.rule_id == "eu_pii.url.detected"
    document = policy.rule_for("DOCUMENT_REFERENCE")
    assert document.action == Action.ALLOW
    assert document.placeholder == "DOC_REF"
    assert document.rule_id == "eu_pii.document_ref.detected"
    bundled = DEFAULT_POLICY_PATH.read_text(encoding="utf-8")
    assert "eu_pii.document_reference.detected" not in bundled

    text = "See 2024-01-02 at https://example.com/a"
    gate = PrivacyGate(
        detector=_Detector(
            [
                DetectedSpan(4, 14, "DATE_TIME", 0.9, tier=2),
                DetectedSpan(18, len(text), "URL", 0.9, tier=2),
            ]
        )
    )
    decision = gate.decide(text, session_id="ctx")
    assert decision.verdict == "allow"
    assert decision.rule_id == ""
    assert decision.masked_text == text
    assert len(gate.vault) == 0


def _bind_status(monkeypatch: pytest.MonkeyPatch, tmp_path, settings: dict[str, object]) -> list[tuple[object, ...]]:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("EU_PII_MODEL_BASE", raising=False)
    dialed: list[tuple[object, ...]] = []

    def closed(*args: object, **kwargs: object) -> None:
        dialed.append(args)
        raise OSError("refused")

    monkeypatch.setattr(cli.socket, "create_connection", closed)
    cli.bind_settings(settings)
    return dialed


def test_status_rejects_public_base_without_connecting(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    dialed = _bind_status(
        monkeypatch,
        tmp_path,
        {"local_base_url": "https://api.openai.com/v1", "local_model": "gpt-4o"},
    )
    try:
        assert cli.main(["status", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["local_base_url"] == "https://api.openai.com/v1"
        assert payload["local_reachable"] is False
        assert payload["local_endpoint_rejected"] is True
        assert payload["local_model"] == "gpt-4o"
        assert payload["local_model_missing"] is False
        assert "eu-pii: local_base_url is not a local endpoint" in payload["warnings"]
        assert dialed == []

        assert cli.main(["status"]) == 0
        text = capsys.readouterr()
        assert "local_base_url=https://api.openai.com/v1" in text.out
        assert "local_reachable=no" in text.out
        assert "local_endpoint_rejected=yes" in text.out
        assert "eu-pii: local_base_url is not a local endpoint" in text.err
        assert dialed == []
    finally:
        cli.bind_settings(None)


def test_status_rejects_foo_localhost_without_connecting(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    dialed = _bind_status(
        monkeypatch,
        tmp_path,
        {"local_base_url": "http://foo.localhost/v1", "local_model": "local"},
    )
    try:
        assert cli.main(["status", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["local_endpoint_rejected"] is True
        assert payload["local_reachable"] is False
        assert dialed == []
        assert is_local_endpoint("http://foo.localhost/v1") is False
    finally:
        cli.bind_settings(None)


def test_status_flags_empty_local_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    dialed = _bind_status(
        monkeypatch,
        tmp_path,
        {"local_base_url": "http://127.0.0.1:9/v1", "local_model": ""},
    )
    try:
        assert cli.main(["status", "--json"]) == 0
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["local_base_url"] == "http://127.0.0.1:9/v1"
        assert payload["local_reachable"] is False
        assert payload["local_endpoint_rejected"] is False
        assert payload["local_model"] == ""
        assert payload["local_model_missing"] is True
        assert "eu-pii: local_base_url is set but local_model is empty" in payload["warnings"]
        assert "eu-pii: local_base_url is set but local_model is empty" in captured.err
        assert dialed == [(("127.0.0.1", 9),)]

        assert cli.main(["status"]) == 0
        text = capsys.readouterr()
        assert "local_base_url=http://127.0.0.1:9/v1" in text.out
        assert "local_reachable=no" in text.out
        assert "local_endpoint_rejected=no" in text.out
        assert "local_model=(empty)" in text.out
        assert "local_model_missing=yes" in text.out
        assert "eu-pii: local_base_url is set but local_model is empty" in text.err
    finally:
        cli.bind_settings(None)
