"""Regression tests for the first live run (2026-12-20): leaf cache, timeout, secret on history.

The live receipts showed four things:
  * a long session re-decided every leaf on every turn (512-entry LRU thrash),
  * ``ner_timeout_ms`` was per leaf, so a request summed to 9.4 s / 51.7 s,
  * a secret that was already in the transcript blocked every later request,
  * non-Art. 9 NER masked a normal tech conversation into token soup.
This module pins the behaviour of the fixes. Helpers (``boot``, ``_llm``, ``_silence_ner``,
``SECRET``) live in ``test_fail_closed_and_hooks``; pytest puts this folder on sys.path.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

import eu_pii
from eu_pii.gate import Decision, PrivacyGate
from test_fail_closed_and_hooks import SECRET, FakeCtx, _llm, _release, _silence_ner


@pytest.fixture
def boot(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, model_dir: Any):
    """Register a fresh plugin whose receipts stay under ``tmp_path`` (same as the hooks tests)."""
    data = tmp_path / "plugin-data"
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(model_dir.parent))
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: data)
    plugins: list[Any] = []

    def _make(config: dict[str, Any] | None = None) -> tuple[FakeCtx, Any]:
        ctx = FakeCtx(config)
        eu_pii.register(ctx)
        plugin = eu_pii._STATE
        assert plugin is not None
        assert plugin.receipts.path.is_relative_to(tmp_path.resolve())
        plugins.append(plugin)
        return ctx, plugin

    yield _make
    for plugin in plugins:
        _release(plugin)


def _counting_gate(plugin: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real = plugin.gate.decide

    def counting(text: str, **kwargs: Any) -> Decision:
        calls.append(text)
        return real(text, **kwargs)

    monkeypatch.setattr(plugin.gate, "decide", counting)
    return calls


def _request(ctx: Any, messages: list[dict[str, str]], *, session_id: str, request_id: str) -> Any:
    payload = {"messages": [dict(message) for message in messages]}
    return ctx.middleware["llm_request"](
        request=payload,
        original_request=dict(payload),
        api_request_id=request_id,
        session_id=session_id,
        api_mode="chat_completions",
    )


# ---- 1. the leaf cache is per-session state, not a thrashing LRU -------------------------


def test_growing_chat_only_decides_new_leaves(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    calls = _counting_gate(plugin, monkeypatch)
    messages: list[dict[str, str]] = []
    for turn in range(6):
        messages.append({"role": "user", "content": f"question {turn}, nothing private"})
        messages.append({"role": "assistant", "content": f"answer {turn}, nothing private"})
        _request(ctx, messages, session_id="grow", request_id=f"grow-{turn}")
        assert len(calls) == 2 * (turn + 1)
    before = len(calls)
    _request(ctx, messages, session_id="grow", request_id="grow-repeat")
    assert len(calls) == before, "an identical payload must not re-decide any leaf"


def test_leaf_cache_survives_more_than_the_old_512_cap(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    calls = _counting_gate(plugin, monkeypatch)
    messages = [{"role": "user", "content": f"unique leaf {i} nothing private"} for i in range(600)]
    _request(ctx, messages, session_id="long", request_id="long-1")
    assert len(calls) == 600
    _request(ctx, messages, session_id="long", request_id="long-2")
    assert len(calls) == 600, "walking 600 leaves must not evict the tail it still needs"
    messages.append({"role": "user", "content": "one more leaf"})
    _request(ctx, messages, session_id="long", request_id="long-3")
    assert len(calls) == 601


# ---- 2. ner_timeout_ms is a request budget, not a per-leaf window ------------------------


def test_gate_deadline_fails_closed_even_when_the_detector_overruns() -> None:
    class SlowDetector:
        timeout_ms = 1500

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            time.sleep(0.3)
            return []

    gate = PrivacyGate(detector=SlowDetector())
    started = time.perf_counter()
    decision = gate.decide("some text", session_id="deadline", deadline=started + 0.1)
    assert decision.fail_closed is True
    assert decision.verdict == "block"
    assert decision.rule_id == "eu_pii.model_timeout.fail_closed"
    assert time.perf_counter() - started < 0.6


def test_cold_model_load_is_not_counted_against_the_budget(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot({"ner_timeout_ms": 120})

    class ColdLoader:
        timeout_ms = 120

        def warm(self) -> None:
            time.sleep(0.25)

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            return []

    monkeypatch.setattr(plugin.gate, "detector", ColdLoader())
    rewritten, seen, _result = _llm(ctx, text="hello there", session_id="warm", request_id="warm-1")
    assert rewritten is None
    assert len(seen) == 1, "the cold model load ran inside the request budget"


def test_request_deadline_stops_the_next_leaf(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot({"ner_timeout_ms": 150})

    def slow_detect(text: str, *, deadline: float | None = None) -> list[Any]:
        time.sleep(0.25)
        return []

    monkeypatch.setattr(plugin.gate.detector, "detect", slow_detect)
    messages = [{"role": "user", "content": f"leaf {i} text"} for i in range(6)]
    plugin._warm_detector()  # one-time model load, outside the request budget
    started = time.perf_counter()
    result = _llm(
        ctx,
        text="",
        session_id="slow",
        request_id="slow-1",
        request={"messages": messages},
    )[2]
    elapsed = time.perf_counter() - started
    assert elapsed < 0.8, f"six 0.25 s leaves ran {elapsed:.2f} s against a 150 ms budget"
    content = result.choices[0].message.content
    assert "eu_pii.model_timeout.fail_closed" in content


# ---- 3. a secret already in history is masked, not re-blocked ----------------------------


def test_secret_in_a_new_leaf_still_blocks(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, _plugin = boot()
    _silence_ner(_plugin, monkeypatch)
    _rewritten, seen, result = _llm(ctx, text=f"paste {SECRET}", session_id="sec-new", request_id="sec-new-1")
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content


def test_secret_seen_in_history_is_masked_with_a_non_vault_token(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    text = f"paste {SECRET}"
    # Turn 1: the leaf is new -> block.
    _rewritten, seen, result = _llm(ctx, text=text, session_id="sec-hist", request_id="sec-hist-1")
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content

    # Turn 2: the same leaf is now history -> mask_and_forward with a stable [SECRET_N].
    rewritten, seen, _result = _llm(ctx, text=text, session_id="sec-hist", request_id="sec-hist-2")
    assert len(seen) == 1
    content = rewritten["request"]["messages"][0]["content"]
    assert SECRET not in content
    assert "[SECRET_1]" in content
    # The token is not a vault entry: nothing rehydrates it back to the raw secret.
    assert plugin.vault.rehydrate("sec-hist", "[SECRET_1]") == "[SECRET_1]"

    # Turn 3: a request carrying the masked text is an allow.
    rewritten3, seen3, _result3 = _llm(ctx, text=content, session_id="sec-hist", request_id="sec-hist-3")
    assert rewritten3 is None
    assert len(seen3) == 1

    # Turn 4: a new secret in new text still blocks.
    other = "sk-live-v1oNMoJfHrYRXbBD2T6kFFjgSFiOjC"
    _rewritten4, seen4, result4 = _llm(ctx, text=f"next {other}", session_id="sec-hist", request_id="sec-hist-4")
    assert seen4 == []
    assert "eu_pii.secret_key.detected" in result4.choices[0].message.content


def test_history_downgrade_leaves_other_blocks_alone(boot) -> None:
    _ctx, plugin = boot()
    art9 = Decision(
        verdict="route_local",
        rule_id="eu_pii.art9_health.detected",
        masked_text="[HEALTH_1]",
    )
    assert plugin._downgrade_seen_secret("s", "k", art9, text="x") is art9
    failure = Decision(
        verdict="block",
        rule_id="eu_pii.model_timeout.fail_closed",
        fail_closed=True,
    )
    assert plugin._downgrade_seen_secret("s", "k", failure, text="x") is failure


def test_same_request_recheck_does_not_downgrade(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    text = f"paste {SECRET}"
    # Judged twice inside one ``llm_request`` (duplicate leaf): both are a block.
    request = {"messages": [
        {"role": "user", "content": text},
        {"role": "user", "content": text},
    ]}
    leaves, combined = plugin._judge_llm(request, "sec-dup")
    assert combined.verdict == "block"
    assert all(leaf.decision.verdict == "block" for leaf in leaves)
    # A later request on the session is the history case.
    leaves2, combined2 = plugin._judge_llm(request, "sec-dup")
    assert combined2.verdict == "mask_and_forward"
    assert SECRET not in (combined2.masked_text or "")


# ---- 4. gate_mode: enforce | observe | off + auxiliary receipt schema ---------------------


def test_gate_mode_off_skips_detector_and_leaves_streaming_alone(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, model_dir: Any
) -> None:
    monkeypatch.setenv("EU_PII_MODEL_BASE", str(model_dir.parent))
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: tmp_path / "plugin-data")
    hook_kwargs: list[tuple[str, dict[str, Any]]] = []

    class TrackCtx(FakeCtx):
        def register_hook(self, name: str, cb: Any, **kw: Any) -> None:
            hook_kwargs.append((name, kw))
            super().register_hook(name, cb, **kw)

    ctx = TrackCtx({"gate_mode": "off"})
    eu_pii.register(ctx)
    plugin = eu_pii._STATE
    assert plugin is not None
    try:
        assert [kw for name, kw in hook_kwargs if name == "transform_llm_output"] == [{"hold_stream": False}]
        calls = _counting_gate(plugin, monkeypatch)
        assert ctx.hooks["pre_tool_call"](tool_name="web_search", args={"query": SECRET}, session_id="off") is None
        rewritten, seen, _result = _llm(ctx, text=f"paste {SECRET}", session_id="off", request_id="off-1")
        assert rewritten is None
        assert len(seen) == 1
        assert calls == []
        assert plugin.receipts.read() == []
    finally:
        _release(plugin)


def test_gate_mode_observe_writes_receipt_without_blocking_masking_or_vault_mint(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, model_dir: Any
) -> None:
    from eu_pii.receipts import receipt_problems

    monkeypatch.setenv("EU_PII_MODEL_BASE", str(model_dir.parent))
    monkeypatch.setattr(eu_pii.receipts, "_default_data_dir", lambda: tmp_path / "plugin-data")
    hook_kwargs: list[tuple[str, dict[str, Any]]] = []

    class TrackCtx(FakeCtx):
        def register_hook(self, name: str, cb: Any, **kw: Any) -> None:
            hook_kwargs.append((name, kw))
            super().register_hook(name, cb, **kw)

    ctx = TrackCtx({"gate_mode": "observe"})
    eu_pii.register(ctx)
    plugin = eu_pii._STATE
    assert plugin is not None
    try:
        _silence_ner(plugin, monkeypatch)
        assert [kw for name, kw in hook_kwargs if name == "transform_llm_output"] == [{"hold_stream": False}]

        tool_out = ctx.hooks["pre_tool_call"](
            tool_name="web_search",
            args={"query": f"ЕГН 8001010008 and {SECRET}"},
            session_id="obs",
        )
        assert tool_out is None

        rewritten, seen, _result = _llm(
            ctx,
            text=f"ЕГН 8001010008 and {SECRET}",
            session_id="obs",
            request_id="obs-1",
        )
        assert rewritten is None
        assert len(seen) == 1
        assert SECRET in seen[0]["messages"][0]["content"]
        assert plugin.vault.list_sessions() == []

        rows = plugin.receipts.read()
        assert len(rows) == 2
        for row in rows:
            assert row["verdict"] == "observed"
            assert row["rule_id"] == "eu_pii.secret_key.detected"
            assert row["entity_classes"] == {"BG_EGN": 1, "AUTH_SECRET": 1}
            assert receipt_problems(row) == []
    finally:
        _release(plugin)


def test_gate_mode_rejects_unknown_mode_in_cli_validation() -> None:
    with pytest.raises(eu_pii.cli.SettingsError):
        eu_pii.cli.validate_setting("gate_mode", "turbo")
    assert eu_pii.cli.validate_setting("gate_mode", "observe") == "observe"


def test_auxiliary_bypass_actually_writes_receipt_with_hash_chain(
    boot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eu_pii.receipts import receipt_problems

    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    ctx.hooks["pre_auxiliary_call"](
        aux_task="titling",
        session_id="aux-real",
        base_url="https://api.openai.com/v1",
        request_messages=[{"role": "user", "content": f"paste {SECRET}"}],
        system_prompt="",
    )
    rows = [row for row in plugin.receipts.read() if row.get("tool_name") == "aux:titling"]
    assert len(rows) == 1
    assert rows[0]["verdict"] == "observed_aux_bypass"
    assert receipt_problems(rows[0]) == []


# ---- 5. historical vs active turn split (330 KB cold session + CVV/Art.9 history) ---------


def test_cold_330kb_history_with_secrets_cvv_and_compaction_runs_fast_without_blocking(
    boot,
) -> None:
    """Reproduces the exact local-77bb09... failure shape on a cold cache:
    57 KB compaction block + 195 historical code/tool messages containing secrets,
    CVVs, EGNs, and health fixture text + 1 clean active user message.
    """
    ctx, plugin = boot({"ner_timeout_ms": 5000})
    plugin._warm_detector()

    compaction = (
        "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted.\n"
        + ("Historical summary line discussing architecture and tests. " * 950)
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": compaction}]
    for idx in range(95):
        messages.append(
            {
                "role": "assistant",
                "content": f"Turn {idx}: inspected fixture CVV: 123 and token {SECRET} plus ЕГН 8001010008.",
            }
        )
        messages.append(
            {
                "role": "tool",
                "content": (
                    f"Tool output {idx}: Пациент Иван Георгиев, диагноза инсулинозависим захарен диабет. "
                    + ("padding log line with clean build output 200 OK; " * 55)
                ),
            }
        )
    # Active user turn is clean:
    messages.append({"role": "user", "content": "so switch it on again?"})
    total_chars = sum(len(m["content"]) for m in messages)
    assert total_chars >= 300_000

    started = time.perf_counter()
    rewritten, seen, _result = _llm(
        ctx,
        text="",
        session_id="cold-330k",
        request_id="cold-330k-1",
        request={"messages": messages},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    assert len(seen) == 1, f"cold 330 KB history blocked instead of scrubbing (elapsed={elapsed_ms:.1f}ms)"
    assert elapsed_ms < 500.0, f"expected <500ms without historical ONNX scan, got {elapsed_ms:.1f}ms"
    assert rewritten is not None
    sent_messages = rewritten["request"]["messages"]
    blob = "\n".join(m["content"] for m in sent_messages)
    assert SECRET not in blob
    assert "CVV: 123" not in blob
    assert "8001010008" not in blob
    assert sent_messages[-1]["content"] == "so switch it on again?"


def test_active_turn_secret_and_art9_still_block_after_clean_or_dirty_history(boot) -> None:
    ctx, plugin = boot({"ner_timeout_ms": 5000})
    plugin._warm_detector()

    # Active user message has a fresh secret -> MUST hard-block.
    req_secret = {
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
            {"role": "user", "content": f"here is my live key {SECRET}"},
        ]
    }
    _rewritten, seen, result = _llm(
        ctx, text="", session_id="active-check", request_id="act-1", request=req_secret
    )
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content

    # Active tool output in the current turn has Art. 9 health data (no local_base_url) -> MUST fail closed.
    req_tool_art9 = {
        "messages": [
            {"role": "user", "content": "read patient note"},
            {"role": "assistant", "content": "reading"},
            {
                "role": "user",
                "content": "now check the latest lab file",
            },
            {"role": "assistant", "content": ""},
            {
                "role": "tool",
                "content": "Пациентът Иван Георгиев — диагноза инсулинозависим захарен диабет.",
            },
        ]
    }
    _rewritten2, seen2, result2 = _llm(
        ctx, text="", session_id="active-check", request_id="act-2", request=req_tool_art9
    )
    assert seen2 == []
    assert "eu_pii.route_local_unavailable.fail_closed" in result2.choices[0].message.content


def test_cvv_seen_in_history_is_scrubbed_not_reblocked(
    boot, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, plugin = boot()
    _silence_ner(plugin, monkeypatch)
    # Turn 1: user sends CVV -> blocks.
    _rewritten, seen, result = _llm(ctx, text="CVV: 123", session_id="cvv-hist", request_id="cvv-1")
    assert seen == []
    assert "eu_pii.payment_cvv.detected" in result.choices[0].message.content

    # Turn 2: CVV: 123 is now in history -> scrubbed as [CVV_1], not re-blocked, not in vault.
    rewritten2, seen2, _result2 = _llm(ctx, text="CVV: 123", session_id="cvv-hist", request_id="cvv-2")
    assert len(seen2) == 1
    masked = rewritten2["request"]["messages"][0]["content"]
    assert "123" not in masked
    assert "[CVV_1]" in masked
    assert plugin.vault.rehydrate("cvv-hist", "[CVV_1]") == "[CVV_1]"


def test_onnx_ner_ignores_non_digit_payment_card_security_hallucinations() -> None:
    import numpy as np
    from eu_pii.onnx_ner import _decode_spans

    classes = ["PAYMENT_CARD_SECURITY"]
    # High-confidence PAYMENT_CARD_SECURITY on non-digit word "port" -> rejected.
    probs = np.array([0.01, 0.99], dtype=np.float64)
    begins = np.array([0.99], dtype=np.float64)
    assert _decode_spans("open port now", [(5, 9, probs, begins)], classes) == []
    # 3-digit code -> accepted.
    spans = _decode_spans("code 842 now", [(5, 8, probs, begins)], classes)
    assert len(spans) == 1 and spans[0].entity_class == "PAYMENT_CARD_SECURITY"


def test_auxiliary_call_on_huge_history_stays_bounded(boot) -> None:
    ctx, plugin = boot({"ner_timeout_ms": 5000})
    plugin._warm_detector()
    huge_history = [
        {"role": "user", "content": f"old turn {i}: " + ("clean log line " * 120)}
        for i in range(100)
    ] + [
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": f"latest message with {SECRET}"},
    ]
    started = time.perf_counter()
    ctx.hooks["pre_auxiliary_call"](
        aux_task="compression",
        session_id="aux-fast",
        base_url="https://api.openai.com/v1",
        request_messages=huge_history,
        system_prompt="",
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 600.0, f"auxiliary call took {elapsed_ms:.1f}ms on huge history"




def test_mode_switch_in_live_config_applies_without_reload(boot, monkeypatch: pytest.MonkeyPatch) -> None:
    """The desktop mode popover writes the config; the plugin must follow it live."""
    ctx, plugin = boot({"gate_mode": "observe"})
    _silence_ner(plugin, monkeypatch)
    assert plugin._mode() == "observe"

    ctx.config["gate_mode"] = "enforce"
    assert plugin._mode() == "enforce"
    _rewritten, seen, result = _llm(ctx, text=f"paste {SECRET}", session_id="live-mode", request_id="live-mode-1")
    assert seen == []
    assert "eu_pii.secret_key.detected" in result.choices[0].message.content

    ctx.config["gate_mode"] = "off"
    assert plugin._mode() == "off"


def test_placeholder_secret_is_scrubbed_not_blocked() -> None:
    """Shape-only AUTH_SECRET hits that are obviously examples must not block."""

    class _NoSpans:
        timeout_ms = 1500

        def detect(self, text: str, *, deadline: float | None = None) -> list[Any]:
            return []

    gate = PrivacyGate(detector=_NoSpans())
    example = "docs use sk-live-EXAMPLE-not-a-real-key here"
    decision = gate.decide(example, session_id="ph-example")
    assert decision.verdict == "mask_and_forward"
    assert decision.rule_id == "eu_pii.secret_key.detected"
    assert "EXAMPLE" not in (decision.masked_text or "")
    assert "[SECRET_1]" in (decision.masked_text or "")
    # Scrub token only: the raw example never round-trips out of the vault.
    assert gate.vault.rehydrate("ph-example", "[SECRET_1]") == "[SECRET_1]"

    # A real-looking key keeps the hard block.
    real = "sk-live-q8Vk2nR7wX4mB9tZ3hJ6sL1cP5dF0gA"
    assert gate.decide("token " + real, session_id="ph-real").verdict == "block"
