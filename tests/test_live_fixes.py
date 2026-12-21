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
    other = "sk-" + "x" * 24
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

