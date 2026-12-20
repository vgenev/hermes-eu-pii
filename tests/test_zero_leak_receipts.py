"""Zero-leak canary gate for receipts (DESIGN-v0.1.md §7.1.4)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pytest

from eu_pii.receipts import ReceiptSchemaError, ReceiptWriter

CANARY_EGN = "8001010008"
CANARY_NAME = "Христо Ботев Тестов"
CANARY_KEY = "sk-live-canary99887766554433221100"
CANARIES = (CANARY_EGN, CANARY_NAME, CANARY_KEY)


def _assert_absent(text: str, blob: bytes | None = None) -> None:
    for canary in CANARIES:
        assert canary not in text
        if blob is not None:
            assert canary.encode("utf-8") not in blob


def _snapshot(root: Path) -> bytes:
    chunks: list[bytes] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            chunks.append(path.relative_to(root).as_posix().encode("utf-8"))
            chunks.append(path.read_bytes())
    return b"\n".join(chunks)


def test_canaries_do_not_leak(tmp_path: Path, caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]) -> None:
    caplog.set_level(logging.DEBUG)
    data_dir = tmp_path / "eu-pii"
    writer = ReceiptWriter(data_dir, profile="default")
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": f"{CANARY_NAME} ЕГН {CANARY_EGN}"}],
            "authorization": CANARY_KEY,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    assert all(canary.encode("utf-8") in payload for canary in CANARIES)

    records = []
    for verdict in ("allow", "mask_and_forward", "route_local", "block", "observed_aux_bypass"):
        records.append(
            writer.write(
                verdict=verdict,
                rule_id="eu_pii.art9_health.detected",
                entity_classes={"BG_EGN": 1, "PERSON_NAME": 1, "AUTH_SECRET": 1},
                payload=payload,
                tool_name="llm:chat_completions",
                model_rev="bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2",
                policy_version="eu-pii-default-0.1.0",
                latency_ms=12.5,
            )
        )

    messages: list[str] = []
    with pytest.raises(ReceiptSchemaError) as class_exc:
        writer.write(
            verdict="block",
            rule_id="eu_pii.art9_health.detected",
            entity_classes={"PERSON_NAME": CANARY_NAME, "BG_EGN": CANARY_EGN, "AUTH_SECRET": CANARY_KEY},
            payload=payload,
            tool_name="llm:chat_completions",
        )
    messages.append(str(class_exc.value))
    messages.append(repr(class_exc.value))

    with pytest.raises(ReceiptSchemaError) as verdict_exc:
        writer.write(
            verdict=CANARY_KEY,
            rule_id="eu_pii.auth_secret.detected",
            entity_classes={"AUTH_SECRET": 1},
            payload=payload,
            tool_name="llm:chat_completions",
        )
    messages.append(str(verdict_exc.value))
    messages.append(repr(verdict_exc.value))

    raw = hashlib.sha256(payload).hexdigest()
    receipt_text = writer.path.read_text(encoding="utf-8")
    blob = _snapshot(data_dir)
    captured = capsys.readouterr()
    logged = "\n".join(record.getMessage() for record in caplog.records)

    assert len(writer.read()) == len(records)
    assert writer.verify() == []
    for record in records:
        assert record["payload_sha256"] != raw
        assert raw not in json.dumps(record, ensure_ascii=False)
    assert raw not in receipt_text
    assert raw.encode("ascii") not in blob

    _assert_absent(receipt_text)
    _assert_absent(blob.decode("utf-8", errors="replace"), blob)
    _assert_absent(caplog.text)
    _assert_absent(logged)
    _assert_absent(captured.out)
    _assert_absent(captured.err)
    _assert_absent("\n".join(messages))
