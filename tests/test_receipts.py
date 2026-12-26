"""Receipt schema, HMAC, rotation, and on-disk mode tests."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import importlib
import json
import os
import re
import stat
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from eu_pii.cli import cmd_receipts
from eu_pii.receipts import (
    RECEIPT_FIELDS,
    ReceiptSchemaError,
    ReceiptWriter,
    receipt_problems,
)

_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
_ID_RE = re.compile(r"rcpt_[0-9a-f]{28}")


def _writer(directory: Path, **kwargs: Any) -> ReceiptWriter:
    made = ReceiptWriter(directory, **kwargs)
    assert made.path.is_relative_to(Path(directory).resolve())
    return made


def _write(writer: ReceiptWriter, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "verdict": "route_local",
        "rule_id": "eu_pii.art9_health.detected",
        "entity_classes": {"BG_EGN": 1, "PERSON_NAME": 1},
        "payload": b'{"text":"ok"}',
        "tool_name": "llm:chat_completions",
        "model_rev": "bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2",
        "policy_version": "eu-pii-default-0.1.0",
        "latency_ms": 19.4,
    }
    params.update(overrides)
    return writer.write(**params)


def _clone(record: dict[str, Any]) -> dict[str, Any]:
    cloned = dict(record)
    cloned["entity_classes"] = dict(record["entity_classes"])
    return cloned


def test_write_read_roundtrip(tmp_path: Path) -> None:
    writer = _writer(tmp_path, profile="clinic")
    record = _write(writer, tool_name="чат")

    assert list(record) == list(RECEIPT_FIELDS)
    assert writer.path.is_absolute()
    assert record["profile"] == "clinic"
    assert record["tool_name"] == "чат"
    assert record["verdict"] == "route_local"
    assert record["latency_ms"] == 19.4
    assert _TS_RE.fullmatch(record["ts"])
    assert _ID_RE.fullmatch(record["receipt_id"])
    assert writer.read() == [record]

    overridden = _write(writer, profile="other")
    assert overridden["profile"] == "other"
    assert [row["profile"] for row in writer.read()] == ["clinic", "other"]

    bare = _writer(tmp_path / "bare")
    omitted = bare.write(
        verdict="allow",
        rule_id="eu_pii.allow",
        entity_classes={},
        payload=b"{}",
        tool_name="tool",
    )
    assert omitted["profile"] == ""
    assert omitted["model_rev"] == ""
    assert omitted["policy_version"] == ""
    assert omitted["latency_ms"] == 0.0
    assert bare.read() == [omitted]

    line = writer.path.read_text(encoding="utf-8").splitlines()[0]
    assert "чат" in line
    assert "\\u" not in line
    assert ", " not in line
    assert ": " not in line


def test_payload_hmac_is_salted(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    payload = b'{"text":"same"}'
    first = _write(writer, payload=payload)
    second = _write(writer, payload=payload)
    assert first["payload_sha256"] == second["payload_sha256"]
    assert first["receipt_id"] != second["receipt_id"]

    other_payload = _write(writer, payload=b'{"text":"other"}')
    assert other_payload["payload_sha256"] != first["payload_sha256"]

    unsalted = hashlib.sha256(payload).hexdigest()
    assert first["payload_sha256"] != unsalted
    key = (tmp_path / "receipt_hmac.key").read_bytes()
    assert len(key) == 32
    assert first["payload_sha256"] == hmac.new(key, payload, hashlib.sha256).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", first["payload_sha256"])

    text = "име"
    via_text = _write(writer, payload=text)
    via_bytes = _write(writer, payload=text.encode("utf-8"))
    assert via_text["payload_sha256"] == via_bytes["payload_sha256"]

    other_dir = tmp_path / "other-install"
    other = _writer(other_dir)
    elsewhere = _write(other, payload=payload)
    assert elsewhere["payload_sha256"] != first["payload_sha256"]
    assert (other_dir / "receipt_hmac.key").read_bytes() != key

    mutated = bytes(byte ^ 0x5A for byte in key)
    (tmp_path / "receipt_hmac.key").write_bytes(mutated)
    after_key_change = _write(writer, payload=payload)
    assert after_key_change["payload_sha256"] != first["payload_sha256"]
    assert after_key_change["payload_sha256"] == hmac.new(mutated, payload, hashlib.sha256).hexdigest()


def test_schema_problems_name_fields_only(tmp_path: Path) -> None:
    good = _write(_writer(tmp_path))
    assert receipt_problems(good) == []

    zero_count = _clone(good)
    zero_count["entity_classes"] = {"BG_EGN": 0}
    assert receipt_problems(zero_count) == []

    extra = _clone(good)
    extra["raw_text"] = "secret-value"
    extra_text = " ".join(receipt_problems(extra))
    assert "raw_text" in extra_text
    assert "secret-value" not in extra_text

    missing = _clone(good)
    del missing["tool_name"]
    missing_text = " ".join(receipt_problems(missing))
    assert "tool_name" in missing_text
    assert good["rule_id"] not in missing_text
    assert good["payload_sha256"] not in missing_text

    for bad_count in (True, False, -1, 1.5, "1"):
        broken = _clone(good)
        broken["entity_classes"] = {"PERSON": bad_count}
        text = " ".join(receipt_problems(broken))
        assert "entity_classes" in text
        assert "PERSON" not in text
        assert "True" not in text
        assert "-1" not in text

    non_numeric = _clone(good)
    non_numeric["latency_ms"] = "slow"
    latency_text = " ".join(receipt_problems(non_numeric))
    assert "latency_ms" in latency_text
    assert "slow" not in latency_text

    boolean_latency = _clone(good)
    boolean_latency["latency_ms"] = True
    assert any("latency_ms" in problem for problem in receipt_problems(boolean_latency))

    unknown = _clone(good)
    unknown["verdict"] = "drop"
    verdict_text = " ".join(receipt_problems(unknown))
    assert "verdict" in verdict_text
    assert "drop" not in verdict_text

    nested = _clone(good)
    nested["policy_version"] = {"raw_text": "secret-value"}
    nested["tool_name"] = ["web"]
    nested["model_rev"] = b"abc"
    nested_text = " ".join(receipt_problems(nested))
    assert "policy_version" in nested_text
    assert "tool_name" in nested_text
    assert "model_rev" in nested_text
    assert "secret-value" not in nested_text
    assert "raw_text" not in nested_text
    assert "web" not in nested_text
    assert "abc" not in nested_text

    bad_rule = _clone(good)
    bad_rule["rule_id"] = 5
    rule_text = " ".join(receipt_problems(bad_rule))
    assert "rule_id" in rule_text
    assert rule_text == "invalid field 'rule_id'"


def test_write_raises_on_bad_entity_classes(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    with pytest.raises(ReceiptSchemaError) as excinfo:
        _write(writer, entity_classes={"PERSON": "Ivan"})
    message = str(excinfo.value)
    assert "entity_classes" in message
    assert "Ivan" not in message
    assert "PERSON" not in message
    assert not writer.path.exists()

    with pytest.raises(ReceiptSchemaError) as payload_exc:
        _write(writer, payload=123)
    assert "payload" in str(payload_exc.value)
    assert "123" not in str(payload_exc.value)
    assert not writer.path.exists()


def test_rotation_replaces_archive_and_starts_a_fresh_file(tmp_path: Path) -> None:
    writer = _writer(tmp_path, max_mb=0.0005)
    archive = tmp_path / "receipts.jsonl.1"
    ids: list[str] = []

    for _ in range(40):
        ids.append(_write(writer, payload=b"rotate-me")["receipt_id"])
        if archive.exists():
            break
    else:
        pytest.fail("receipts.jsonl.1 was not created")

    first_archive = archive.read_text(encoding="utf-8")
    assert ids[0] in first_archive
    assert [row["receipt_id"] for row in writer.read()] == [ids[-1]]
    assert ids[0] not in writer.path.read_text(encoding="utf-8")
    assert writer.path.read_text(encoding="utf-8").count("\n") == 1

    for _ in range(40):
        ids.append(_write(writer, payload=b"rotate-me")["receipt_id"])
        if archive.read_text(encoding="utf-8") != first_archive:
            break
    else:
        pytest.fail("receipts.jsonl.1 was not replaced")

    shifted = tmp_path / "receipts.jsonl.2"
    assert shifted.is_file()
    assert shifted.read_text(encoding="utf-8") == first_archive
    if os.name == "posix":
        assert stat.S_IMODE(shifted.stat().st_mode) == 0o600
        assert stat.S_IMODE(archive.stat().st_mode) == 0o600
        assert stat.S_IMODE(writer.path.stat().st_mode) == 0o600
    assert [row["receipt_id"] for row in writer.read()] == [ids[-1]]


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_posix_file_modes(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    data.chmod(0o755)
    writer = _writer(data)
    assert stat.S_IMODE(data.stat().st_mode) == 0o700

    _write(writer)
    assert stat.S_IMODE(writer.path.stat().st_mode) == 0o600
    writer.path.chmod(0o644)
    _write(writer)
    assert stat.S_IMODE(writer.path.stat().st_mode) == 0o600

    key = data / "receipt_hmac.key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    key.chmod(0o644)
    _write(writer)
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert stat.S_IMODE(data.stat().st_mode) == 0o700


def test_read_filters_verdict_then_applies_tail(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    assert writer.read() == []
    assert writer.verify() == []

    verdicts = ["allow", "block", "allow", "route_local", "block", "mask_and_forward"]
    for verdict in verdicts:
        _write(writer, verdict=verdict, entity_classes={})

    assert [row["verdict"] for row in writer.read()] == verdicts
    allows = writer.read(verdict="allow")
    assert [row["verdict"] for row in allows] == ["allow", "allow"]
    tailed = writer.read(verdict="allow", tail=1)
    assert [row["receipt_id"] for row in tailed] == [allows[-1]["receipt_id"]]
    assert [row["verdict"] for row in writer.read(tail=2)] == ["block", "mask_and_forward"]
    assert writer.read(verdict="block", tail=1)[0]["verdict"] == "block"
    assert writer.read(tail=0) == []


def test_verify_quotes_field_and_line_only(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    _write(writer, verdict="allow")
    _write(writer, verdict="block")
    assert writer.verify() == []

    sentinel = "SENTINEL_VALUE_do_not_echo"
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["verdict"] = sentinel
    tampered["entity_classes"] = {"PERSON": sentinel}
    tampered["raw_text"] = sentinel
    lines[1] = json.dumps(tampered, ensure_ascii=False)
    writer.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    problems = writer.verify()
    blob = "\n".join(problems)
    assert any(problem.startswith("line 2:") and "verdict" in problem for problem in problems)
    assert any("entity_classes" in problem for problem in problems)
    assert any("raw_text" in problem for problem in problems)
    assert all(not problem.startswith("line 1:") for problem in problems)
    assert sentinel not in blob
    assert "PERSON" not in blob

    archive = tmp_path / "receipts.jsonl.1"
    archive.write_text(
        json.dumps({"verdict": sentinel, "raw_text": sentinel}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    archived = writer.verify()
    archived_blob = "\n".join(archived)
    assert any(problem.startswith("receipts.jsonl.1 line 1") and "verdict" in problem for problem in archived)
    assert any("raw_text" in problem for problem in archived)
    assert sentinel not in archived_blob


def test_default_data_dir_prefers_plugin_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "from-plugin"
    calls: list[str] = []

    def plugin_data_dir(name: str) -> Path:
        calls.append(name)
        target.mkdir(parents=True, exist_ok=True)
        return target

    package = types.ModuleType("plugins")
    package.__path__ = []  # type: ignore[attr-defined]
    module = types.ModuleType("plugins.plugin_storage")
    module.plugin_data_dir = plugin_data_dir  # type: ignore[attr-defined]
    package.plugin_storage = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "plugins", package)
    monkeypatch.setitem(sys.modules, "plugins.plugin_storage", module)

    writer = ReceiptWriter()
    assert calls == ["eu-pii"]
    assert writer.path == (target / "receipts.jsonl").resolve()
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_nonfinite_or_negative_latency_is_rejected(tmp_path: Path) -> None:
    good = _write(_writer(tmp_path / "schema"))
    for value in (float("nan"), float("inf"), float("-inf"), -1, -0.01):
        broken = _clone(good)
        broken["latency_ms"] = value
        assert "invalid field 'latency_ms'" in receipt_problems(broken)

    writer = _writer(tmp_path / "write")
    _write(writer, latency_ms=1.5)
    before = writer.path.read_text(encoding="utf-8")
    assert '"latency_ms":1.5' in before
    for value in (float("nan"), float("inf"), float("-inf"), -1.0):
        with pytest.raises(ReceiptSchemaError) as excinfo:
            _write(writer, latency_ms=value)
        message = str(excinfo.value)
        assert "latency_ms" in message
        assert "NaN" not in message
        assert "Infinity" not in message
    assert writer.path.read_text(encoding="utf-8") == before
    assert writer.verify() == []

    planted = before.replace('"latency_ms":1.5', '"latency_ms":NaN')
    assert "NaN" in planted
    writer.path.write_text(planted, encoding="utf-8")
    problems = writer.verify()
    blob = "\n".join(problems)
    assert any("latency_ms" in problem for problem in problems)
    assert "NaN" not in blob

    negative = before.replace('"latency_ms":1.5', '"latency_ms":-1')
    writer.path.write_text(negative, encoding="utf-8")
    assert any("latency_ms" in problem for problem in writer.verify())


def test_empty_hmac_key_is_replaced_atomically(tmp_path: Path) -> None:
    payload = b'{"text":"ok"}'
    key_path = tmp_path / "receipt_hmac.key"
    key_path.write_bytes(b"")
    os.chmod(key_path, 0o600)

    writer = _writer(tmp_path)
    record = _write(writer, payload=payload)
    key = key_path.read_bytes()
    assert len(key) == 32
    if os.name == "posix":
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert record["payload_sha256"] == hmac.new(key, payload, hashlib.sha256).hexdigest()
    again = _write(writer, payload=payload)
    assert again["payload_sha256"] == record["payload_sha256"]
    assert list(tmp_path.glob(".receipt_hmac.key.*.tmp")) == []

    short_dir = tmp_path / "short"
    short_dir.mkdir()
    short_key = short_dir / "receipt_hmac.key"
    short_key.write_bytes(b"\x00" * 7)
    os.chmod(short_key, 0o600)
    healed = _writer(short_dir)
    row = _write(healed, payload=payload)
    healed_key = short_key.read_bytes()
    assert len(healed_key) == 32
    assert healed_key != key
    assert row["payload_sha256"] == hmac.new(healed_key, payload, hashlib.sha256).hexdigest()
    assert list(short_dir.glob(".receipt_hmac.key.*.tmp")) == []


def test_default_data_dir_falls_back_to_hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "plugins.plugin_storage", raising=False)
    monkeypatch.delitem(sys.modules, "plugins", raising=False)
    real_import = __import__

    def blocked(name: str, globals: Any = None, locals: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        if name == "plugins" or name.startswith("plugins."):
            raise ImportError(name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", blocked)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    # Import must fail closed into the env-var path; touch the module finder once.
    with pytest.raises(ImportError):
        importlib.import_module("plugins.plugin_storage")

    writer = ReceiptWriter()
    expected = (tmp_path / "hermes" / "plugin-data" / "eu-pii" / "receipts.jsonl").resolve()
    assert writer.path == expected
    if os.name == "posix":
        assert stat.S_IMODE(expected.parent.stat().st_mode) == 0o700


def test_observed_aux_bypass_is_a_valid_verdict(tmp_path: Path) -> None:
    writer = _writer(tmp_path)
    record = _write(writer, verdict="observed_aux_bypass", entity_classes={"PERSON_NAME": 1})
    assert record["verdict"] == "observed_aux_bypass"
    assert receipt_problems(record) == []
    assert writer.read(verdict="observed_aux_bypass") == [record]
    assert writer.verify() == []


def test_cli_verify_reports_malformed_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("eu_pii.receipts._default_data_dir", lambda: tmp_path)
    writer = ReceiptWriter(tmp_path)
    _write(writer, verdict="allow", entity_classes={})
    secret = "sk-live-SENTINEL-do-not-print"
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    lines.append("{not-json " + secret)
    tampered = json.loads(lines[0])
    tampered["verdict"] = secret
    lines.append(json.dumps(tampered, ensure_ascii=False))
    writer.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    code = cmd_receipts(argparse.Namespace(verify=True, tail=20, verdict=None, json=True))
    assert code == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    blob = captured.out + captured.err
    assert secret not in blob
    assert payload["receipts"] == []
    assert any(problem.startswith("line 2") for problem in payload["problems"])
    assert any(problem.startswith("line 3:") and "verdict" in problem for problem in payload["problems"])

    plain = cmd_receipts(argparse.Namespace(verify=True, tail=20, verdict=None, json=False))
    assert plain == 1
    again = capsys.readouterr()
    assert secret not in again.out + again.err
    assert "line 2" in again.err
    assert "verdict" in again.err
