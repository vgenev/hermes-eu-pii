"""Hash chain, retention, export, and report tests for receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from eu_pii.cli import SETTINGS_DEFAULTS, cmd_export, cmd_receipts, cmd_report, main
from eu_pii.receipts import RECEIPT_FIELDS, ReceiptWriter

_SECRET = "sk-live-SENTINEL-do-not-print"


def _write(writer: ReceiptWriter, **overrides: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "verdict": "route_local",
        "rule_id": "eu_pii.art9_health.detected",
        "entity_classes": {"BG_EGN": 1},
        "payload": b'{"text":"ok"}',
        "tool_name": "llm:chat_completions",
        "model_rev": "bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2",
        "policy_version": "eu-pii-default-0.1.0",
        "latency_ms": 19.4,
    }
    params.update(overrides)
    return writer.write(**params)


def _spec_hash(record: dict[str, Any]) -> str:
    """The task's hash, written out here so the test does not call the writer helper."""
    prev = record["prev_hash"]
    body = {key: value for key, value in record.items() if key != "record_hash"}
    blob = prev + "\n" + json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _chain(directory: Path, count: int = 4) -> tuple[ReceiptWriter, list[dict[str, Any]]]:
    writer = ReceiptWriter(directory)
    verdicts = ["allow", "block", "route_local", "mask_and_forward"]
    rows = []
    for index in range(count):
        rows.append(
            _write(
                writer,
                verdict=verdicts[index % len(verdicts)],
                entity_classes={},
                tool_name=f"tool:{index}",
            )
        )
    assert writer.verify() == []
    return writer, rows


def _replace(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_fresh_chain_fields_and_reopen(tmp_path: Path) -> None:
    writer = ReceiptWriter(tmp_path, profile="clinic")
    first = _write(writer, tool_name="чат")
    assert list(first) == list(RECEIPT_FIELDS)
    assert first["prev_hash"] == ""
    assert first["record_hash"] == _spec_hash(first)
    assert writer.verify() == []
    assert writer.chain_head() == first["record_hash"]

    second = _write(writer, tool_name="чат")
    assert second["prev_hash"] == first["record_hash"]
    assert second["record_hash"] == _spec_hash(second)
    assert second["record_hash"] != first["record_hash"]
    assert writer.verify() == []

    reopened = ReceiptWriter(tmp_path)
    third = _write(reopened, tool_name="tool")
    assert third["prev_hash"] == second["record_hash"]
    assert third["record_hash"] == _spec_hash(third)
    assert reopened.verify() == []
    assert reopened.chain_head() == third["record_hash"]
    assert [row["receipt_id"] for row in reopened.read()] == [
        first["receipt_id"],
        second["receipt_id"],
        third["receipt_id"],
    ]


def test_tamper_verdict_delete_swap_genesis_and_forged_append(tmp_path: Path) -> None:
    writer, _rows = _chain(tmp_path, 4)
    original = writer.path.read_text(encoding="utf-8")

    lines = original.splitlines()
    middle = json.loads(lines[1])
    middle["verdict"] = "allow" if middle["verdict"] != "allow" else "block"
    lines[1] = json.dumps(middle, ensure_ascii=False)
    _replace(writer.path, lines)
    edited = writer.verify()
    edited_blob = "\n".join(edited)
    assert any(problem.startswith("line 2") and "record_hash" in problem for problem in edited)
    assert all(not problem.startswith("line 1") for problem in edited)
    assert middle["verdict"] not in edited_blob

    lines = original.splitlines()
    del lines[1]
    _replace(writer.path, lines)
    deleted = writer.verify()
    assert any(problem.startswith("line 2") and "prev_hash" in problem for problem in deleted)

    lines = original.splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    _replace(writer.path, lines)
    swapped = writer.verify()
    assert any("prev_hash" in problem for problem in swapped)

    lines = original.splitlines()
    first = json.loads(lines[0])
    first["verdict"] = "allow" if first["verdict"] != "allow" else "block"
    lines[0] = json.dumps(first, ensure_ascii=False)
    _replace(writer.path, lines)
    genesis = writer.verify()
    assert any(problem.startswith("line 1") and "record_hash" in problem for problem in genesis)
    assert first["verdict"] not in "\n".join(genesis)

    lines = original.splitlines()
    forged = "b" * 64
    lines.append(
        json.dumps(
            {"verdict": _SECRET, "prev_hash": "0" * 64, "record_hash": forged},
            ensure_ascii=False,
        )
    )
    _replace(writer.path, lines)
    appended = writer.verify()
    appended_blob = "\n".join(appended)
    assert any(problem.startswith("line 5") for problem in appended)
    assert _SECRET not in appended_blob
    assert forged not in appended_blob


def test_lines_without_hash_fields_are_schema_invalid(tmp_path: Path) -> None:
    writer = ReceiptWriter(tmp_path)
    good = _write(writer, entity_classes={})
    stale = dict(good)
    del stale["prev_hash"]
    del stale["record_hash"]
    writer.path.write_text(json.dumps(stale, ensure_ascii=False) + "\n", encoding="utf-8")
    problems = writer.verify()
    blob = "\n".join(problems)
    assert any("missing" in problem and "prev_hash" in problem for problem in problems)
    assert any("missing" in problem and "record_hash" in problem for problem in problems)
    assert good["record_hash"] not in blob
    assert good["payload_sha256"] not in blob


def test_non_positive_max_mb_does_not_rotate(tmp_path: Path) -> None:
    writer = ReceiptWriter(tmp_path, max_mb=0)
    for _ in range(4):
        _write(writer, payload=b"x" * 400, entity_classes={})
    assert not (tmp_path / "receipts.jsonl.1").exists()
    assert len(writer.read()) == 4
    assert writer.verify() == []


def test_retention_drops_archives_beyond_keep_and_keeps_the_chain(tmp_path: Path) -> None:
    writer = ReceiptWriter(tmp_path, max_mb=0.00001, keep=3)
    rows = [_write(writer, payload=b"r" * 80, entity_classes={}) for _ in range(6)]
    assert (tmp_path / "receipts.jsonl.1").is_file()
    assert (tmp_path / "receipts.jsonl.2").is_file()
    assert (tmp_path / "receipts.jsonl.3").is_file()
    assert not (tmp_path / "receipts.jsonl.4").exists()
    assert writer.verify() == []

    surviving = writer.read_chain()
    assert [row["receipt_id"] for row in surviving] == [row["receipt_id"] for row in rows[2:]]
    assert rows[2]["prev_hash"] == rows[1]["record_hash"]
    assert rows[2]["prev_hash"] != ""
    for earlier, later in zip(surviving, surviving[1:]):
        assert later["prev_hash"] == earlier["record_hash"]
    assert writer.chain_head() == rows[-1]["record_hash"]

    blob = "\n".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("receipts.jsonl*"))
    assert rows[0]["receipt_id"] not in blob
    assert rows[1]["receipt_id"] not in blob
    assert rows[2]["receipt_id"] in blob


def test_cli_verify_reports_a_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("eu_pii.receipts._default_data_dir", lambda: tmp_path)
    writer = ReceiptWriter(tmp_path)
    _write(writer, verdict="allow", entity_classes={})
    _write(writer, verdict="block", entity_classes={})
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["verdict"] = "allow"
    lines[1] = json.dumps(row, ensure_ascii=False)
    _replace(writer.path, lines)

    code = cmd_receipts(argparse.Namespace(verify=True, tail=20, verdict=None, json=True))
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["receipts"] == []
    assert any("record_hash" in problem and problem.startswith("line 2") for problem in payload["problems"])


def _run_verifier(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(directory / "verify_audit.py"), str(directory)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_export_zip_roundtrip_and_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("eu_pii.receipts._default_data_dir", lambda: tmp_path)
    stamps = [
        "2026-05-01T00:00:00.000Z",
        "2026-05-02T00:00:00.000Z",
        "2026-05-03T00:00:00.000Z",
    ]
    pending = list(stamps)

    def clock() -> str:
        return pending.pop(0)

    monkeypatch.setattr("eu_pii.receipts._utc_timestamp", clock)
    writer = ReceiptWriter(tmp_path, max_mb=0.00001, keep=3)
    specs = [
        ("allow", "eu_pii.allow", "policy-a", "model-a"),
        ("block", "eu_pii.model_missing.fail_closed", "policy-a", "model-b"),
        ("route_local", "eu_pii.route", "policy-b", "model-a"),
    ]
    rows = [
        _write(
            writer,
            verdict=verdict,
            rule_id=rule_id,
            policy_version=policy,
            model_rev=model,
            entity_classes={},
            payload=b"r" * 80,
        )
        for verdict, rule_id, policy, model in specs
    ]
    assert pending == []
    assert list(tmp_path.glob("receipts.jsonl.*"))
    assert writer.verify() == []
    assert len(writer.read_chain()) == 3

    zip_path = tmp_path / "audit.zip"
    code = cmd_export(argparse.Namespace(since=None, until=None, out=str(zip_path), json=True))
    assert code == 0
    manifest_out = json.loads(capsys.readouterr().out)
    assert manifest_out["total_records"] == 3
    assert manifest_out["chain_ok"] is True
    assert manifest_out["problems"] == []
    assert manifest_out["chain_head"] == rows[-1]["record_hash"]
    assert manifest_out["first_ts"] == rows[0]["ts"]
    assert manifest_out["last_ts"] == rows[-1]["ts"]
    assert manifest_out["plugin_version"] == "0.1.0"
    assert manifest_out["verdicts"] == {"allow": 1, "block": 1, "route_local": 1}
    assert manifest_out["policy_versions"] == ["policy-a", "policy-b"]
    assert manifest_out["model_revs"] == ["model-a", "model-b"]

    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        assert set(archive.namelist()) == {"receipts.jsonl", "manifest.json", "verify_audit.py"}
        archive.extractall(extracted)
    script = (extracted / "verify_audit.py").read_text(encoding="utf-8")
    assert "eu_pii" not in script
    assert "import hashlib" in script
    packed = json.loads((extracted / "manifest.json").read_text(encoding="utf-8"))
    assert packed["total_records"] == manifest_out["total_records"]
    assert packed["verdicts"] == manifest_out["verdicts"]
    assert packed["chain_head"] == rows[-1]["record_hash"]

    verified = _run_verifier(extracted)
    assert verified.returncode == 0
    assert verified.stdout.strip() == "OK"

    receipt_lines = (extracted / "receipts.jsonl").read_text(encoding="utf-8").splitlines()
    tampered = json.loads(receipt_lines[1])
    tampered["verdict"] = _SECRET
    receipt_lines[1] = json.dumps(tampered, ensure_ascii=False)
    _replace(extracted / "receipts.jsonl", receipt_lines)
    broken = _run_verifier(extracted)
    assert broken.returncode == 1
    assert "line" in (broken.stdout + broken.stderr)
    assert _SECRET not in broken.stdout + broken.stderr

    tail = tmp_path / "tail.zip"
    sliced = cmd_export(
        argparse.Namespace(since=rows[1]["ts"], until=None, out=str(tail), json=True)
    )
    assert sliced == 0
    tail_manifest = json.loads(capsys.readouterr().out)
    assert tail_manifest["total_records"] == 2
    assert tail_manifest["first_ts"] == rows[1]["ts"]
    assert tail_manifest["last_ts"] == rows[-1]["ts"]
    assert tail_manifest["chain_ok"] is True
    tail_dir = tmp_path / "tail"
    with zipfile.ZipFile(tail) as archive:
        archive.extractall(tail_dir)
    tail_check = _run_verifier(tail_dir)
    assert tail_check.returncode == 0
    assert tail_check.stdout.strip() == "OK"

    source_lines = writer.path.read_text(encoding="utf-8").splitlines()
    forged = json.loads(source_lines[-1])
    forged["verdict"] = _SECRET
    source_lines[-1] = json.dumps(forged, ensure_ascii=False)
    _replace(writer.path, source_lines)
    refused_path = tmp_path / "refused.zip"
    refused = cmd_export(argparse.Namespace(since=None, until=None, out=str(refused_path), json=True))
    assert refused == 1
    assert not refused_path.exists()
    captured = capsys.readouterr()
    assert _SECRET not in captured.out + captured.err
    body = json.loads(captured.out)
    assert body["ok"] is False
    assert body["chain_ok"] is False
    assert body["problems"]


def test_report_counts_and_month_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    times = [
        "2026-03-01T08:00:00.000Z",
        "2026-03-02T09:00:00.000Z",
        "2026-04-04T10:00:00.000Z",
    ]
    pending = list(times)

    def clock() -> str:
        return pending.pop(0)

    monkeypatch.setattr("eu_pii.receipts._utc_timestamp", clock)
    monkeypatch.setattr("eu_pii.receipts._default_data_dir", lambda: tmp_path)
    writer = ReceiptWriter(tmp_path)
    _write(writer, verdict="allow", rule_id="eu_pii.allow", tool_name="tool:alpha", entity_classes={})
    _write(
        writer,
        verdict="block",
        rule_id="eu_pii.model_missing.fail_closed",
        tool_name="tool:alpha",
        entity_classes={},
    )
    _write(
        writer,
        verdict="mask_and_forward",
        rule_id="eu_pii.mask",
        tool_name="tool:beta",
        entity_classes={},
    )
    assert pending == []
    assert writer.verify() == []

    code = cmd_report(argparse.Namespace(month=None, since=None, until=None, json=True))
    assert code == 0
    body = json.loads(capsys.readouterr().out)
    assert body["total"] == 3
    assert body["fail_closed"] == 1
    assert body["verdicts"] == {"allow": 1, "block": 1, "mask_and_forward": 1}
    assert body["rules"] == {
        "eu_pii.allow": 1,
        "eu_pii.model_missing.fail_closed": 1,
        "eu_pii.mask": 1,
    }
    assert body["tools"] == {"tool:alpha": 2, "tool:beta": 1}
    assert body["days"] == {"2026-03-01": 1, "2026-03-02": 1, "2026-04-04": 1}
    assert body["first_ts"] == times[0]
    assert body["last_ts"] == times[2]
    assert body["chain_ok"] is True
    assert body["problems"] == []

    month_code = cmd_report(argparse.Namespace(month="2026-03", since=None, until=None, json=True))
    assert month_code == 0
    narrowed = json.loads(capsys.readouterr().out)
    assert narrowed["total"] == 2
    assert narrowed["fail_closed"] == 1
    assert narrowed["verdicts"] == {"allow": 1, "block": 1}
    assert "eu_pii.mask" not in narrowed["rules"]
    assert narrowed["days"] == {"2026-03-01": 1, "2026-03-02": 1}
    assert narrowed["first_ts"] == times[0]
    assert narrowed["last_ts"] == times[1]

    since_code = cmd_report(argparse.Namespace(month=None, since=times[2], until=times[2], json=True))
    assert since_code == 0
    only = json.loads(capsys.readouterr().out)
    assert only["total"] == 1
    assert only["verdicts"] == {"mask_and_forward": 1}
    assert only["first_ts"] == times[2]
    assert only["last_ts"] == times[2]

    human = cmd_report(argparse.Namespace(month="2026-03", since=None, until=None, json=False))
    assert human == 0
    text = capsys.readouterr().out
    assert "total=2" in text
    assert "fail_closed=1" in text
    assert "eu_pii.model_missing.fail_closed=1" in text
    assert "tool:alpha=2" in text
    assert "2026-04-04" not in text


def test_commands_and_keep_default(capsys: pytest.CaptureFixture[str]) -> None:
    assert SETTINGS_DEFAULTS["receipts_keep"] == 12
    assert main(["--help"]) == 0
    overview = capsys.readouterr().out
    assert "export" in overview
    assert "report" in overview
    assert main(["export", "--help"]) == 0
    export_help = capsys.readouterr().out
    assert "--since" in export_help
    assert "--until" in export_help
    assert "--out" in export_help
    assert main(["report", "--help"]) == 0
    report_help = capsys.readouterr().out
    assert "--month" in report_help
    assert "--since" in report_help
    assert "--json" in report_help


def test_report_rejects_a_bad_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("eu_pii.receipts._default_data_dir", lambda: tmp_path)
    code = cmd_report(argparse.Namespace(month="2026-13", since=None, until=None, json=False))
    assert code == 2
    assert "invalid --month" in capsys.readouterr().err
