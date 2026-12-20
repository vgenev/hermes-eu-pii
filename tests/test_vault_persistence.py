"""Opt-in encrypted SQLite persistence for SessionVault.

These tests use a real sqlite file under tmp_path. The default constructor
stays RAM-only and does not create a database.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import stat
import time
from pathlib import Path

import pytest

from eu_pii.gate import SessionVault

_SECRET = "eu-pii-vault-plaintext-canary-7c1e9a"


def test_ram_default_creates_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    vault = SessionVault()
    try:
        assert vault.persisted is False
        token = vault.get_or_mint("s", "PERSON", _SECRET)
        assert token == "[PERSON_1]"
        assert vault.rehydrate("s", token) == _SECRET
        listed = vault.list_sessions()
        assert [item["session_id"] for item in listed] == ["s"]
        assert listed[0]["entries"] == 1
        assert isinstance(listed[0]["last_used_at"], float)
        assert vault.entries("s") == [("[PERSON_1]", _SECRET)]
        assert list(tmp_path.iterdir()) == []
    finally:
        vault.close()
        assert vault.persisted is False


def test_round_trip_rehydrates_entries(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    first = SessionVault(db_path=db)
    try:
        assert first.persisted is True
        ada = first.get_or_mint("s1", "PERSON", "Ada Lovelace")
        mail = first.get_or_mint("s1", "EMAIL", "ada@example.com")
        time.sleep(0.01)
        alan = first.get_or_mint("s2", "PERSON", "Alan Turing")
        assert (ada, mail, alan) == ("[PERSON_1]", "[EMAIL_1]", "[PERSON_1]")
        listed = first.list_sessions()
        assert [item["session_id"] for item in listed] == ["s2", "s1"]
        by_id = {item["session_id"]: item["entries"] for item in listed}
        assert by_id == {"s1": 2, "s2": 1}
        assert listed[0]["last_used_at"] >= listed[1]["last_used_at"]
    finally:
        first.close()

    second = SessionVault(db_path=db)
    try:
        assert second.persisted is True
        assert second.list_sessions()[0]["session_id"] == "s2"
        assert second.rehydrate("s1", "[PERSON_1] [EMAIL_1]") == "Ada Lovelace ada@example.com"
        assert second.rehydrate("s2", "[PERSON_1]") == "Alan Turing"
        assert second.entries("s1") == [
            ("[EMAIL_1]", "ada@example.com"),
            ("[PERSON_1]", "Ada Lovelace"),
        ]
        assert second.get_or_mint("s1", "PERSON", "Ada Lovelace") == "[PERSON_1]"
    finally:
        second.close()


def test_numbering_continues_after_reload(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    vault = SessionVault(db_path=db)
    try:
        assert vault.get_or_mint("s1", "PERSON", "one") == "[PERSON_1]"
        assert vault.get_or_mint("s1", "PERSON", "two") == "[PERSON_2]"
    finally:
        vault.close()

    again = SessionVault(db_path=db)
    try:
        assert again.get_or_mint("s1", "PERSON", "three") == "[PERSON_3]"
        assert again.get_or_mint("s1", "PERSON", "one") == "[PERSON_1]"
    finally:
        again.close()


def test_values_are_encrypted_at_rest(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    vault = SessionVault(db_path=db)
    try:
        vault.get_or_mint("s", "PERSON", _SECRET)
    finally:
        vault.close()

    raw_secret = _SECRET.encode()
    for child in db.parent.iterdir():
        assert raw_secret not in child.read_bytes()
    assert not db.with_name(db.name + "-wal").exists()
    with sqlite3.connect(db) as conn:
        blob = conn.execute("SELECT value FROM session_entries").fetchone()
        assert blob is not None
        assert raw_secret not in bytes(blob[0])


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_db_and_dir_modes(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "vault.db"
    vault = SessionVault(db_path=db)
    try:
        vault.get_or_mint("s", "PERSON", "Ada")
    finally:
        vault.close()

    assert stat.S_IMODE(db.stat().st_mode) == 0o600
    assert stat.S_IMODE(db.parent.stat().st_mode) == 0o700
    key = db.parent / "vault.key"
    assert key.is_file()
    assert len(key.read_bytes()) == 32
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert not db.with_name(db.name + "-wal").exists()
    assert not db.with_name(db.name + "-shm").exists()


def test_evict_clear_and_purge_remove_rows(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    vault = SessionVault(db_path=db)
    try:
        vault.get_or_mint("s1", "PERSON", "Ada")
        vault.get_or_mint("s1", "EMAIL", "ada@example.com")
        vault.get_or_mint("s2", "PERSON", "Bea")
        vault.evict("s1")
    finally:
        vault.close()

    reopened = SessionVault(db_path=db)
    try:
        assert reopened.rehydrate("s1", "[PERSON_1]") == "[PERSON_1]"
        assert reopened.rehydrate("s2", "[PERSON_1]") == "Bea"
        assert reopened.purge("s2") == 1
        assert reopened.list_sessions() == []
        assert reopened.purge(None) == 0
    finally:
        reopened.close()

    gone = SessionVault(db_path=db)
    try:
        assert gone.rehydrate("s2", "[PERSON_1]") == "[PERSON_1]"
        gone.get_or_mint("s3", "PERSON", "Cara")
        gone.get_or_mint("s4", "PERSON", "Dora")
        assert gone.purge(None) == 2
        assert gone.list_sessions() == []
        gone.get_or_mint("s5", "PERSON", "Eve")
        gone.clear()
    finally:
        gone.close()

    after_clear = SessionVault(db_path=db)
    try:
        assert after_clear.rehydrate("s5", "[PERSON_1]") == "[PERSON_1]"
        assert after_clear.list_sessions() == []
    finally:
        after_clear.close()


def test_lru_drop_deletes_persisted_rows(tmp_path: Path) -> None:
    entries = tmp_path / "entries.db"
    vault = SessionVault(db_path=entries, max_entries_per_session=1)
    try:
        vault.get_or_mint("s", "PERSON", "alpha")
        vault.get_or_mint("s", "PERSON", "beta")
    finally:
        vault.close()
    again = SessionVault(db_path=entries)
    try:
        assert again.rehydrate("s", "[PERSON_1]") == "[PERSON_1]"
        assert again.rehydrate("s", "[PERSON_2]") == "beta"
    finally:
        again.close()

    sessions = tmp_path / "sessions.db"
    vault = SessionVault(db_path=sessions, max_sessions=2)
    try:
        vault.get_or_mint("a", "PERSON", "alpha")
        vault.get_or_mint("b", "PERSON", "beta")
        vault.get_or_mint("c", "PERSON", "gamma")
    finally:
        vault.close()
    again = SessionVault(db_path=sessions)
    try:
        assert again.rehydrate("a", "[PERSON_1]") == "[PERSON_1]"
        assert again.rehydrate("b", "[PERSON_1]") == "beta"
        assert again.rehydrate("c", "[PERSON_1]") == "gamma"
    finally:
        again.close()


def test_ram_ttl_deletes_persisted_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = {"t": 1000.0}
    monkeypatch.setattr("eu_pii.gate.time.monotonic", lambda: now["t"])
    db = tmp_path / "vault.db"
    vault = SessionVault(db_path=db, idle_ttl_s=10)
    try:
        assert vault.get_or_mint("s", "PERSON", "alpha") == "[PERSON_1]"
        now["t"] = 1010.0
        assert len(vault) == 0
    finally:
        vault.close()

    again = SessionVault(db_path=db, idle_ttl_s=10)
    try:
        assert again.rehydrate("s", "[PERSON_1]") == "[PERSON_1]"
    finally:
        again.close()


def test_idle_rows_are_dropped_on_load(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    vault = SessionVault(db_path=db, idle_ttl_s=3600)
    try:
        vault.get_or_mint("s", "PERSON", "stale-value")
        vault.get_or_mint("s", "PERSON", "fresh-value")
    finally:
        vault.close()

    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE session_entries SET last_used_at = ? WHERE token = ?",
            (time.time() - 100_000, "[PERSON_1]"),
        )
        conn.commit()

    revived = SessionVault(db_path=db, idle_ttl_s=3600)
    try:
        assert revived.rehydrate("s", "[PERSON_1] [PERSON_2]") == "[PERSON_1] fresh-value"
        with sqlite3.connect(db) as conn:
            left = conn.execute("SELECT token FROM session_entries").fetchall()
        assert left == [("[PERSON_2]",)]
        assert revived.entries("s") == [("[PERSON_2]", "fresh-value")]
    finally:
        revived.close()


def test_corrupt_db_path_degrades_to_memory(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    bad = tmp_path / "vault.db"
    bad.mkdir()
    caplog.set_level(logging.WARNING, logger="eu_pii.gate")
    vault = SessionVault(db_path=bad)
    try:
        assert vault.persisted is False
        token = vault.get_or_mint("s", "PERSON", _SECRET)
        assert vault.rehydrate("s", token) == _SECRET
        vault.get_or_mint("s", "PERSON", "second")
        notes = [record for record in caplog.records if record.name == "eu_pii.gate"]
        assert len(notes) == 1
        assert _SECRET not in caplog.text
    finally:
        vault.close()
