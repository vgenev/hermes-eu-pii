"""Tier 1 checksum and pattern tests (DESIGN-v0.1.md §7.1)."""

from __future__ import annotations

import base64
import json
import time

import pytest

from eu_pii import tier1
from eu_pii.types import PLACEHOLDER_RE

_CLASSES = {
    "AUTH_SECRET",
    "PAYMENT_CARD_SECURITY",
    "BG_EGN",
    "BANK_ACCOUNT_IDENTIFIER",
    "PAYMENT_CARD",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IP_ADDRESS",
}

# DESIGN-v0.1.md writes "054215123X"; the mod-11 digit of 054215123 is 5.
_EGN_20XX = "0542151235"
_BG_IBAN = "BG80BNBG96611020345678"
_BG_IBAN_SPACED = "BG80 BNBG 9661 1020 3456 78"
_BG_IBAN_HYPHEN = "BG80-BNBG-9661-1020-3456-78"
_DE_IBAN = "DE89370400440532013000"
_FR_IBAN = "FR1420041010050500013M02606"
_PL_IBAN = "PL61109010140000071219812874"
_CARD_16 = "4111111111111111"
_CARD_13 = "4222222222222"
_CARD_15 = "378282246310005"
_CARD_19 = "6212345678901234569"
_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIBOgIBAAJBALRiMLAHudeSA\n"
    "-----END RSA PRIVATE KEY-----"
)


def scan(text: str) -> list:
    spans = tier1.find_spans(text)
    assert spans == sorted(spans, key=lambda span: (span.start, span.end))
    for prev, nxt in zip(spans, spans[1:]):
        assert prev.end <= nxt.start
    for span in spans:
        assert span.entity_class in _CLASSES
        assert span.tier == 1
        assert span.confidence == 1.0
        assert 0 <= span.start < span.end <= len(text)
    return spans


def hits(text: str) -> list[tuple[str, str]]:
    return [(span.entity_class, text[span.start : span.end]) for span in scan(text)]


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _jwt(header: dict, payload: dict | None = None) -> str:
    body = {"sub": "1"} if payload is None else payload
    return ".".join(
        (
            _b64url(json.dumps(header, separators=(",", ":")).encode()),
            _b64url(json.dumps(body, separators=(",", ":")).encode()),
            _b64url(b"sig"),
        )
    )


@pytest.mark.parametrize(
    "egn",
    [
        pytest.param("8001010008", id="19xx"),
        pytest.param("8001010040", id="check-digit-10-maps-to-0"),
        pytest.param(_EGN_20XX, id="20xx"),
        pytest.param("0042290000", id="20xx-leap-day"),
        pytest.param("7521010009", id="18xx"),
    ],
)
def test_valid_egn_values(egn: str) -> None:
    assert tier1.is_valid_egn(egn)
    assert hits(f"n {egn} n") == [("BG_EGN", egn)]


def test_impossible_egn_date_and_wrong_check_digit() -> None:
    # 2342290005 decodes as 2023-02-29, which is not a real day.
    assert not tier1.is_valid_egn("2342290005")
    assert not tier1.is_valid_egn("8001010007")
    assert not tier1.is_valid_egn("0542151236")
    assert not tier1.is_valid_egn("054215123X")
    assert not tier1.is_valid_egn("800101 0008")
    assert scan("dob 2342290005 egn 8001010007") == []


def test_timestamp_and_phone_are_not_egn() -> None:
    assert not tier1.is_valid_egn("1734688800")
    assert not tier1.is_valid_egn("0888123456")
    text = "ts 1734688800 call 0888123456"
    assert hits(text) == [("PHONE_NUMBER", "0888123456")]


def test_egn_is_not_a_substring_of_a_longer_digit_run() -> None:
    assert scan("ref 180010100084") == []


@pytest.mark.parametrize(
    "iban",
    [_BG_IBAN, _BG_IBAN_SPACED, _BG_IBAN_HYPHEN, _DE_IBAN, _FR_IBAN, _PL_IBAN],
)
def test_valid_ibans(iban: str) -> None:
    assert tier1.is_valid_iban(iban)
    assert hits(f"pay {iban}.") == [("BANK_ACCOUNT_IDENTIFIER", iban)]


def test_iban_helper_strips_separators_and_uppercases() -> None:
    assert tier1.is_valid_iban(_BG_IBAN.lower())
    assert tier1.is_valid_iban("BG80  BNBG  9661  1020  3456  78")
    assert not tier1.is_valid_iban("BG80BNBG9661102034567")
    assert not tier1.is_valid_iban("XX80BNBG96611020345678")


def test_corrupted_iban_check_digit_is_not_a_match() -> None:
    assert not tier1.is_valid_iban("BG81BNBG96611020345678")
    assert scan("pay BG81BNBG96611020345678.") == []
    assert scan("pay BG81 BNBG 9661 1020 3456 78.") == []


def test_luhn_bounds_and_constant_digits() -> None:
    assert tier1.luhn_valid(_CARD_16)
    assert tier1.luhn_valid(_CARD_13)
    assert tier1.luhn_valid(_CARD_15)
    assert tier1.luhn_valid(_CARD_19)
    assert not tier1.luhn_valid("4111111111111112")
    assert not tier1.luhn_valid("411111111111")
    assert not tier1.luhn_valid("41111111111111111111")
    assert not tier1.luhn_valid("4111 1111 1111 1111")
    assert tier1.luhn_valid("0" * 16)
    assert scan("0000000000000000") == []
    assert scan("0000-0000-0000-0000") == []
    assert scan("4111111111111112") == []
    assert scan("4" + "1" * 19) == []


@pytest.mark.parametrize(
    "raw",
    [
        _CARD_16,
        _CARD_13,
        _CARD_19,
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "3782 822463 10005",
    ],
)
def test_valid_cards(raw: str) -> None:
    assert hits(f"pan {raw} ok") == [("PAYMENT_CARD", raw)]


def test_mixed_card_separators_are_rejected() -> None:
    assert scan("4111 1111-1111 1111") == []


@pytest.mark.parametrize(
    "text, pan",
    [
        ("4111 1111 1111 1111 12/28", "4111 1111 1111 1111"),
        ("4111-1111-1111-1111 12/28", "4111-1111-1111-1111"),
        ("4111 1111 1111 1111 123", "4111 1111 1111 1111"),
    ],
)
def test_card_followed_by_expiry_or_cvv_keeps_the_pan(text: str, pan: str) -> None:
    assert hits(text) == [("PAYMENT_CARD", pan)]


def test_non_luhn_run_with_expiry_or_cvv_is_not_a_card() -> None:
    assert scan("4111 1111 1111 1112 12/28") == []
    assert scan("4111 1111 1111 1112 123") == []
    assert scan("4111 1111 1111 1111 1111") == []


@pytest.mark.parametrize(
    "text, digits",
    [
        ("CVV: 123", "123"),
        ("cvc=1234", "1234"),
        ("cvv2 999", "999"),
        ("cvv123", "123"),
        ("security code: 123", "123"),
        ("Security Code = 4321", "4321"),
    ],
)
def test_cvv_label_captures_digits_only(text: str, digits: str) -> None:
    assert hits(text) == [("PAYMENT_CARD_SECURITY", digits)]


@pytest.mark.parametrize(
    "text",
    ["order 12345", "pin 123", "cvv 12", "cvv 123456", "the code is 123", "cvv12345"],
)
def test_cvv_does_not_fire_on_random_numbers(text: str) -> None:
    assert scan(text) == []


def test_card_and_cvv_are_both_reported() -> None:
    text = "pan 4111111111111111 cvv 123"
    assert hits(text) == [
        ("PAYMENT_CARD", "4111111111111111"),
        ("PAYMENT_CARD_SECURITY", "123"),
    ]


def test_jwt_requires_alg_in_decoded_header() -> None:
    good = _jwt({"alg": "HS256", "typ": "JWT"})
    no_alg = _jwt({"typ": "JWT"}, {"alg": "HS256", "sub": "1"})
    assert hits(f"tok {good} end") == [("AUTH_SECRET", good)]
    assert scan(f"tok {no_alg} end") == []
    assert scan("noise aaaa.bbbb.cccc end") == []
    assert scan("version 1.2.3 only") == []


@pytest.mark.parametrize(
    "token",
    [
        "sk-" + "a" * 20,
        "sk-proj-" + "a" * 20,
        "sk-ant-api03-" + "b" * 20,
        "github_pat_" + "a" * 22,
        "ghp_" + "A" * 36,
        "gho_" + "B" * 36,
        "ghu_" + "C" * 36,
        "ghs_" + "D" * 36,
        "ghr_" + "E" * 36,
        "AKIAIOSFODNN7EXAMPLE",
        "AIza" + "0" * 35,
        "xoxb-1234567890-abcdefghij",
        "xoxp-1234567890-abcdefghij",
        "xoxa-1234567890-abcdefghij",
        "xoxr-1234567890-abcdefghij",
        "xoxs-1234567890-abcdefghij",
        "sk_live_" + "c" * 24,
    ],
)
def test_vendor_secret_prefixes(token: str) -> None:
    assert hits(f"export TOKEN={token}\n") == [("AUTH_SECRET", token)]


@pytest.mark.parametrize("token", ["sk-short", "ghp_notlong", "AKIA_short", "AIzaShort"])
def test_short_prefixes_are_not_secrets(token: str) -> None:
    assert scan(f"value {token} end") == []


def test_bearer_span_is_the_token() -> None:
    token = "ya29.super-secret"
    text = f"Authorization: Bearer {token}"
    assert hits(text) == [("AUTH_SECRET", token)]
    quoted = f'"Authorization": "Bearer {token}"'
    assert hits(quoted) == [("AUTH_SECRET", token)]
    assert scan("Authorization: Basic dXNlcjpwYXNz") == []


def test_bearer_jwt_is_one_secret_span() -> None:
    token = _jwt({"alg": "none"})
    text = f"Authorization: Bearer {token}"
    assert hits(text) == [("AUTH_SECRET", token)]


def test_pem_private_key_block_and_header() -> None:
    assert hits(f"\n{_PEM}\n") == [("AUTH_SECRET", _PEM)]
    header = "-----BEGIN OPENSSH PRIVATE KEY-----"
    assert hits(f"k {header} end") == [("AUTH_SECRET", header)]
    public = "-----BEGIN PUBLIC KEY-----\nMIIB\n-----END PUBLIC KEY-----"
    assert scan(public) == []


def test_placeholder_drops_overlapping_span_only() -> None:
    text = (
        "-----BEGIN PRIVATE KEY-----\n"
        "[SECRET_1]\n"
        "MIIBOgIBAAJBALRi\n"
        "-----END PRIVATE KEY-----\n"
        "ada@example.com"
    )
    spans = scan(text)
    placeholder = PLACEHOLDER_RE.search(text)
    assert placeholder is not None
    for span in spans:
        assert span.end <= placeholder.start() or placeholder.end() <= span.start
    assert ("EMAIL_ADDRESS", "ada@example.com") in hits(text)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("mail ada@example.com.", [("EMAIL_ADDRESS", "ada@example.com")]),
        (
            "to first.last+tag@sub.example.co.uk now",
            [("EMAIL_ADDRESS", "first.last+tag@sub.example.co.uk")],
        ),
        ("write admin@10.1.2.3.com today", [("EMAIL_ADDRESS", "admin@10.1.2.3.com")]),
    ],
)
def test_email_positives(text: str, expected: list[tuple[str, str]]) -> None:
    assert hits(text) == expected


@pytest.mark.parametrize("text", ["ada@localhost", "not-an-email", "ada@.com", "@example.com", "plain"])
def test_email_negatives(text: str) -> None:
    assert scan(text) == []


def test_enclosing_iban_beats_inner_egn() -> None:
    text = "Pay NL89ABNA8001010008 today"
    assert hits(text) == [("BANK_ACCOUNT_IDENTIFIER", "NL89ABNA8001010008")]


def test_enclosing_email_beats_inner_egn() -> None:
    text = "mail 8001010008@example.com now"
    assert hits(text) == [("EMAIL_ADDRESS", "8001010008@example.com")]


@pytest.mark.parametrize(
    "number",
    [
        "+359888123456",
        "+359 88 812 3456",
        "+1 (202) 555-0199",
        "+44 20 7946 0958",
        "00359888123456",
        "0888123456",
        "0888 123 456",
        "02 912 3456",
        "029123456",
    ],
)
def test_phone_positives(number: str) -> None:
    assert hits(f"call {number} now") == [("PHONE_NUMBER", number)]


def test_phone_negatives_include_bare_years() -> None:
    assert scan("born in 1999 and 2024, ref 12345") == []
    assert scan("ext 1234") == []


def test_phone_stops_at_newline_and_rejects_dotted_numbers() -> None:
    assert hits("ул. Шипка 14\n+359 888 123 456") == [("PHONE_NUMBER", "+359 888 123 456")]
    assert hits("+359 888 123 456\n1000 София") == [("PHONE_NUMBER", "+359 888 123 456")]
    assert scan("p = 0.12345678") == []
    assert scan("01.02.2026 14:30") == []
    assert scan("Sofia +42.6977082") == []


def test_cyrillic_context_keeps_egn_and_phone() -> None:
    text = "Пациент ЕГН 8001010008, тел. 0888123456."
    assert hits(text) == [("BG_EGN", "8001010008"), ("PHONE_NUMBER", "0888123456")]


@pytest.mark.parametrize(
    "ip",
    ["8.8.8.8", "192.0.2.10", "203.0.113.4", "::1", "2001:db8::1", "fe80::1", "::ffff:192.0.2.1"],
)
def test_ip_positives(ip: str) -> None:
    assert hits(f"src {ip} dst") == [("IP_ADDRESS", ip)]


@pytest.mark.parametrize(
    "text",
    ["route 999.1.1.1 now", "bad 256.1.1.1", "short 192.168.1", "long 192.168.1.1.1", "use std::vector"],
)
def test_ip_negatives(text: str) -> None:
    assert scan(text) == []


def test_bare_unspecified_ipv6_is_not_an_address() -> None:
    assert scan("foo :: bar") == []


def test_sentence_final_ip_keeps_the_address() -> None:
    assert hits("seen 8.8.8.8.") == [("IP_ADDRESS", "8.8.8.8")]
    assert hits("seen 2001:db8::1.") == [("IP_ADDRESS", "2001:db8::1")]


def test_spans_are_sorted_and_non_overlapping() -> None:
    text = "ip 8.8.8.8 mail ada@example.com card 4111111111111111 egn 8001010008"
    assert [span.entity_class for span in scan(text)] == [
        "IP_ADDRESS",
        "EMAIL_ADDRESS",
        "PAYMENT_CARD",
        "BG_EGN",
    ]


def test_secret_containing_an_email_is_one_span() -> None:
    text = "leak sk-4111111111111111user@example.com please"
    spans = scan(text)
    assert len(spans) == 1
    assert spans[0].entity_class == "AUTH_SECRET"
    assert "@" not in text[spans[0].start : spans[0].end]
    assert "4111111111111111" in text[spans[0].start : spans[0].end]


def test_two_kilobyte_payload_stays_under_a_second() -> None:
    token = _jwt({"alg": "HS256", "typ": "JWT"})
    chunk = (
        "Customer ada.lovelace@example.com called +359 88 812 3456 from 203.0.113.4. "
        "EGN 8001010008 IBAN BG80 BNBG 9661 1020 3456 78 card 4111 1111 1111 1111 "
        f"cvv 123 key sk-proj-{'a' * 24} jwt {token} ref 1734688800.\n"
    )
    payload = chunk * max(1, 2000 // len(chunk))
    assert 1500 <= len(payload) <= 4096
    found = {span.entity_class for span in scan(payload)}
    assert {
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "IP_ADDRESS",
        "BG_EGN",
        "BANK_ACCOUNT_IDENTIFIER",
        "PAYMENT_CARD",
        "PAYMENT_CARD_SECURITY",
        "AUTH_SECRET",
    } <= found
    started = time.perf_counter()
    for _ in range(100):
        tier1.find_spans(payload)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"{elapsed:.3f}s for 100 scans of {len(payload)} chars"
