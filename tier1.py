"""Tier 1: deterministic regex + checksum detection (pure Python, no model, no network).

Classes detected here (DESIGN-v0.1.md §3.1). A span that strictly encloses another
wins, so an IBAN or email is not replaced by a checksum hit inside it. An
``AUTH_SECRET`` is not discarded that way: a weaker span that encloses it is
dropped instead. Otherwise the stronger class wins on a partial overlap:
    AUTH_SECRET > PAYMENT_CARD_SECURITY > BG_EGN > BANK_ACCOUNT_IDENTIFIER >
    PAYMENT_CARD > EMAIL_ADDRESS > PHONE_NUMBER > IP_ADDRESS

Digit classes use ASCII ``[0-9]``. These identifiers are ASCII; a Unicode digit
class would also accept non-decimal numerals.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import re
from datetime import date

from .types import DetectedSpan, PLACEHOLDER_RE

__all__ = ["find_spans", "is_valid_egn", "is_valid_iban", "luhn_valid"]

_PRIORITY_ORDER = (
    "AUTH_SECRET",
    "PAYMENT_CARD_SECURITY",
    "BG_EGN",
    "BANK_ACCOUNT_IDENTIFIER",
    "PAYMENT_CARD",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IP_ADDRESS",
)
_PRIORITY = {name: rank for rank, name in enumerate(_PRIORITY_ORDER)}

# ISO 13616 / SWIFT IBAN Registry lengths (compact form, no separators).
_IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28,
    "CZ": 24, "DE": 22, "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24,
    "FI": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18,
    "GR": 27, "GT": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23,
    "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32,
    "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22,
    "MK": 19, "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24,
    "SC": 31, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "ST": 25, "SV": 28,
    "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
}
_IBAN_COMPACT_RE = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]+")
_IBAN_HEAD_RE = re.compile(r"\b[A-Z]{2}[0-9]{2}")

_EGN_WEIGHTS = (2, 4, 8, 5, 10, 9, 7, 3, 6)
_EGN_RE = re.compile(r"(?<![0-9])[0-9]{10}(?![0-9])")

# 13+ digits, groups split by one space or hyphen. ``_find_cards`` peels a
# trailing expiry or CVV so those digits are not swallowed into the PAN.
_CARD_RUN_RE = re.compile(r"(?<![0-9])[0-9](?:[0-9]|[ -][0-9]){12,}")
_EXPIRY_AFTER_RE = re.compile(r"/[0-9]{2}(?:[0-9]{2})?(?![0-9])")

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9][A-Za-z0-9._%+\-]{0,63}"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9\-])"
)

# Spaces and hyphens only: newline, "." and "/" are not separators and do not join
# a phone to the previous or next line. Groups stay a realistic length — BG mobile
# 08X (10 digits), Sofia 02 (9), international +CC / 00 with 2–4 digit groups.
# Parentheses wrap one NANP group, as in "+1 (202) 555-0199".
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9.+])"
    r"(?<![0-9][ .\-/()])"
    r"(?:"
    r"\+[0-9]{8,15}"
    r"|\+[0-9]{1,3}(?:[ \-]\([0-9]{2,4}\)|[ \-][0-9]{2,4}){2,5}"
    r"|00[0-9]{8,13}"
    r"|08[0-9]{8}"
    r"|08[0-9]{2}[ \-][0-9]{3}[ \-][0-9]{3}"
    r"|08[0-9][ \-][0-9]{3}[ \-][0-9]{4}"
    r"|02[0-9]{7}"
    r"|02[ \-][0-9]{3}[ \-][0-9]{4}"
    r")"
    r"(?![0-9])"
    r"(?![ .\-/]+[0-9])"
)

_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
_IPV4_RE = re.compile(rf"(?<![0-9.])(?:{_OCTET}\.){{3}}{_OCTET}(?![0-9])(?!\.[0-9])")
# ``(?!::(?![0-9A-Fa-f:.]))`` rejects the bare unspecified address ``::`` (two empty
# groups). A real address still needs an explicit hex group, so ``::1`` matches.
_IPV6_RE = re.compile(
    r"(?<![A-Za-z0-9:])"
    r"(?!::(?![0-9A-Fa-f:.]))"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}"
    r"(?:[0-9A-Fa-f]{0,4}|(?:[0-9]{1,3}\.){3}[0-9]{1,3})"
    r"(?![A-Za-z0-9:])(?!\.[0-9A-Fa-f])"
)

_SECRET_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-ant-[A-Za-z0-9_\-]{16,}"
    r"|sk-[A-Za-z0-9_\-]{20,}"
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}"
    r"|AKIA[0-9A-Z]{16}(?![0-9A-Z])"
    r"|AIza[0-9A-Za-z_\-]{35,}"
    r"|xox[baprs]-[0-9A-Za-z\-]{10,}"
    r"|sk_live_[0-9A-Za-z]{16,}"
    r")"
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN[ \t]+(?:[A-Z0-9]+[ \t]+)*PRIVATE[ \t]+KEY-----"
    r"[\s\S]{0,8192}?"
    r"-----END[ \t]+(?:[A-Z0-9]+[ \t]+)*PRIVATE[ \t]+KEY-----",
    re.IGNORECASE,
)
_PEM_HEADER_RE = re.compile(
    r"-----BEGIN[ \t]+(?:[A-Z0-9]+[ \t]+)*PRIVATE[ \t]+KEY-----",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(
    r"(?<![A-Za-z0-9])authorization\"?\s*:\s*\"?\s*bearer\s+([A-Za-z0-9\-._~+/=]{8,})",
    re.IGNORECASE,
)
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])"
    r"([A-Za-z0-9_\-]{4,}={0,2})\.([A-Za-z0-9_\-]{4,}={0,2})\.([A-Za-z0-9_\-]{4,}={0,2})"
    r"(?![A-Za-z0-9_\-=])"
)
_CVV_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:cvv2|cvv|cvc|security\s+code)"
    r"\s*[:=]?\s*"
    r"([0-9]{3,4})"
    r"(?![0-9])",
    re.IGNORECASE,
)


def find_spans(text: str) -> list[DetectedSpan]:
    """Return every Tier-1 span in ``text``, sorted by ``(start, end)``.

    Every returned span carries ``tier=1`` and ``confidence=1.0``. Spans do not overlap.
    A span that strictly contains another is kept, so the characters around an inner
    hit are not left in the clear. An ``AUTH_SECRET`` keeps that priority even when a
    weaker pattern encloses it. Any other partial overlap keeps the stronger class.
    """
    if not text:
        return []
    # Placeholder hits are removed before priority resolution, so a masked region cannot
    # suppress a real neighbour that does not itself touch the placeholder.
    placeholders = [(m.start(), m.end()) for m in PLACEHOLDER_RE.finditer(text)]
    spans: list[DetectedSpan] = []
    spans.extend(_find_secrets(text))
    spans.extend(_find_cvv(text))
    spans.extend(_find_egn(text))
    spans.extend(_find_ibans(text))
    spans.extend(_find_cards(text))
    spans.extend(_find_emails(text))
    spans.extend(_find_phones(text))
    spans.extend(_find_ips(text))
    if placeholders:
        spans = [span for span in spans if not _overlaps_ranges(span.start, span.end, placeholders)]
    return _resolve(spans)


def is_valid_egn(value: str) -> bool:
    """Bulgarian EGN: real calendar date + mod-11 check digit (DESIGN-v0.1.md §3.1).

    ``value`` is the raw 10-digit string (no spaces); anything else is False.
    """
    if len(value) != 10 or not value.isascii() or not value.isdecimal():
        return False
    year_2 = int(value[:2])
    month = int(value[2:4])
    day = int(value[4:6])
    if 1 <= month <= 12:
        year = 1900 + year_2
    elif 21 <= month <= 32:
        year = 1800 + year_2
        month -= 20
    elif 41 <= month <= 52:
        year = 2000 + year_2
        month -= 40
    else:
        return False
    try:
        date(year, month, day)
    except ValueError:
        return False
    checksum = sum(int(value[i]) * _EGN_WEIGHTS[i] for i in range(9)) % 11
    if checksum == 10:
        checksum = 0
    return int(value[9]) == checksum


def is_valid_iban(value: str) -> bool:
    """IBAN ISO-13616: spaces/hyphens stripped, per-country length, ``int(...) % 97 == 1``.

    Letters are uppercased. Unknown country codes and the wrong length for that country
    are rejected.
    """
    compact = value.replace(" ", "").replace("-", "").upper()
    if _IBAN_COMPACT_RE.fullmatch(compact) is None:
        return False
    if _IBAN_LENGTHS.get(compact[:2]) != len(compact):
        return False
    rearranged = compact[4:] + compact[:4]
    digits = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(digits) % 97 == 1


def luhn_valid(value: str) -> bool:
    """Luhn mod-10 over a 13-19 digit card number (spaces/hyphens already stripped)."""
    if not 13 <= len(value) <= 19 or not value.isascii() or not value.isdecimal():
        return False
    total = 0
    for index, ch in enumerate(reversed(value)):
        digit = ord(ch) - 48
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _hit(start: int, end: int, entity_class: str) -> DetectedSpan:
    return DetectedSpan(start, end, entity_class, 1.0, 1)


def _overlaps_ranges(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start < stop and pos < end for pos, stop in ranges)


def _resolve(spans: list[DetectedSpan]) -> list[DetectedSpan]:
    # Enclosing span wins even when the inner class ranks higher (EGN inside an
    # IBAN or an email). A weaker span that encloses an AUTH_SECRET is dropped
    # instead, and a secret inside another secret keeps the outer one (PEM block
    # over its header). Priority then applies only to partial overlaps.
    count = len(spans)
    if count == 0:
        return []
    starts = [span.start for span in spans]
    ends = [span.end for span in spans]
    classes = [span.entity_class for span in spans]
    drop = bytearray(count)
    for i in range(count):
        if classes[i] == "AUTH_SECRET":
            continue
        i_start = starts[i]
        i_end = ends[i]
        i_len = i_end - i_start
        for j in range(count):
            if (
                classes[j] == "AUTH_SECRET"
                and i_start <= starts[j]
                and ends[j] <= i_end
                and i_len > ends[j] - starts[j]
            ):
                drop[i] = 1
                break
    for i in range(count):
        if drop[i]:
            continue
        i_start = starts[i]
        i_end = ends[i]
        i_len = i_end - i_start
        i_secret = classes[i] == "AUTH_SECRET"
        for j in range(count):
            if i == j or drop[j]:
                continue
            if starts[j] <= i_start and i_end <= ends[j] and ends[j] - starts[j] > i_len:
                if i_secret and classes[j] != "AUTH_SECRET":
                    continue
                drop[i] = 1
                break
    unwrapped = [spans[i] for i in range(count) if not drop[i]]
    ordered = sorted(unwrapped, key=lambda span: (_PRIORITY[span.entity_class], span.start, -span.length))
    kept: list[DetectedSpan] = []
    for span in ordered:
        if any(span.overlaps(prev) for prev in kept):
            continue
        kept.append(span)
    kept.sort(key=lambda span: (span.start, span.end))
    return kept


def _jwt_has_alg(segment: str) -> bool:
    """True when base64url segment 1 is a JSON object containing an ``alg`` key."""
    try:
        raw = base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))
        header = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError):
        return False
    return isinstance(header, dict) and "alg" in header


def _find_secrets(text: str) -> list[DetectedSpan]:
    found = [_hit(m.start(), m.end(), "AUTH_SECRET") for m in _SECRET_PREFIX_RE.finditer(text)]
    found.extend(_hit(m.start(), m.end(), "AUTH_SECRET") for m in _PEM_BLOCK_RE.finditer(text))
    found.extend(_hit(m.start(), m.end(), "AUTH_SECRET") for m in _PEM_HEADER_RE.finditer(text))
    found.extend(_hit(m.start(1), m.end(1), "AUTH_SECRET") for m in _BEARER_RE.finditer(text))
    for match in _JWT_RE.finditer(text):
        if _jwt_has_alg(match.group(1)):
            found.append(_hit(match.start(), match.end(), "AUTH_SECRET"))
    return found


def _find_cvv(text: str) -> list[DetectedSpan]:
    return [_hit(m.start(1), m.end(1), "PAYMENT_CARD_SECURITY") for m in _CVV_RE.finditer(text)]


def _find_egn(text: str) -> list[DetectedSpan]:
    return [
        _hit(m.start(), m.end(), "BG_EGN")
        for m in _EGN_RE.finditer(text)
        if is_valid_egn(m.group())
    ]


def _iban_end(text: str, start: int, expected: int) -> int | None:
    """End offset of a compact-length IBAN with optional single spaces or hyphens."""
    index = start + 4
    remaining = expected - 4
    limit = len(text)
    while remaining > 0:
        if index < limit and text[index] in " -":
            index += 1
            if index >= limit or text[index] in " -":
                return None
        take = 4 if remaining >= 4 else remaining
        end = index + take
        if end > limit:
            return None
        chunk = text[index:end]
        if any(not ("A" <= ch <= "Z" or "0" <= ch <= "9") for ch in chunk):
            return None
        index = end
        remaining -= take
    if index < limit and (text[index].isalnum() or text[index] == "_"):
        return None
    return index


def _find_ibans(text: str) -> list[DetectedSpan]:
    found: list[DetectedSpan] = []
    cursor = 0
    for match in _IBAN_HEAD_RE.finditer(text):
        if match.start() < cursor:
            continue
        expected = _IBAN_LENGTHS.get(match.group()[:2])
        if expected is None:
            continue
        end = _iban_end(text, match.start(), expected)
        if end is None or not is_valid_iban(text[match.start() : end]):
            continue
        found.append(_hit(match.start(), end, "BANK_ACCOUNT_IDENTIFIER"))
        cursor = end
    return found


def _split_card_run(raw: str) -> tuple[list[str], list[str]]:
    groups: list[str] = []
    seps: list[str] = []
    start = 0
    for index, ch in enumerate(raw):
        if ch in " -":
            groups.append(raw[start:index])
            seps.append(ch)
            start = index + 1
    groups.append(raw[start:])
    return groups, seps


def _is_payment_card(groups: list[str], seps: list[str]) -> bool:
    """Uniform separator, not a constant-digit run, Luhn over 13–19 digits."""
    if len(set(seps)) > 1:
        return False
    digits = "".join(groups)
    if len(set(digits)) <= 1:
        return False
    return luhn_valid(digits)


def _card_width(groups: list[str], seps: list[str]) -> int:
    return sum(len(group) for group in groups) + len(seps)


def _cvv_tail(groups: list[str]) -> bool:
    """A 3-digit CSC, or a 4-digit Amex CSC after a 15-digit PAN.

    A trailing group of four is left alone on a 16-digit prefix so a longer
    group-of-four id is not trimmed into a Luhn hit.
    """
    if len(groups) < 2:
        return False
    tail = len(groups[-1])
    if tail == 3:
        return True
    if tail == 4:
        return sum(len(group) for group in groups[:-1]) == 15
    return False


def _find_cards(text: str) -> list[DetectedSpan]:
    found: list[DetectedSpan] = []
    for match in _CARD_RUN_RE.finditer(text):
        groups, seps = _split_card_run(match.group())
        use_groups, use_seps = groups, seps
        expiry = (
            len(groups) >= 2
            and len(groups[-1]) == 2
            and _EXPIRY_AFTER_RE.match(text, match.end()) is not None
        )
        whole_ok = _is_payment_card(groups, seps)
        # Drop a slash-expiry even if the extended digits happen to pass Luhn.
        # Drop a CVV only when the whole run is not itself a PAN.
        if len(groups) >= 2 and (expiry or (_cvv_tail(groups) and not whole_ok)):
            prefix_groups, prefix_seps = groups[:-1], seps[:-1]
            if _is_payment_card(prefix_groups, prefix_seps):
                use_groups, use_seps = prefix_groups, prefix_seps
            elif not whole_ok:
                continue
        elif not whole_ok:
            continue
        end = match.start() + _card_width(use_groups, use_seps)
        found.append(_hit(match.start(), end, "PAYMENT_CARD"))
    return found


def _find_emails(text: str) -> list[DetectedSpan]:
    return [_hit(m.start(), m.end(), "EMAIL_ADDRESS") for m in _EMAIL_RE.finditer(text)]


def _find_phones(text: str) -> list[DetectedSpan]:
    found: list[DetectedSpan] = []
    for match in _PHONE_RE.finditer(text):
        digits = sum(ch.isdecimal() for ch in match.group())
        if not 8 <= digits <= 15:
            continue
        found.append(_hit(match.start(), match.end(), "PHONE_NUMBER"))
    return found


def _is_ip(token: str) -> bool:
    try:
        ipaddress.ip_address(token)
    except ValueError:
        return False
    return True


def _find_ips(text: str) -> list[DetectedSpan]:
    found: list[DetectedSpan] = []
    for match in _IPV4_RE.finditer(text):
        if _is_ip(match.group()):
            found.append(_hit(match.start(), match.end(), "IP_ADDRESS"))
    for match in _IPV6_RE.finditer(text):
        token = match.group()
        # Bare "::" has no explicit hex group. Compressed forms ("::1") do.
        if token == "::" or not _is_ip(token):
            continue
        found.append(_hit(match.start(), match.end(), "IP_ADDRESS"))
    return found
