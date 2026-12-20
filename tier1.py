"""Tier 1: deterministic regex + checksum detection (pure Python, no model, no network).

Classes detected here (DESIGN-v0.1.md §3.1):
    AUTH_SECRET, PAYMENT_CARD_SECURITY, BG_EGN, BANK_ACCOUNT_IDENTIFIER,
    PAYMENT_CARD, EMAIL_ADDRESS, PHONE_NUMBER, IP_ADDRESS
"""

from __future__ import annotations

from .types import DetectedSpan

__all__ = ["find_spans", "is_valid_egn", "is_valid_iban", "luhn_valid"]


def find_spans(text: str) -> list[DetectedSpan]:
    """Return every Tier-1 span in ``text``, sorted by ``(start, end)``.

    Every returned span carries ``tier=1`` and ``confidence=1.0``. Spans returned by this
    function must not overlap one another: when a generic pattern (email, phone, IP) lands
    inside a stronger match (secret/JWT/card/IBAN/EGN), only the stronger span survives.
    """
    raise NotImplementedError


def is_valid_egn(value: str) -> bool:
    """Bulgarian EGN: real calendar date + mod-11 check digit (DESIGN-v0.1.md §3.1).

    ``value`` is the raw 10-digit string (no spaces); anything else is False.
    """
    raise NotImplementedError


def is_valid_iban(value: str) -> bool:
    """IBAN ISO-13616: spaces/hyphens stripped, per-country length, ``int(...) % 97 == 1``."""
    raise NotImplementedError


def luhn_valid(value: str) -> bool:
    """Luhn mod-10 over a 13-19 digit card number (spaces/hyphens already stripped)."""
    raise NotImplementedError
