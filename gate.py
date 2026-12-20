"""Policy loading, span merge, fixpoint masking, in-memory SessionVault, local router.

Dependency direction: ``__init__.py`` / ``cli.py`` -> ``gate.py`` -> (``tier1.py``,
``onnx_ner.py``, ``receipts.py``) -> ``types.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .types import Action, DetectedSpan

__all__ = [
    "PolicyError",
    "Rule",
    "Policy",
    "SessionVault",
    "Decision",
    "PrivacyGate",
    "resolve_overlaps",
    "RouteLocalError",
    "is_local_endpoint",
    "route_local_chat",
]

DEFAULT_POLICY_PATH = Path(__file__).with_name("policy.example.yaml")


class PolicyError(ValueError):
    """The policy YAML is missing, malformed, or references an unknown action."""


@dataclass(frozen=True)
class Rule:
    """One entity-class policy rule."""

    entity_class: str
    action: Action
    placeholder: str
    rule_id: str
    threshold_group: str = "default"


class Policy:
    """Parsed ``policy.example.yaml`` / user policy.

    ``version_string`` is ``"<policy_version>@sha256:<digest[:8]>"`` (digest = sha256 of the
    policy file bytes) and is what receipts record as ``policy_version``.
    """

    version: str
    digest: str
    rules: Mapping[str, Rule]
    defaults: Mapping[str, Any]
    thresholds: Mapping[str, float]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Policy":
        """Load a policy file; ``None`` loads the bundled ``policy.example.yaml``.

        Raises :class:`PolicyError` on a missing file, invalid YAML, an unknown action name,
        or a missing ``rules`` mapping.
        """
        raise NotImplementedError

    def rule_for(self, entity_class: str) -> Rule:
        """Rule for ``entity_class``; unmapped classes get ``defaults.unmapped_class_action``."""
        raise NotImplementedError

    def action_for(self, entity_class: str) -> Action:
        raise NotImplementedError

    def threshold_for(self, entity_class: str) -> float:
        """Confidence threshold for ``entity_class`` (``threshold_group`` default/art9)."""
        raise NotImplementedError

    @property
    def fail_mode(self) -> str:
        """``"block"`` or ``"route_local"`` from ``defaults.fail_mode``."""
        raise NotImplementedError

    @property
    def log_allows(self) -> bool:
        raise NotImplementedError

    @property
    def version_string(self) -> str:
        raise NotImplementedError


class SessionVault:
    """RAM-only, bounded LRU map of session placeholders <-> raw values.

    Structure per session: ``forward[(placeholder_prefix, raw)] -> "[PERSON_1]"`` and
    ``reverse["[PERSON_1]"] -> raw``. No serializer, no disk write, no ``__repr__`` dump.
    ``max_sessions=128``, ``max_entries_per_session=2048``, ``idle_ttl_s=3600``.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 128,
        max_entries_per_session: int = 2048,
        idle_ttl_s: float = 3600.0,
    ) -> None: ...

    def get_or_mint(self, session_id: str, placeholder_prefix: str, raw_text: str) -> str:
        """Return the stable placeholder for ``raw_text`` in ``session_id`` (mint it on first sight)."""
        raise NotImplementedError

    def rehydrate(self, session_id: str, text: str) -> str:
        """Replace every known ``[CLASS_N]`` placeholder in ``text`` with its raw value."""
        raise NotImplementedError

    def evict(self, session_id: str) -> None:
        """Drop one session immediately (``on_session_reset`` / ``on_session_delete``)."""
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of live sessions (``forgets`` expired sessions first)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<SessionVault sessions={len(self)}>"


@dataclass
class Decision:
    """Result of evaluating one payload against the gate."""

    verdict: str
    rule_id: str
    entity_classes: dict[str, int] = field(default_factory=dict)
    spans: tuple[DetectedSpan, ...] = ()
    masked_text: str | None = None
    latency_ms: float = 0.0
    session_id: str = ""
    model_rev: str = ""
    fail_closed: bool = False
    original_request: Any = None


class PrivacyGate:
    """Policy evaluation + fixpoint masking for outbound text payloads."""

    def __init__(
        self,
        *,
        policy: "Policy | None" = None,
        detector: Any = None,
        vault: "SessionVault | None" = None,
        fail_mode: str | None = None,
        log_allows: bool | None = None,
    ) -> None:
        """``detector`` is an :class:`onnx_ner.OnnxNerDetector` (or ``None`` -> model missing)."""
        raise NotImplementedError

    @property
    def policy(self) -> Policy:
        raise NotImplementedError

    def scan(self, text: str) -> list[DetectedSpan]:
        """Tier 1 + Tier 2 + protected-span filter + threshold filter + overlap resolution.

        Raises the detector's ``ModelVerificationError`` / ``ModelTimeoutError`` /
        ``RuntimeError`` — :meth:`decide` is the fail-closed wrapper around this.
        """
        raise NotImplementedError

    def decide(
        self,
        text: str,
        *,
        session_id: str = "",
        tool_name: str = "",
        model_rev: str = "",
    ) -> Decision:
        """Evaluate plain text: verdict lattice, ``rule_id`` tie-break, masked text, vault mint.

        Must never raise: any model/timeout/internal error becomes
        ``Decision(verdict="block", rule_id="eu_pii.<reason>.fail_closed", fail_closed=True)``.
        Rule-id mapping: ModelVerificationError(reason="missing") ->
        ``eu_pii.model_missing.fail_closed``; ModelVerificationError(reason="checksum") ->
        ``eu_pii.model_checksum_mismatch.fail_closed``; ModelTimeoutError ->
        ``eu_pii.model_timeout.fail_closed``; any other Exception ->
        ``eu_pii.model_error.fail_closed``. ``Decision.rule_id`` is ``""`` when the
        verdict is ``"allow"``.
        """
        raise NotImplementedError

    def mask(self, text: str, session_id: str = "") -> str:
        """Return ``text`` with every non-allow span replaced by a stable placeholder.

        Fixpoint: ``mask(mask(x, sid), sid) == mask(x, sid)``.
        """
        raise NotImplementedError


class RouteLocalError(RuntimeError):
    """``route_local`` could not be honoured (no config, non-local host, transport error)."""


def is_local_endpoint(base_url: str) -> bool:
    """True when ``base_url`` points at loopback or an explicit RFC1918/private host literal."""
    raise NotImplementedError


def route_local_chat(
    request: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """POST the original (unmasked) chat payload to a local OpenAI-compatible endpoint.

    * ``base_url`` must pass :func:`is_local_endpoint` (else :class:`RouteLocalError`)
    * sends ``POST <base_url>/chat/completions`` with ``model`` (the configured local model),
      the payload's ``messages`` (or ``input``), ``stream: false``
    * returns the parsed JSON response dict
    * raises :class:`RouteLocalError` on any transport/timeout/non-200/parse error
    """
    raise NotImplementedError

