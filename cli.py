"""``hermes eu-pii {status,fetch-model,test,receipts}`` and ``python -m eu_pii`` handlers.

``setup_cli(parser)`` receives the argparse subparser for ``hermes eu-pii`` and must add
subcommands ``status``, ``fetch-model``, ``test``, ``receipts`` (each with ``--json`` where
sensible) and call ``parser.set_defaults(func=handle_cli)``.

``cmd_test`` never writes to the production receipts.jsonl.
"""

from __future__ import annotations

import argparse
from typing import Sequence

__all__ = [
    "setup_cli",
    "handle_cli",
    "main",
    "cmd_status",
    "cmd_fetch_model",
    "cmd_test",
    "cmd_receipts",
]


def setup_cli(parser: argparse.ArgumentParser) -> None:
    """Build the ``eu-pii`` subcommands on *parser* (ctx.register_cli_command setup_fn)."""
    raise NotImplementedError


def handle_cli(args: argparse.Namespace) -> int:
    """Dispatch parsed args to the command handler (ctx.register_cli_command handler_fn)."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone ``python -m eu_pii ...`` entry point; returns the process exit code."""
    raise NotImplementedError


def cmd_status(args: argparse.Namespace) -> int:
    """Model verification, policy version/digest, fail_mode, local endpoint probe, aux warnings."""
    raise NotImplementedError


def cmd_fetch_model(args: argparse.Namespace) -> int:
    """Download + verify the pinned model (``onnx_ner.fetch_model``) and write the manifest."""
    raise NotImplementedError


def cmd_test(args: argparse.Namespace) -> int:
    """Run Tier 1 + Tier 2 + policy on ``--text`` / ``--fixture all`` without writing receipts."""
    raise NotImplementedError


def cmd_receipts(args: argparse.Namespace) -> int:
    """Print/filter ``receipts.jsonl`` (``--tail``, ``--verdict``) and ``--verify`` the schema."""
    raise NotImplementedError
