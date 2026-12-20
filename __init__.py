"""eu-pii — Hermes Agent privacy & secret egress gate.

Wiring (docs/DESIGN-v0.1.md §1.3) — all callbacks live in this module:

    ctx.register_hook("pre_tool_call", ...)                 scan tool args; None | modify | block
    ctx.register_middleware("llm_request", ...)             rewrite wire api_kwargs before send
    ctx.register_middleware("llm_execution", ...)           wrap next_call(request): block / route_local
    ctx.register_hook("transform_llm_output", ..., hold_stream=True)   re-hydrate [CLASS_N] in replies
    ctx.register_hook("pre_auxiliary_call", ...)            observer: aux-call bypass receipt
    ctx.register_hook("on_session_end", ...)                refresh session vault TTL
    ctx.register_hook("on_session_reset", ...)              evict session vault
    ctx.register_hook("on_session_delete", ...)             evict session vault
    ctx.register_cli_command("eu-pii", ..., setup_fn=cli.setup_cli, handler_fn=cli.handle_cli)
    ctx.on_unload(cleanup)

CRITICAL: Hermes' middleware runner is fail-OPEN — an exception escaping an ``llm_request`` or
``llm_execution`` callback makes Hermes forward the unmodified payload to the provider. Every
callback below MUST catch ``BaseException`` internally and never raise; on internal failure
``llm_execution`` skips ``next_call()`` and returns a transport-valid synthetic refusal object.
"""

from __future__ import annotations

__all__ = ["register"]


def register(ctx) -> None:
    """Register eu-pii hooks, middleware, CLI subcommand and unload cleanup with *ctx*."""
    raise NotImplementedError
