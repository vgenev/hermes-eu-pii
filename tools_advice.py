"""Tell the operator which tools may receive re-hydrated raw values.

``rehydrate_allowlist_tools`` is default-deny. :func:`advise` and
:func:`check_allow` classify each tool as ``allow``, ``review``, or ``never``.
:func:`observed_placeholders` counts receipt lines where that tool already ran
with ``[CLASS_N]`` tokens in its arguments.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import receipts

__all__ = [
    "TOOLSET_ADVICE",
    "advise",
    "check_allow",
    "observed_placeholders",
    "profile_tools",
]

# toolset -> (advice, reason). ``plugin`` / ``unknown`` / ``mcp`` are source labels
# the advisor also looks up when a tool has no curated builtin toolset.
TOOLSET_ADVICE: dict[str, tuple[str, str]] = {
    "file": ("allow", "local disk only"),
    "skills": ("allow", "local skill files only"),
    "todo": ("allow", "local task list only"),
    "kanban": ("allow", "local kanban board only"),
    "memory": ("allow", "local memory store only"),
    "session_search": ("allow", "searches prior sessions on this machine"),
    "clarify": ("allow", "asks the operator locally"),
    "whiteboard": ("allow", "local whiteboard only"),
    "web": ("never", "fetches remote pages"),
    "browser": ("never", "drives a browser that can reach the network"),
    "terminal": ("never", "arbitrary command execution (can reach the network)"),
    "code_execution": ("never", "runs code that can reach the network"),
    "image_gen": ("never", "sends the prompt to a cloud image model"),
    "video_gen": ("never", "sends the prompt to a cloud video model"),
    "tts": ("never", "sends text to a speech service"),
    "stt": ("never", "sends audio to a speech service"),
    "x_search": ("never", "queries the X network API"),
    "connections": ("never", "calls third-party connected accounts"),
    "delegation": ("never", "spawns cloud LLM subagents"),
    "computer_use": ("never", "drives the desktop and can reach the network"),
    "gadget": ("never", "runs a gadget that can egress"),
    "google_meet": ("never", "joins a Google Meet call in the cloud"),
    "mobile_device": ("never", "controls a phone that can reach the network"),
    "monid": ("never", "reaches the Monid service over the network"),
    "a2a": ("never", "talks to remote agents over the network"),
    "vision": ("review", "sends the image to the cloud model"),
    "cronjob": ("review", "schedules deliveries that can egress later"),
    "ros2": ("review", "LAN robot/DDS traffic"),
    "plugin": ("review", "plugin tool — confirm it stays on this machine"),
    "unknown": ("review", "unclassified tool — review before allowing raw values"),
    "mcp": ("never", "third-party MCP server — verify it points at localhost before allowing"),
}

_BUILTIN_TOOLSETS = frozenset(key for key in TOOLSET_ADVICE if key not in {"plugin", "unknown", "mcp"})
_ADVICE_RANK = {"never": 0, "review": 1, "allow": 2}
_OVERRIDE_ADVICE = {"allow": "allow", "deny": "never", "review": "review"}
_OVERRIDE_REASON = {
    "allow": "operator override: allow",
    "never": "operator override: deny",
    "review": "operator override: review",
}
_EGRESS_WORDS = (
    "http",
    "url",
    "api",
    "web",
    "network",
    "send",
    "upload",
    "email",
    "tweet",
    "post",
    "request",
)
_LOCAL_WORDS = ("file", "path", "dir", "disk", "read", "write", "local")
_RECEIPTS_NAME = "receipts.jsonl"

# Offline stand-in for ``tools.registry`` (repo CLI and tests). One or two real
# builtin names per curated toolset, plus a single name for toolsets that only
# exist once Hermes has loaded them.
_STATIC_TOOLS: tuple[tuple[str, str, str], ...] = (
    ("read_file", "file", "Read a local file"),
    ("write_file", "file", "Write a local file"),
    ("patch", "file", "Patch a local file"),
    ("search_files", "file", "Search local files"),
    ("skills_list", "skills", "List local skill documents"),
    ("skill_view", "skills", "Read a local skill document"),
    ("skill_manage", "skills", "Manage local skill files"),
    ("todo_list", "todo", "Track tasks on a local list"),
    ("kanban_show", "kanban", "Show the local kanban board"),
    ("memory", "memory", "Read and write local memory"),
    ("session_search", "session_search", "Search sessions stored on this machine"),
    ("clarify", "clarify", "Ask the operator a question"),
    ("whiteboard", "whiteboard", "Draw on a local whiteboard"),
    ("web_search", "web", "Search the web"),
    ("web_extract", "web", "Fetch a remote page"),
    ("browser_navigate", "browser", "Open a URL in a browser"),
    ("browser_click", "browser", "Click an element in a browser"),
    ("terminal", "terminal", "Run a shell command"),
    ("process_manage", "terminal", "Manage OS processes"),
    ("execute_code", "code_execution", "Run Python that can reach the network"),
    ("image_generate", "image_gen", "Generate an image with a cloud model"),
    ("video_generate", "video_gen", "Generate a video with a cloud model"),
    ("text_to_speech", "tts", "Synthesize speech from text"),
    ("speech_to_text", "stt", "Transcribe speech to text"),
    ("x_search", "x_search", "Search X (Twitter)"),
    ("manage_connections", "connections", "Call a connected third-party account"),
    ("delegate_task", "delegation", "Spawn a subagent"),
    ("computer_use", "computer_use", "Control the desktop"),
    ("gadget", "gadget", "Run a gadget"),
    ("google_meet", "google_meet", "Join a Google Meet call"),
    ("mobile_device", "mobile_device", "Control a phone"),
    ("monid", "monid", "Call the Monid service"),
    ("a2a", "a2a", "Talk to a remote agent"),
    ("vision_analyze", "vision", "Analyze an image"),
    ("cronjob_manage", "cronjob", "Schedule a job"),
    ("ros2", "ros2", "Talk to a ROS 2 graph"),
)


def _source(tool: str, toolset: str) -> str:
    if tool.startswith("mcp__") or toolset == "mcp":
        return "mcp"
    if toolset in _BUILTIN_TOOLSETS:
        return "builtin"
    if toolset and toolset != "unknown":
        return "plugin"
    return "unknown"


def _entry(tool: str, toolset: str, description: str) -> dict[str, str]:
    return {
        "tool": tool,
        "toolset": toolset,
        "source": _source(tool, toolset),
        "description": description,
    }


def _short_description(schema: Any) -> str:
    if not isinstance(schema, Mapping):
        return ""
    raw = schema.get("description")
    if not isinstance(raw, str):
        function = schema.get("function")
        if isinstance(function, Mapping):
            raw = function.get("description")
    if not isinstance(raw, str):
        return ""
    text = " ".join(raw.split())
    if len(text) <= 160:
        return text
    return text[:157].rstrip() + "..."


def _static_rows() -> list[dict[str, str]]:
    return [_entry(tool, toolset, description) for tool, toolset, description in _STATIC_TOOLS]


def _allowlist_names(settings: Mapping[str, Any]) -> list[str]:
    raw = settings.get("rehydrate_allowlist_tools") or []
    if isinstance(raw, str):
        return [raw] if raw else []
    if not isinstance(raw, (list, tuple)):
        return []
    names: list[str] = []
    for item in raw:
        if isinstance(item, str):
            if item:
                names.append(item)
        elif item is not None:
            text = str(item)
            if text:
                names.append(text)
    return names


def _configured_names() -> list[str]:
    """Tool names from the active settings. Empty when settings cannot be read."""
    try:
        from .cli import current_settings

        loaded = current_settings()
    except Exception:
        return []
    if not isinstance(loaded, Mapping):
        return []
    names = _allowlist_names(loaded)
    overrides = loaded.get("tool_allowlist_overrides")
    if isinstance(overrides, Mapping):
        for key in overrides:
            if isinstance(key, str) and key:
                names.append(key)
    return names


def _merge_names(rows: list[dict[str, str]], names: list[str]) -> list[dict[str, str]]:
    seen = {row["tool"].casefold() for row in rows}
    merged = list(rows)
    for name in names:
        if not isinstance(name, str) or not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        merged.append(_entry(name, "", ""))
    return merged


def _registry_tools() -> list[dict[str, str]]:
    from tools.registry import registry

    names = registry.get_all_tool_names()
    mapping = registry.get_tool_to_toolset_map()
    if not isinstance(mapping, Mapping):
        raise TypeError("toolset map")
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for name in names:
        tool = str(name or "").strip()
        if not tool or tool.casefold() in seen:
            continue
        seen.add(tool.casefold())
        raw_set = mapping.get(name, mapping.get(tool, ""))
        toolset = raw_set if isinstance(raw_set, str) else ""
        description = ""
        try:
            description = _short_description(registry.get_schema(tool))
        except Exception:
            description = ""
        rows.append(_entry(tool, toolset, description))
    return rows


def profile_tools() -> list[dict[str, str]]:
    """Tools the advisor can see. Never raises.

    Inside Hermes this reads ``tools.registry``. Anywhere else it returns a
    static builtin table plus names from ``rehydrate_allowlist_tools`` and
    ``tool_allowlist_overrides``.
    """
    try:
        return _registry_tools()
    except Exception:
        return _merge_names(_static_rows(), _configured_names())


def _settings(settings: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return settings if isinstance(settings, Mapping) else {}


def _override_advice(tool: str, settings: Mapping[str, Any]) -> str | None:
    raw = settings.get("tool_allowlist_overrides")
    if not isinstance(raw, Mapping):
        return None
    wanted = tool.casefold()
    found: str | None = None
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key.casefold() != wanted:
            continue
        advice = _OVERRIDE_ADVICE.get(value.strip().casefold())
        if advice is not None:
            found = advice
    return found


def _keyword_advice(description: str) -> tuple[str, str]:
    text = description.casefold()
    if any(word in text for word in _EGRESS_WORDS):
        return "never", "description suggests it sends data off the machine"
    if any(word in text for word in _LOCAL_WORDS):
        return "allow", "description suggests local files only"
    return TOOLSET_ADVICE["unknown"]


def _classify(tool: str, toolset: str, description: str, settings: Mapping[str, Any]) -> tuple[str, str]:
    override = _override_advice(tool, settings)
    if override is not None:
        return override, _OVERRIDE_REASON[override]
    if tool.startswith("mcp__") or toolset == "mcp":
        return TOOLSET_ADVICE["mcp"]
    curated = TOOLSET_ADVICE.get(toolset)
    if curated is not None:
        return curated
    return _keyword_advice(description)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _lookup(tool: str) -> Mapping[str, Any]:
    key = tool.casefold()
    try:
        profile = profile_tools()
    except Exception:
        profile = []
    for entry in profile if isinstance(profile, list) else []:
        if isinstance(entry, Mapping) and _text(entry.get("tool")).casefold() == key:
            return entry
    return {"tool": tool, "toolset": "", "description": ""}


def _positive_placeholders(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value > 0


def _placeholder_counts(data_dir: Path | str | None) -> dict[str, int]:
    try:
        directory = receipts._default_data_dir() if data_dir is None else Path(data_dir)
        path = Path(directory).expanduser().resolve() / _RECEIPTS_NAME
        text = path.read_text(encoding="utf-8")
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        tool_name = record.get("tool_name")
        if not isinstance(tool_name, str) or not _positive_placeholders(record.get("placeholders")):
            continue
        counts[tool_name] = counts.get(tool_name, 0) + 1
    return counts


def observed_placeholders(tool: str, data_dir: Path | str | None = None) -> int:
    """Receipt lines for ``tool:{tool}`` whose ``placeholders`` count is greater than zero.

    Malformed lines are skipped. ``data_dir`` defaults to the plugin data dir.
    Never raises.
    """
    try:
        name = tool if isinstance(tool, str) else str(tool)
        return _placeholder_counts(data_dir).get(f"tool:{name}", 0)
    except Exception:
        return 0


def advise(settings: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Classify every profiled tool. ``never``, then ``review``, then ``allow``.

    Alphabetical (case-insensitive) inside each group. Operator overrides in
    ``tool_allowlist_overrides`` win. ``in_allowlist`` mirrors
    ``rehydrate_allowlist_tools`` with the same exact-name match the gate uses.
    """
    cfg = _settings(settings)
    try:
        profile = profile_tools()
    except Exception:
        profile = []
    counts = _placeholder_counts(None)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in profile if isinstance(profile, list) else []:
        if not isinstance(entry, Mapping):
            continue
        tool = entry.get("tool")
        if not isinstance(tool, str) or not tool or tool.casefold() in seen:
            continue
        seen.add(tool.casefold())
        toolset = _text(entry.get("toolset"))
        description = _text(entry.get("description"))
        advice, reason = _classify(tool, toolset, description, cfg)
        rows.append(
            {
                "tool": tool,
                "toolset": toolset,
                "source": _source(tool, toolset),
                "advice": advice,
                "reason": reason,
                "in_allowlist": tool in _allowlist_names(cfg),
                "observed_placeholders": counts.get(f"tool:{tool}", 0),
            }
        )
    rows.sort(key=lambda row: (_ADVICE_RANK[str(row["advice"])], str(row["tool"]).casefold()))
    return rows


def check_allow(tool: str, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Whether ``tool`` may receive re-hydrated raw values, and if the operator must confirm."""
    cfg = _settings(settings)
    name = tool if isinstance(tool, str) else str(tool or "")
    entry = _lookup(name)
    advice, reason = _classify(name, _text(entry.get("toolset")), _text(entry.get("description")), cfg)
    return {
        "allowed": advice != "never",
        "advice": advice,
        "reason": reason,
        "requires_confirm": advice == "review",
    }
