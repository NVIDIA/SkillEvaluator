# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static plugin facts and per-harness plugin rules.

A profile's ``plugin`` section has ``rules`` (format acceptance, same expression
language as skill rules) and ``components`` (what the pinned harness version did
with each component kind in canary probes). Like the skill overlay, this is
advisory and never changes Tier 1 results.
"""

from __future__ import annotations

import json
import stat
from pathlib import Path
from typing import Any

from skillevaluator.harness.overlay import _EFFECT_RANK, HarnessResult, _fill, _Rule, version_finding

MANIFESTS = {
    "claude": ".claude-plugin/plugin.json",
    "codex": ".codex-plugin/plugin.json",
    "cursor": ".cursor-plugin/plugin.json",
    "copilot": ".github/plugin/plugin.json",
    "copilot_alt": ".plugin/plugin.json",
    "root_json": "plugin.json",
    "hermes_native": "plugin.yaml",
}
ROOT_MANIFESTS = frozenset(rel for rel in MANIFESTS.values() if "/" not in rel)
AGENT_PLUGINS_SCHEMA = "https://agent-plugins.org/schemas/"
COMPONENTS = {
    "skills": lambda r: len(_skill_sizes(r)),
    "commands": lambda r: len(list((r / "commands").rglob("*.md"))) if _is_dir(r / "commands") else 0,
    "agents": lambda r: len(list((r / "agents").rglob("*.md"))) if _is_dir(r / "agents") else 0,
    "hooks": lambda r: _json_keys(r / "hooks" / "hooks.json", "hooks") or _json_keys(r / "hooks.json", "hooks"),
    "mcp": lambda r: _json_keys(r / ".mcp.json", "mcpServers") or _json_keys(r / "mcp.json", "mcpServers"),
    "lsp": lambda r: _json_keys(r / ".lsp.json"),
}
# Folders a harness can pick up without any manifest (Claude Code inline plugins).
DEFAULT_DIRS = ("skills", "commands", "agents", "hooks")
DECLARED_COMPONENT_KEYS = ("skills", "commands", "agents", "hooks", "mcpServers", "lspServers")
# What a component outcome means for the plugin's status. Outcomes come from canary probes.
OUTCOME_EFFECT = {
    "delivered": None,
    "listed": None,
    "runs": None,
    "deferred": "advisory",
    "trust_gated": "advisory",
    "registered": "degraded",
    "not_observed": "degraded",
}
OUTCOME_TEXT = {
    "trust_gated": "{n} {kind}: run only after the user trusts the plugin's current content (or with a per-run trust bypass).",
    "deferred": "{n} {kind}: registered; tool schemas reach the model only when it searches for or asks to use them.",
    "registered": "{n} {kind}: started or registered, but nothing reached the model when tested.",
    "not_observed": "{n} {kind}: not registered or delivered when tested.",
}


def _skill_sizes(root: Path) -> dict[Path, int]:
    """Size of each SKILL.md under skills/ that is a readable regular file.

    Pipes, sockets, devices, dangling or looping links and unreadable files are skipped. Only a
    regular file is ever opened: opening a named pipe with no writer would block forever.
    """
    sizes: dict[Path, int] = {}
    for path in (root / "skills").rglob("SKILL.md") if _is_dir(root / "skills") else []:
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                continue
            with path.open("rb"):
                sizes[path] = info.st_size
        except OSError:
            continue
    return sizes


def _is_file(path: Path) -> bool:
    """``path.is_file()``, with a path that cannot be examined (no permission, name too long) read as absent."""
    try:
        return path.is_file()
    except OSError:
        return False


def _is_dir(path: Path) -> bool:
    """``path.is_dir()``, with a path that cannot be examined read as absent."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _json_keys(path: Path, key: str | None = None) -> int:
    if not _is_file(path):
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return 1
    section = data.get(key, {}) if key and isinstance(data, dict) else data
    return len(section) if isinstance(section, (dict, list)) else 1


def _matches_manifest_path(path: Path, expected: Path) -> bool:
    """Match the spelling or a case alias that names the same filesystem entry."""
    if path.parts == expected.parts:
        return True
    if str(path).casefold() != str(expected).casefold():
        return False
    try:
        return path.samefile(expected)
    except OSError:
        return False


def _manifest_folder_location(folder: Path) -> tuple[Path, str] | None:
    """The expected plugin root and manifest path for a conventional manifest folder.

    That is the parent of ``.claude-plugin/``, ``.codex-plugin/``, ``.cursor-plugin/`` or ``.plugin/``,
    and two levels up from ``.github/plugin/``. Any other folder gives ``None``.
    """
    for rel in MANIFESTS.values():
        relative_folder = Path(rel).parent
        depth = len(relative_folder.parts)
        if 0 < depth <= len(folder.parents):
            owner = folder.parents[depth - 1]
            if _matches_manifest_path(folder, owner / relative_folder):
                return owner, rel
    return None


def is_plugin_root(path: Path) -> bool:
    """Whether ``path`` holds a plugin manifest of its own.

    The ``plugin.json`` inside a manifest folder is the manifest of the plugin above that folder,
    so it does not make the manifest folder a plugin.
    """
    in_manifest_folder = _manifest_folder_location(path) is not None
    return any(_is_file(path / rel) for fmt, rel in MANIFESTS.items() if fmt != "root_json" or not in_manifest_folder)


def plugin_root_for(target: Path, *, resolve_path: bool = False) -> Path:
    """The folder to check for ``target``: a file stands for its folder, a manifest folder for its plugin.

    So ``<plugin>/.claude-plugin/plugin.json``, ``<plugin>/.github/plugin`` and the like give ``<plugin>``,
    the same as naming the plugin folder. A manifest folder is told by its name in the path as given.
    With ``resolve_path``, check the absolute lexical path first to preserve manifest ownership,
    then classify the resolved path to recognize conventional folders reached through aliases.
    """
    if resolve_path:
        target = target.absolute()
    is_file = _is_file(target)
    folder = target.parent if is_file else target
    location = _manifest_folder_location(folder)
    if location is not None:
        owner, manifest = location
        expected = owner / manifest
        if _is_file(expected):
            explicit_manifest = is_file and _matches_manifest_path(target, expected)
            if explicit_manifest or (not is_plugin_root(folder) and (not resolve_path or not is_file)):
                return plugin_root_for(owner.resolve()) if resolve_path else owner
    if not resolve_path:
        return folder
    if (
        is_file
        and any(_matches_manifest_path(target, folder / name) for name in ROOT_MANIFESTS)
        and is_plugin_root(folder)
    ):
        # Follow directory aliases while keeping a linked root manifest with its plugin.
        target = folder
    return plugin_root_for(target.resolve())


def plugin_facts(root: Path) -> dict[str, Any]:
    """Facts about a plugin folder: manifest formats, manifest validity, name and component counts."""
    facts: dict[str, Any] = {"plugin_name": root.name, "manifest_invalid": False, "declares_components": False}
    for fmt, rel in MANIFESTS.items():
        path = root / rel
        facts[f"fmt_{fmt}"] = _is_file(path)
        if not facts[f"fmt_{fmt}"] or path.suffix != ".json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError, RecursionError):
            facts["manifest_invalid"] = True
            facts[f"fmt_{fmt}"] = False
            continue
        if isinstance(data, dict) and isinstance(data.get("name"), str) and data["name"]:
            facts["plugin_name"] = data["name"]
        if isinstance(data, dict) and any(data.get(key) for key in DECLARED_COMPONENT_KEYS):
            facts["declares_components"] = True
        if fmt == "root_json":
            facts["fmt_agent_v1"] = isinstance(data, dict) and str(data.get("$schema", "")).startswith(
                AGENT_PLUGINS_SCHEMA
            )
    facts["fmt_copilot"] = facts["fmt_copilot"] or facts.pop("fmt_copilot_alt")
    facts.setdefault("fmt_agent_v1", False)
    facts["any_manifest"] = any(v for k, v in facts.items() if k.startswith("fmt_"))
    facts["default_dirs"] = any(_is_dir(root / d) for d in DEFAULT_DIRS)
    facts["components"] = {kind: count(root) for kind, count in COMPONENTS.items()}
    facts["max_skill_bytes"] = max(_skill_sizes(root).values(), default=0)
    return facts


def evaluate_plugin(
    profile: dict[str, Any], facts: dict[str, Any], config: dict[str, Any] | None = None
) -> HarnessResult:
    """Apply a profile's plugin rules; components the harness does not deliver become findings."""
    section = profile.get("plugin") or {}
    findings: list[dict[str, str]] = []
    worst = -1
    for rule in section.get("rules", []):
        if not _Rule.evaluate(str(rule["when"]), {**facts, "always": True}):
            continue
        finding = {"id": rule["id"], "effect": rule["effect"], "message": _fill(rule["message"], facts)}
        for key in ("fix", "versions", "outcome", "confidence"):
            if rule.get(key):
                finding[key] = _fill(rule[key], facts)
        findings.append(finding)
        worst = max(worst, _EFFECT_RANK[rule["effect"]])
    if worst < 2:
        for kind, outcome in (section.get("components") or {}).items():
            n = facts["components"].get(kind, 0)
            effect = OUTCOME_EFFECT[outcome]
            if not n or effect is None or any(f["id"].endswith(f"-{kind.upper()}") for f in findings):
                continue
            prefix = str(profile["rules"][0]["id"]).split("-")[0]
            findings.append(
                {
                    "id": f"{prefix}-PLUGIN-{kind.upper()}",
                    "effect": effect,
                    "outcome": outcome.replace("_", " "),
                    "message": OUTCOME_TEXT[outcome].format(n=n, kind=kind),
                }
            )
            worst = max(worst, _EFFECT_RANK[effect])
        if facts.get("any_manifest") and not facts["declares_components"] and not any(facts["components"].values()):
            prefix = str(profile["rules"][0]["id"]).split("-")[0]
            findings.append(
                {
                    "id": f"{prefix}-PLUGIN-NO-COMPONENTS",
                    "effect": "advisory",
                    "message": "No skills, commands, agents, hooks, MCP or LSP servers in the default places, "
                    "so the plugin installs but adds nothing.",
                    "fix": "Add components in the default folders, or check that the manifest points to them.",
                }
            )
            worst = max(worst, _EFFECT_RANK["advisory"])
    declared = str(((config or {}).get("harness_versions") or {}).get(profile["harness"], ""))
    if drift := version_finding(profile, declared):
        findings.append(drift)
    verified = profile.get("verified", {})
    return HarnessResult(
        harness=profile["harness"],
        display_name=profile.get("display_name", profile["harness"]),
        status="not_loaded" if worst == 2 else "degraded" if worst == 1 else "loads",
        version=str(verified.get("version", "")),
        verified_date=str(verified.get("date", "")),
        findings=findings,
    )
