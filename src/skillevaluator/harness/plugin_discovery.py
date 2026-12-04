# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded plugin views for the pinned HarnessCheck compatibility profiles.

This adapter selects a manifest before calling the shared component collector.
It does not import plugin code, contact servers, or turn inventory into runtime
proof. Unknown native formats retain an explicit coverage limitation.
"""

from __future__ import annotations

import os
import stat
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

from skillevaluator.constants import PLUGIN_CONFIG_MAX_BYTES, SKILL_MANIFEST_VARIANTS
from skillevaluator.plugin_discovery import discover_plugin_view
from skillevaluator.plugin_format_schema import validate_manifest_fields
from skillevaluator.plugin_formats import (
    AGENT_PLUGINS_V1_PROFILE,
    CLAUDE_PROFILE,
    CODEX_PROFILE,
    CURSOR_PROFILE,
    OPENCLAW_PROFILE,
    agent_plugins_schema_version,
    declares_agent_plugins_schema,
)
from skillevaluator.plugin_manifest import (
    agent_plugins_opt_in,
    canonical_manifest_relative,
    locate_plugin_manifest,
    manifest_root_for,
)
from skillevaluator.plugin_paths import PluginRootReader
from skillevaluator.utils.secure_fs import SecurePathError, lstat_walk
from skillevaluator.utils.structured_data import (
    StructuredDataLimitError,
    StructuredDataSyntaxError,
    load_bounded_json,
    load_bounded_yaml,
)
from skillevaluator.validators.url_policy import report_text

MANIFESTS = {
    "claude": ".claude-plugin/plugin.json",
    "codex": ".codex-plugin/plugin.json",
    "cursor": ".cursor-plugin/plugin.json",
    "copilot": ".github/plugin/plugin.json",
    "copilot_alt": ".plugin/plugin.json",
    "root_json": "plugin.json",
    "hermes_native": "plugin.yaml",
    "hermes_native_yml": "plugin.yml",
    "openclaw_native": "openclaw.plugin.json",
    "bundle_yaml": "agent_plugin.yaml",
    "bundle_yml": "agent_plugin.yml",
}
DEFAULT_DIRS = ("skills", "commands", "agents", "hooks")
DECLARED_COMPONENT_KEYS = ("skills", "commands", "agents", "hooks", "mcpServers", "lspServers")
_COMPONENT_KEYS = {
    "skill": "skills",
    "command": "commands",
    "agent": "agents",
    "hook": "hooks",
    "mcp": "mcp",
    "lsp": "lsp",
}
_PRECEDENCE = {
    "claude-code": ("claude",),
    "codex": ("root_json", "codex", "claude", "cursor"),
    "copilot-cli": ("root_json", "claude", "copilot", "copilot_alt"),
    "hermes": ("hermes_native", "hermes_native_yml", "root_json"),
    "openclaw": ("codex", "cursor", "claude", "openclaw_native", "root_json"),
    "opencode": (),
    "pi": (),
}
_NATIVE_UNASSESSED = {"hermes_native", "hermes_native_yml", "openclaw_native", "bundle_yaml", "bundle_yml"}


def _absolute(path: Path) -> Path:
    # Resolve relative spelling, never follow a plugin-controlled symlink.
    return Path(os.path.abspath(os.fspath(path.expanduser())))  # noqa: PTH100


def _manifest_paths(root: Path) -> dict[str, str]:
    """Reuse public admission's physical spelling without asserting loader acceptance."""
    paths = dict(MANIFESTS)
    try:
        location = locate_plugin_manifest(root)
    except (SecurePathError, OSError) as exc:
        # A refused case-variant declaration must also reach coverage reporting.
        relative = Path(getattr(exc, "relative_path", None) or ".")
        canonical = canonical_manifest_relative(relative)
        if canonical is not None:
            for fmt, expected in MANIFESTS.items():
                if canonical.as_posix() == expected:
                    paths[fmt] = relative.as_posix()
        return paths
    if location is not None:
        for candidate in (location, *location.additional):
            canonical = canonical_manifest_relative(candidate.manifest_filename)
            for fmt, expected in MANIFESTS.items():
                if canonical is not None and canonical.as_posix() == expected:
                    paths[fmt] = candidate.manifest_filename
    return paths


def resolve_plugin_root(path: Path) -> Path | None:
    """Recognize a package directory or any supported manifest, including unsafe ones.

    Directory skill ownership respects the portable root-JSON opt-in. Refused
    symlinks and special files still reach explicit coverage reporting.
    """
    path = _absolute(Path(path))
    explicit_manifest = not path.is_dir()
    declared_root = manifest_root_for(path) if explicit_manifest else None
    if declared_root is not None:
        physical = path.relative_to(declared_root)
        canonical = canonical_manifest_relative(physical)
        if canonical is not None and physical != canonical:
            path = declared_root
    # Preserve the current standalone command's manifest-folder ownership,
    # including aliases and filesystem case spelling, before recognizing new
    # reference manifests and refused special files.
    from skillevaluator.harness.plugin import _manifest_folder_location, plugin_root_for

    try:
        folder = path if path.is_dir() else path.parent
        if _manifest_folder_location(folder) is not None or _manifest_folder_location(folder.resolve()) is not None:
            path = plugin_root_for(path, resolve_path=True)
    except (OSError, RuntimeError):
        pass  # Keep an unresolvable alias lexical so discovery reports it.
    if path.is_dir() and not path.is_symlink():
        root = path
    else:
        root = None
        # Match the longest explicit suffix first: the shared manifest helper
        # treats Copilot's nested plugin.json as a root-level portable manifest.
        for relative in sorted(MANIFESTS.values(), key=lambda value: len(Path(value).parts), reverse=True):
            suffix = Path(relative)
            if path.parts[-len(suffix.parts) :] == suffix.parts:
                root = path.parents[len(suffix.parts) - 1]
                break
        if root is None:
            root = manifest_root_for(path)
        if root is None:
            root = path if path.is_symlink() else None
        if root is None:
            return None
    reader = PluginRootReader(root)
    paths = _manifest_paths(root)
    present = {fmt for fmt, rel in paths.items() if reader.kind(PurePosixPath(rel)) != "missing"}
    if not present:
        return None
    if (
        not explicit_manifest
        and present == {"root_json"}
        and any((root / name).is_file() for name in SKILL_MANIFEST_VARIANTS)
    ):
        try:
            raw = reader.read_text(PurePosixPath(paths["root_json"]), PLUGIN_CONFIG_MAX_BYTES, config=True)
        except (SecurePathError, OSError, ValueError):
            pass  # Refused declarations remain explicitly unassessed.
        else:
            if not agent_plugins_opt_in(raw.encode("utf-8")):
                return None
    return root


def is_plugin_root(path: Path) -> bool:
    return resolve_plugin_root(path) is not None


def _finding(
    code: str, message: str, source: str, *, effect: str = "degraded", scope: str = "plugin"
) -> dict[str, str]:
    return {
        "id": f"PLUGIN-{code.removeprefix('PLUGIN-')}",
        "effect": effect,
        "message": message,
        "source_path": source,
        "scope": scope,
        "confidence": "high",
    }


def _manifest_records(reader: PluginRootReader) -> dict[str, dict[str, Any]]:
    records = {}
    for fmt, relative in _manifest_paths(reader.root).items():
        rel = PurePosixPath(relative)
        kind = reader.kind(rel)
        if kind == "missing":
            continue
        record: dict[str, Any] = {
            "path": relative,
            "data": None,
            "problem": None,
            "problem_kind": None,
            "portable": False,
            "case_variant": relative != MANIFESTS[fmt],
        }
        records[fmt] = record
        if kind != "file":
            record["problem"] = "Manifest is not a regular, contained file; it was not read."
            record["problem_kind"] = "unchecked"
            continue
        try:
            text = reader.read_text(rel, PLUGIN_CONFIG_MAX_BYTES, config=True)
            if fmt == "root_json":
                record["portable"] = agent_plugins_opt_in(text.encode("utf-8"))
            data = load_bounded_yaml(text) if rel.suffix in {".yaml", ".yml"} else load_bounded_json(text)
            if not isinstance(data, dict):
                record["problem"] = "Manifest must contain an object."
                record["problem_kind"] = "invalid"
            else:
                record["data"] = data
        except StructuredDataSyntaxError:
            record["problem"] = "Manifest syntax could not be parsed."
            record["problem_kind"] = "invalid"
        except (SecurePathError, StructuredDataLimitError, OSError, ValueError, RecursionError):
            # Parser exceptions can quote inline configuration, including credentials.
            record["problem"] = "Manifest could not be read or parsed within the safe discovery bounds."
            record["problem_kind"] = "unchecked"
    return records


def _select(records: dict[str, dict[str, Any]], harness: str | None) -> str | None:
    order = _PRECEDENCE.get(harness, tuple(MANIFESTS))
    for fmt in order:
        if fmt not in records:
            continue
        if fmt == "root_json" and harness in {"codex", "hermes"} and not records[fmt]["portable"]:
            continue
        return fmt
    # Keep a source identity even for a target which rejects the package.
    return next(iter(records), None)


def _view_profile(fmt: str | None, harness: str | None, portable: bool):
    if fmt == "openclaw_native":
        return OPENCLAW_PROFILE
    if portable and harness != "claude-code":
        # Legacy files are inventoried as ignored components for the existing
        # pinned delivery rules. They are not portable loader declarations.
        return replace(
            AGENT_PLUGINS_V1_PROFILE,
            client_extensions=False,
            default_commands_dir="commands",
            default_agents_dir="agents",
            default_hooks_file="hooks/hooks.json",
        )
    if harness == "codex" or (harness is None and fmt == "codex"):
        # Inventory unsupported packaged kinds too: the pinned profile's
        # untested advisories must survive even though Codex does not select
        # these kinds as normal plugin declarations.
        return replace(CODEX_PROFILE, default_agents_dir="agents", default_lsp_file=".lsp.json")
    if harness is None and fmt == "cursor":
        return CURSOR_PROFILE
    return CLAUDE_PROFILE


def plugin_facts(
    root: Path, *, harness: str | None = None, compatibility: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return a target's selected static view, retaining discovery and coverage evidence.

    ``components`` counts effective, readable members only. ``component_inventory``
    contains provenance, including refused and overridden members, without their
    source text or raw configuration. ``child_skill_paths`` contains only selected
    readable skill manifests; it does not assert that the parent plugin loads.
    """
    root = resolve_plugin_root(root) or _absolute(Path(root))
    reader = PluginRootReader(root)
    records = _manifest_records(reader)
    selected = _select(records, harness)
    package_record = records.get(selected, {})
    compatibility = compatibility or {}
    if harness == "openclaw":
        selected_path = compatibility.get("openclaw_selected_manifest")
        if selected_path:
            selected = next((fmt for fmt, rel in MANIFESTS.items() if rel == selected_path), selected)
        elif compatibility.get("openclaw_native_path"):
            selected = "openclaw_native"
        elif compatibility.get("openclaw_agent_manifest") or records.get("root_json", {}).get("portable"):
            selected = "root_json"
        elif compatibility.get("openclaw_default_layout") or (
            selected not in _NATIVE_UNASSESSED and not compatibility.get("openclaw_manifest_unchecked")
        ):
            selected = None
    if (
        harness == "claude-code"
        and selected != "claude"
        and (selected not in _NATIVE_UNASSESSED or compatibility.get("default_layout"))
    ):
        # The default-folder path does not read another ecosystem's manifest.
        selected = None
    record = records.get(selected, {})
    data = record.get("data")
    # These pinned clients use different JSON/YAML parsers and link policies.
    # Reuse the current compatibility parser facts rather than treating a safe
    # inspection refusal or JSON5/BOM input as a runtime parse rejection.
    if harness == "claude-code" and selected == "claude":
        from skillevaluator.harness.plugin import _UNPARSED, _claude_lenient, _read_manifest_bytes

        try:
            parsed = _claude_lenient(_read_manifest_bytes(root, MANIFESTS["claude"], max_bytes=PLUGIN_CONFIG_MAX_BYTES))
        except (OSError, ValueError, RuntimeError):
            parsed = _UNPARSED
        if parsed is not _UNPARSED:
            data = parsed if isinstance(parsed, dict) else None
        if parsed is not _UNPARSED or compatibility.get("unparsed_claude") or compatibility.get("unchecked_claude"):
            record = {**record, "problem": None}
    elif harness == "openclaw" and selected in {"claude", "codex", "cursor", "root_json"}:
        from skillevaluator.harness.plugin import _openclaw_manifest

        parsed = _openclaw_manifest(root, MANIFESTS[selected], strict_json=selected == "root_json")
        data = parsed if isinstance(parsed, dict) else None
        record = {**record, "problem": None}
    elif selected in {"hermes_native", "hermes_native_yml"}:
        # Native Hermes permits null and has dialect-sensitive YAML. Its
        # current dedicated parser distinguishes invalid from uninspected.
        record = {**record, "problem": None}
    relative = record.get("path")
    source = reader.display(relative or ".")
    portable = bool(selected == "root_json" and declares_agent_plugins_schema(data))
    facts: dict[str, Any] = {
        **compatibility,
        "root": str(root),
        "harness": harness,
        "manifest_path": source if selected else None,
        "manifest_format": "agent_plugins_v1" if portable else selected,
        "package_manifest_path": reader.display(package_record["path"]) if package_record else None,
        "plugin_name": root.name,
        "manifest_invalid": bool(record.get("problem")),
        "schema_unassessed": False,
        "declares_components": bool(isinstance(data, dict) and any(key in data for key in DECLARED_COMPONENT_KEYS)),
        "any_manifest": bool(data is not None),
        "default_dirs": any(reader.kind(PurePosixPath(folder)) == "dir" for folder in DEFAULT_DIRS),
        "components": dict.fromkeys(_COMPONENT_KEYS.values(), 0),
        "max_skill_bytes": 0,
        "child_skill_paths": [],
        "component_inventory": [],
        "discovery_findings": [],
        "coverage": "assessed",
        "discovery_complete": True,
        "skill_namespace": None,
    }
    for fmt in MANIFESTS:
        facts[f"fmt_{fmt}"] = fmt == selected and data is not None
    facts["fmt_copilot"] = facts["fmt_copilot"] or facts.pop("fmt_copilot_alt")
    # Format-presence facts still drive pinned cross-format exceptions. The
    # selected manifest is separately represented by manifest_path/format.
    if harness == "openclaw":
        facts.update({key: value for key, value in compatibility.items() if key.startswith("fmt_")})
    elif harness == "hermes":
        facts["fmt_hermes_native"] = compatibility.get("fmt_hermes_native", False)
    if selected == "hermes_native_yml":
        facts["manifest_format"] = "hermes_native"
    version = agent_plugins_schema_version(data.get("$schema")) if portable else None
    facts["fmt_agent_v1"] = portable and version == "1.0.0"
    issues = facts["discovery_findings"]
    if record.get("case_variant") or (selected is None and package_record.get("case_variant")):
        physical = record if selected is not None else package_record
        facts.update(
            manifest_path=reader.display(physical["path"]),
            manifest_invalid=False,
            manifest_unchecked=True,
            coverage="unassessed",
            discovery_complete=False,
        )
        issues.append(
            _finding(
                "MANIFEST-CASE-UNASSESSED",
                "The manifest uses a non-canonical filename. Target discovery preserves its physical path; "
                "loader acceptance on case-sensitive filesystems is outside the pinned compatibility coverage.",
                facts["manifest_path"],
            )
        )
        return facts
    if harness == "claude-code":
        facts["manifest_invalid"] = bool(compatibility.get("unparsed_claude") or compatibility.get("nameless_claude"))
        if compatibility.get("unchecked_claude"):
            facts["coverage"] = "unassessed"
            facts["discovery_complete"] = False
            return facts
    elif harness == "openclaw":
        facts["manifest_invalid"] = bool(compatibility.get("openclaw_manifest_invalid"))
        if compatibility.get("openclaw_manifest_unchecked"):
            facts["coverage"] = "unassessed"
            facts["discovery_complete"] = False
            return facts
    if isinstance(data, dict):
        name = data.get("id" if selected == "openclaw_native" else "name")
        if isinstance(name, str) and name:
            facts["plugin_name"] = report_text(name, 128)
    if record.get("problem"):
        unchecked = record.get("problem_kind") == "unchecked" or selected in _NATIVE_UNASSESSED
        facts["manifest_invalid"] = not unchecked
        facts["manifest_unchecked"] = unchecked
        issues.append(
            _finding(
                "MANIFEST-UNCHECKED" if unchecked else "MANIFEST-INVALID",
                record["problem"],
                source,
                effect="degraded" if unchecked else "not_loaded",
            )
        )
        facts["coverage"] = "unassessed" if unchecked else "partial"
        facts["discovery_complete"] = False
        return facts
    if portable and version != "1.0.0":
        if version is None:
            issues.append(
                _finding(
                    "SCHEMA-INVALID",
                    "The Agent Plugins schema identifier is invalid; use an exact plugin schema "
                    "URL with a numeric major.minor.patch version.",
                    source,
                    effect="not_loaded",
                )
            )
            facts["manifest_invalid"] = True
        else:
            issues.append(
                _finding(
                    "SCHEMA-UNASSESSED",
                    f"Agent Plugins schema {version} is well-formed but outside the pinned "
                    "1.0.0 coverage. Plugin loading is unassessed; no acceptance or rejection is predicted.",
                    source,
                )
            )
            facts["schema_unassessed"] = True
        facts["coverage"] = "unassessed"
        facts["discovery_complete"] = False
        return facts
    if selected in _NATIVE_UNASSESSED:
        facts["coverage"] = "unassessed"
        issues.append(
            _finding(
                "FORMAT-UNASSESSED",
                "This native or bundle-reference format is recognized, but the pinned "
                "HarnessCheck profiles do not model its plugin loading and runtime registrations.",
                source,
            )
        )
        if selected != "openclaw_native":
            # References and native Python entrypoints are not portable member skills.
            facts["discovery_complete"] = False
            return facts
    profile = _view_profile(selected, harness, portable)
    if harness not in {None, *_PRECEDENCE}:
        facts["coverage"] = "unassessed"
        issues.append(
            _finding("TARGET-UNASSESSED", "No manifest discovery adapter is defined for this harness profile.", source)
        )
    elif (
        harness in {"copilot-cli", "openclaw", "hermes"}
        and not portable
        and facts["declares_components"]
        and selected not in _NATIVE_UNASSESSED
    ):
        facts["coverage"] = "partial"
        issues.append(
            _finding(
                "DECLARATIONS-UNASSESSED",
                "Declared component paths are inventoried using the package format; "
                "their interpretation by this target is outside the pinned default-layout canaries.",
                source,
            )
        )
    view_data = data
    if harness == "claude-code" and selected != "claude":
        view_data = None  # Claude's manifestless/default-folder path, not a foreign manifest's declarations.
        facts["plugin_name"] = root.name
    if (harness in {"codex", "claude-code", None} or selected == "claude" or portable) and isinstance(view_data, dict):
        schema_profile = profile.manifest_type
        for issue in validate_manifest_fields(schema_profile, view_data):
            if issue.level == "note":
                continue
            if harness == "claude-code" and issue.field in {"name", "mcpServers"}:
                # Current pinned rules own name acceptance and the collector's
                # manifest-vs-config distinction for declared MCP servers.
                continue
            if harness == "openclaw":
                continue  # Bundle acceptance is owned by its JSON5 loader facts.
            effect = "not_loaded" if issue.level == "error" else "advisory"
            issues.append(
                _finding(
                    "MANIFEST-FIELD",
                    f"Selected manifest field '{report_text(issue.field, 80)}' has a "
                    f"{issue.error} schema issue for this discovery format.",
                    source,
                    effect=effect,
                )
            )
            if issue.level == "error":
                facts["manifest_invalid"] = True
    discovery = discover_plugin_view(reader, view_data, profile=profile, contained=True, manifest_rel=relative or ".")
    # Agent Plugins namespaces are client-specific. Inspect only the selected
    # client's documented component directory, and retain an explicit coverage gap
    # for extension interpretation beyond the pinned portable canaries.
    namespace = {"codex": "com.openai", "copilot-cli": "com.github.copilot"}.get(harness)
    extensions = data.get("extensions") if portable and isinstance(data, dict) else None
    if (
        portable
        and namespace
        and (
            reader.kind(PurePosixPath(namespace)) != "missing"
            or (isinstance(extensions, dict) and namespace in extensions)
        )
    ):
        facts["coverage"] = "partial"
        issues.append(
            _finding(
                "EXTENSION-UNASSESSED",
                "The selected client namespace is present; its extension loading behavior "
                "is outside the pinned portable-plugin canaries.",
                source,
            )
        )
    for finding in discovery.findings:
        if harness == "claude-code" and finding.check_name.startswith("mcp_"):
            # The pinned MCP collector distinguishes rejected manifest fields
            # from optional config files that Claude skips. Its specific
            # rules and usable-server count already report those outcomes.
            continue
        effect = "degraded" if finding.severity.value in {"high", "critical", "medium"} else "advisory"
        if profile.rejects_undotted_paths and finding.check_name == "plugin_component_path_style":
            effect = "not_loaded"
            facts["manifest_invalid"] = True
        # Scope and check identity are useful; raw parsing diagnostics and config
        # values belong to other validators and must not enter compatibility JSON.
        issues.append(
            _finding(
                finding.check_name.upper().replace("_", "-"),
                f"Plugin component discovery reported {finding.check_name.replace('_', ' ')}. "
                "Inspect the declared component and its source path.",
                finding.file_path,
                effect=effect,
                scope="component",
            )
        )
    mcp_shapes: dict[str, str] = {}
    flat_mcp_count = 0
    for member in discovery.components:
        selected_member = member.effective and not member.problem
        mcp_shape = None
        if member.type == "mcp" and member.effective and not member.problem:
            if member.mcp is not None and member.mcp.source == "inline":
                mcp_shape = "inline"
            elif member.path:
                if member.path not in mcp_shapes:
                    try:
                        payload = load_bounded_json(
                            reader.read_text(PurePosixPath(member.path), PLUGIN_CONFIG_MAX_BYTES, config=True)
                        )
                    except (SecurePathError, OSError, ValueError, StructuredDataLimitError, StructuredDataSyntaxError):
                        mcp_shapes[member.path] = "unassessed"
                    else:
                        mcp_shapes[member.path] = (
                            "wrapped" if isinstance(payload, dict) and "mcpServers" in payload else "flat"
                        )
                mcp_shape = mcp_shapes[member.path]
            config = member.config
            runnable = isinstance(config, dict) and any(
                isinstance(config.get(key), str) and config[key] for key in ("command", "url")
            )
            if not runnable:
                selected_member = False
                if facts["coverage"] == "assessed":
                    facts["coverage"] = "partial"
                issues.append(
                    _finding(
                        "MCP-UNASSESSED",
                        "This MCP declaration has no supported command or URL configuration; "
                        "its delivery cannot be assessed.",
                        reader.display(member.path) if member.path else source,
                        scope="component",
                    )
                )
            elif mcp_shape == "flat":
                flat_mcp_count += 1
                # The inventory accepts bare maps, but only Claude's pinned
                # compatibility profile covers delivery from that shape.
                if harness != "claude-code":
                    selected_member = False
            elif mcp_shape == "unassessed":
                selected_member = False
                facts["coverage"] = "partial"
                issues.append(_finding("MCP-UNASSESSED", "MCP source shape could not be safely assessed.", source))
        ignored = portable and member.type in {"command", "agent", "hook"}
        inventory = {
            "type": member.type,
            "name": f"{member.type} ({member.problem})" if member.problem else report_text(member.name, 128),
            "path": reader.display(member.path) if member.path else None,
            "declared_by": source,
            "origin": member.origin,
            "effective": member.effective,
            "problem": member.problem,
            "discovery_role": "ignored" if ignored else "selected",
        }
        facts["component_inventory"].append(inventory)
        if member.type == "mcp":
            inventory["source_shape"] = mcp_shape
            inventory["compatibility_counted"] = selected_member
        if not selected_member:
            continue
        if member.type in _COMPONENT_KEYS:
            count = 1
            if member.type == "hook" and isinstance(member.config, dict):
                hooks = member.config.get("hooks", member.config)
                count = len(hooks) if isinstance(hooks, dict) else 0
            facts["components"][_COMPONENT_KEYS[member.type]] += count
        if member.type == "skill" and member.path and member.text is not None:
            for variant in SKILL_MANIFEST_VARIANTS:
                rel = PurePosixPath(member.path) / variant
                if reader.kind(rel) == "file":
                    facts["child_skill_paths"].append(reader.display(rel))
                    metadata = lstat_walk(reader.root, rel).metadata
                    if metadata is not None and stat.S_ISREG(metadata.st_mode):
                        facts["max_skill_bytes"] = max(facts["max_skill_bytes"], metadata.st_size)
                    break
        elif member.type not in _COMPONENT_KEYS and selected not in _NATIVE_UNASSESSED:
            facts["coverage"] = "partial"
            issues.append(
                _finding(
                    "COMPONENT-UNASSESSED",
                    f"The {member.type} component is inventoried but has no pinned HarnessCheck delivery rule.",
                    inventory["path"] or source,
                    scope="component",
                )
            )
    facts["mcp_flat"] = max(facts.get("mcp_flat", 0), flat_mcp_count)
    facts["child_skill_paths"] = sorted(set(facts["child_skill_paths"]))
    facts["discovery_complete"] = discovery.complete and not facts["manifest_invalid"]
    if not facts["discovery_complete"] and facts["coverage"] == "assessed":
        facts["coverage"] = "partial"
    if not facts["discovery_complete"] and not facts["manifest_invalid"]:
        mcp_only = (
            harness == "claude-code"
            and bool(discovery.findings)
            and all(finding.check_name.startswith("mcp_") for finding in discovery.findings)
        )
        if not mcp_only:
            issues.append(
                _finding(
                    "DISCOVERY-INCOMPLETE",
                    "Component discovery is incomplete because a declaration, file, or traversal "
                    "could not be fully assessed. Missing inventory is not evidence that the plugin adds nothing.",
                    source,
                )
            )
    if harness in {"codex", "claude-code"}:
        facts["skill_namespace"] = facts["plugin_name"]
    return facts
