# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static plugin facts and per-harness plugin rules.

A profile's ``plugin`` section has ``rules`` (format acceptance, same expression
language as skill rules) and ``components`` (what the pinned harness version did
with each component kind in canary probes, or that no valid probe covered it).
A profile may set ``mcp_flat`` when the harness reads a ``.mcp.json`` with
top-level server entries. The overlay is advisory by default; normal Tier 1 policy controls gating.
"""

from __future__ import annotations

import errno
import functools
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from yaml.events import (
    AliasEvent,
    CollectionEndEvent,
    CollectionStartEvent,
    DocumentStartEvent,
    MappingStartEvent,
    ScalarEvent,
)

from skillevaluator.constants import CONTENT_DEDUP_MAX_DISCOVERED_PATHS, PLUGIN_CONFIG_MAX_BYTES
from skillevaluator.harness.overlay import (
    _EFFECT_RANK,
    _NO_TARGET,
    HarnessResult,
    ProfileError,
    _check_rules,
    _rule_findings,
    version_finding,
)
from skillevaluator.harness.plugin_discovery import (
    plugin_facts as discovered_plugin_facts,
)
from skillevaluator.harness.plugin_discovery import (
    resolve_plugin_root,
)
from skillevaluator.plugin_format_schema import _claude_name_refused_by_path
from skillevaluator.plugin_mcp import (
    bundled_mcp_config_path,
    collect_mcp_declarations,
    flat_mcp_endpoints,
    has_mcp_endpoint,
)
from skillevaluator.plugin_paths import PluginRootReader
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot, stat_is_link_or_reparse
from skillevaluator.utils.structured_data import (
    StructuredDataError,
    StructuredDataLimitError,
    StructuredDataSyntaxError,
    _reject_json_constant,
    iter_bounded_yaml_events,
    load_bounded_json,
    load_bounded_yaml,
)

MANIFESTS = {
    "claude": ".claude-plugin/plugin.json",
    "codex": ".codex-plugin/plugin.json",
    "cursor": ".cursor-plugin/plugin.json",
    "copilot": ".github/plugin/plugin.json",
    "copilot_alt": ".plugin/plugin.json",
    "root_json": "plugin.json",
    "bundle_yaml": "agent_plugin.yaml",
    "bundle_yml": "agent_plugin.yml",
}
AGENT_PLUGINS_SCHEMA = "https://agent-plugins.org/schemas/"
HERMES_NATIVE_MANIFESTS = ("plugin.yaml", "plugin.yml")
# OpenClaw v2026.10.9 selects the first present client manifest before reading it.
OPENCLAW_CLIENT_MANIFESTS = tuple(MANIFESTS[fmt] for fmt in ("codex", "cursor", "claude"))
OPENCLAW_AGENT_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
OPENCLAW_NATIVE_MANIFEST = "openclaw.plugin.json"
ROOT_MANIFESTS = frozenset(rel for rel in MANIFESTS.values() if "/" not in rel) | {
    OPENCLAW_NATIVE_MANIFEST,
    *HERMES_NATIVE_MANIFESTS,
}
OPENCLAW_PACKAGE_FILE = "package.json"
OPENCLAW_PACKAGE_EXTENSIONS = f"{OPENCLAW_PACKAGE_FILE}#openclaw.extensions"
OPENCLAW_NATIVE_ENTRIES = ("index.ts", "index.js", "index.mjs", "index.cjs")
OPENCLAW_DEFAULT_MARKERS = (
    "skills",
    "commands",
    "agents",
    "hooks/hooks.json",
    ".mcp.json",
    ".lsp.json",
    "settings.json",
)
COMPONENTS = {
    "skills": lambda r: len(_skill_sizes(r)),
    "commands": lambda r: len(list((r / "commands").rglob("*.md"))) if _is_dir(r / "commands") else 0,
    "agents": lambda r: len(list((r / "agents").rglob("*.md"))) if _is_dir(r / "agents") else 0,
    "hooks": lambda r: _json_keys(r / "hooks" / "hooks.json", "hooks") or _json_keys(r / "hooks.json", "hooks"),
    "lsp": lambda r: _json_keys(r / ".lsp.json"),
}
# Folders a harness can pick up without any manifest (Claude Code inline plugins).
DEFAULT_DIRS = ("skills", "commands", "agents", "hooks")
# Root files that, with the folders above, make up the default Claude Code layout.
DEFAULT_FILES = (".mcp.json", ".lsp.json")
# Manifest keys that only describe the plugin. Any other key may declare or configure something a harness loads.
METADATA_KEYS = (
    "$schema",
    "name",
    "displayName",
    "version",
    "description",
    "keywords",
    "license",
    "author",
    "homepage",
    "repository",
)
# Top-level documentation and housekeeping entries, which add nothing to a plugin. A documentation file
# has exactly one of these names and no extension or a plain-text one; any other name may be code.
DOC_NAMES = ("readme", "license", "licence", "notice", "changelog")
DOC_SUFFIXES = ("", ".md", ".txt", ".rst")
HOUSEKEEPING = (".git", ".gitignore", ".gitattributes", ".DS_Store")
# Manifest rejection checks from the MCP collector, distinct from broken config files the client can skip.
MCP_MANIFEST_REJECTION_CHECKS = {"plugin_component_path_style", "mcp_servers_not_object", "mcp_servers_entry_invalid"}
# What a component outcome means for the plugin's status. Outcomes come from canary probes.
# Only a negative result from a valid probe degrades the plugin; ``untested`` is a note for a kind no
# valid probe covered on that harness. Where a result holds for one bundle format or one shape of
# component only, a profile rule whose id ends in the kind (HM-PLUGIN-MCP) replaces the generic finding
# and says what was tested.
OUTCOME_EFFECT = {
    "delivered": None,
    "listed": None,
    "runs": None,
    "deferred": "advisory",
    "trust_gated": "advisory",
    "untested": "advisory",
    "registered": "degraded",
    "not_observed": "degraded",
}
OUTCOME_TEXT = {
    "trust_gated": "{n} {kind}: run only after the user trusts the plugin's current content (or with a per-run trust bypass).",
    "deferred": "{n} {kind}: registered; tool schemas reach the model only when it searches for or asks to use them.",
    "untested": "{n} {kind}: not tested on this harness.",
    "registered": "{n} {kind}: started or registered, but nothing reached the model when tested.",
    "not_observed": "{n} {kind}: did not reach the model or run when tested.",
}
OUTCOME_FIX = {"untested": "Try them on this harness before you rely on them."}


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


def _exists(path: Path) -> bool:
    """Keep existing nonregular paths eligible for OpenClaw's format selection."""
    try:
        return path.exists()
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


def _mcp_file_counts(reader: PluginRootReader, filename: str) -> tuple[int, int]:
    """Count entries in the generic wrapped format and usable endpoints in the flat format."""
    path = bundled_mcp_config_path(reader, PurePosixPath(filename))
    if path is None:
        return 0, 0
    try:
        data = load_bounded_json(reader.read_text(path, PLUGIN_CONFIG_MAX_BYTES, config=True))
    except (SecurePathError, StructuredDataLimitError):
        return 0, 0
    except StructuredDataError:
        return 1, 0  # Preserve the generic indication that an unreadable JSON config is present.
    if isinstance(data, dict) and "mcpServers" not in data:
        return 0, len(flat_mcp_endpoints(data))
    servers = data["mcpServers"] if isinstance(data, dict) else data
    return (len(servers) if isinstance(servers, (dict, list)) else 1), 0


def _is_doc(name: str) -> bool:
    lowered = Path(name.lower())
    return lowered.stem in DOC_NAMES and lowered.suffix in DOC_SUFFIXES


def _present(path: Path, link: bool = False) -> bool:
    """Whether something is there (with ``link``: whether it is a link).

    A dangling or looping link is not there. An entry that cannot be examined counts as there, so a
    folder is never called empty because of something this check could not look at.
    """
    try:
        info = path.lstat() if link else path.stat()
    except OSError as exc:
        return exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)
    return stat_is_link_or_reparse(info) if link else True


def _has_other_files(root: Path) -> bool:
    """Whether the folder holds anything besides its manifests, plain documentation and housekeeping files.

    Any other file may be a component this check does not model, or one in a place or a shape it does
    not read, so only a folder without any can be called empty. Broken links do not count. No file is
    opened, and a subfolder that cannot be listed counts as holding something.
    """
    manifests = {root / rel for rel in (*MANIFESTS.values(), *HERMES_NATIVE_MANIFESTS)}
    unlisted: list[OSError] = []
    visited = 0
    for folder, dirnames, filenames in os.walk(root, onerror=unlisted.append):
        visited += 1 + len(dirnames) + len(filenames)
        if visited > CONTENT_DEDUP_MAX_DISCOVERED_PATHS:
            return True
        here = Path(folder)
        filenames = [name for name in filenames if name not in HOUSEKEEPING]
        if here == root:
            dirnames[:] = [name for name in dirnames if name not in HOUSEKEEPING]
            filenames = [name for name in filenames if not _is_doc(name)]
        linked_folders = {name for name in dirnames if _present(here / name, link=True)}
        dirnames[:] = [name for name in dirnames if name not in linked_folders]
        if any((here / name) not in manifests and _present(here / name) for name in (*filenames, *linked_folders)):
            return True
    return bool(unlisted)


def _select_hermes_manifest(root: Path) -> str:
    """Use Hermes's native manifest order and advance only when a path is absent."""
    for filename in HERMES_NATIVE_MANIFESTS:
        try:
            (root / filename).stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            # Keep an inaccessible candidate selected so it can be reported as unchecked.
            pass
        return filename
    return ""


_HERMES_PLAIN_KEY = re.compile(r"[a-zA-Z_][a-zA-Z_0-9.-]*")
_HERMES_TYPED_KEYS = frozenset(("y", "n", "yes", "no", "on", "off", "true", "false", "null"))
_HERMES_DECIMAL_SCALAR = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")


def _hermes_yaml_is_unambiguous(source: str) -> bool:
    """Check the complete YAML stream before deciding whether local construction is reliable."""
    # Each mapping alternates key and value nodes. A sequence has no key positions.
    key_positions: list[bool | None] = []
    anchors: set[str] = set()
    seen_document = False
    unambiguous = True
    for event in iter_bounded_yaml_events(source):
        if isinstance(event, DocumentStartEvent):
            if seen_document:
                raise StructuredDataSyntaxError("A native Hermes manifest must contain one YAML document")
            seen_document = True
            if event.version or event.tags:
                unambiguous = False
            continue
        if isinstance(event, CollectionEndEvent):
            key_positions.pop()
            continue
        if not isinstance(event, (ScalarEvent, AliasEvent, CollectionStartEvent)):
            continue
        tagged_string = isinstance(event, ScalarEvent) and event.tag == "tag:yaml.org,2002:str"
        if isinstance(event, AliasEvent):
            if event.anchor not in anchors:
                raise StructuredDataSyntaxError("A native Hermes manifest refers to an undefined YAML anchor")
        else:
            if event.tag is not None and not tagged_string:
                unambiguous = False
            if event.anchor is not None:
                if event.anchor in anchors:
                    unambiguous = False
                anchors.add(event.anchor)
        if not key_positions and isinstance(event, ScalarEvent) and event.style is None and not tagged_string:
            scalar = event.value
            if (
                scalar not in ("", "~")
                and not _HERMES_DECIMAL_SCALAR.fullmatch(scalar)
                and (not _HERMES_PLAIN_KEY.fullmatch(scalar) or scalar.casefold() in ("y", "n"))
            ):
                unambiguous = False
        if key_positions and (is_key := key_positions[-1]) is not None:
            if is_key and (
                not isinstance(event, ScalarEvent)
                or (
                    event.style is None
                    and not tagged_string
                    and (not _HERMES_PLAIN_KEY.fullmatch(event.value) or event.value.casefold() in _HERMES_TYPED_KEYS)
                )
            ):
                unambiguous = False
            key_positions[-1] = not is_key
        if isinstance(event, CollectionStartEvent):
            key_positions.append(True if isinstance(event, MappingStartEvent) else None)
    return unambiguous


def _hermes_manifest_status(root: Path, filename: str) -> Literal["valid", "invalid", "unchecked", "runtime_only"]:
    """Inspect a selected native manifest without reading outside the plugin."""
    try:
        raw = _read_manifest_bytes(root, filename, max_bytes=PLUGIN_CONFIG_MAX_BYTES)
    except (OSError, ValueError, RuntimeError):
        return "unchecked"
    try:
        source = raw.decode("utf-8-sig")
        if not _hermes_yaml_is_unambiguous(source):
            return "unchecked"
        data = load_bounded_yaml(source)
    except (StructuredDataLimitError, RecursionError, OverflowError):
        return "unchecked"
    except (UnicodeDecodeError, StructuredDataSyntaxError):
        return "invalid"
    if data is None or isinstance(data, dict):
        return "valid"
    # Runtime discovery uses empty defaults for falsey values. The installer requires a mapping or null.
    return "invalid" if data else "runtime_only"


_UNPARSED = object()
_UNCHECKED_MANIFEST = object()


def _name(data: Any) -> str:
    """The manifest's ``name`` when it is a non-empty string, else ``""``."""
    name = data.get("name") if isinstance(data, dict) else None
    return name if isinstance(name, str) else ""


def _declares_components(data: Any) -> bool:
    return isinstance(data, dict) and any(key not in METADATA_KEYS for key in data)


def _claude_name_invalid(data: Any) -> bool:
    name = _name(data)
    return not name or _claude_name_refused_by_path(name)


def _read_manifest_bytes(root: Path, relative: str, *, max_bytes: int | None = None) -> bytes:
    """Read shared profile facts within the plugin, including through an in-root alias."""
    root = root.resolve(strict=True)
    target = (root / relative).resolve(strict=True)
    relative_target = target.relative_to(root)
    metadata = target.stat()
    limit = metadata.st_size if max_bytes is None else max_bytes
    with SecureRoot(root) as secure_root:
        raw, _ = secure_root.read_bytes(relative_target, limit, expected=metadata)
    return raw


def _claude_lenient(raw: bytes) -> Any:
    """Parse a manifest like Claude Code, replacing invalid UTF-8 and dropping an initial BOM."""
    try:
        source = raw.decode("utf-8", "replace").removeprefix("\ufeff")
        return json.loads(source, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return _UNPARSED


# After JSON5 parsing, skip comments and strings to find escapes in bare object keys.
_JSON5_ESCAPE_TOKENS = re.compile(
    r"""//[^\r\n\u2028\u2029]*|/\*[\s\S]*?\*/|"(?:[^"\\]|\\[\s\S])*"|'(?:[^'\\]|\\[\s\S])*'|(\\u[0-9a-fA-F]{4})"""
)
_LINKED_AGENT_MANIFEST = object()


def _openclaw_manifest(root: Path, relative: str, *, strict_json: bool = False) -> Any:
    """Read a manifest within the plugin root, using OpenClaw's size and link policy."""
    try:
        with SecureRoot(root.resolve(strict=True)) as secure_root:
            raw, info = secure_root.read_bytes(Path(relative), PLUGIN_CONFIG_MAX_BYTES, allow_hardlinks=strict_json)
        source = raw.decode("utf-8", "replace")
        if strict_json:
            data = json.loads(source, parse_int=float, parse_constant=_reject_json_constant)
            # Portable schema detection permits hard links. Loading a selected local bundle rejects them.
            if isinstance(data, dict) and data.get("$schema") == OPENCLAW_AGENT_SCHEMA and info.st_nlink != 1:
                return _LINKED_AGENT_MANIFEST
            return data
        # JSON5 also accepts the nonstandard constants that json.loads accepts by default.
        try:
            return json.loads(source, parse_int=float)
        except json.JSONDecodeError:
            import json5

            data = json5.loads(source)
            # Python and OpenClaw's JavaScript decoder disagree on some escaped bare keys.
            if r"\u" in source and any(token.group(1) for token in _JSON5_ESCAPE_TOKENS.finditer(source)):
                return _UNCHECKED_MANIFEST
            return data
    except RecursionError:
        return _UNCHECKED_MANIFEST
    except (OSError, ValueError, RuntimeError):
        return _UNPARSED


def _openclaw_package_extensions(reader: PluginRootReader) -> Literal["absent", "declared", "invalid", "unchecked"]:
    """Classify the package declaration that OpenClaw checks before bundle discovery."""
    if reader.kind(PurePosixPath(OPENCLAW_PACKAGE_FILE)) != "file":
        return "absent"
    try:
        with SecureRoot(reader.root) as secure_root:
            raw, _ = secure_root.read_bytes(Path(OPENCLAW_PACKAGE_FILE), PLUGIN_CONFIG_MAX_BYTES)
        package = load_bounded_json(raw.decode("utf-8", "replace"))
    except (OSError, SecurePathError, StructuredDataLimitError):
        return "unchecked"
    except StructuredDataSyntaxError:
        return "absent"

    metadata = package.get("openclaw") if isinstance(package, dict) else None
    if metadata is None:
        return "absent"
    if not isinstance(metadata, dict):
        return "invalid"
    entries = metadata.get("extensions")
    if entries is None:
        return "absent"
    if (
        not isinstance(entries, list)
        or not entries
        or any(not isinstance(entry, str) or not entry.strip() for entry in entries)
    ):
        return "invalid"
    # This branch consumes the directory even if no declared entry resolves.
    return "declared"


def _openclaw_native_fallback_is_file(reader: PluginRootReader, entry: str) -> bool:
    """Recognize a regular root entrypoint or an alias to a file within the plugin."""
    kind = reader.kind(PurePosixPath(entry))
    if kind != "link":
        return kind == "file"
    try:
        root = reader.root.resolve(strict=True)
        target = (root / entry).resolve(strict=True).relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return False
    return PluginRootReader(root).kind(PurePosixPath(*target.parts)) == "file"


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
    if not _is_dir(path):
        return resolve_plugin_root(path) is not None
    in_manifest_folder = _manifest_folder_location(path) is not None
    return (
        _is_file(path / OPENCLAW_NATIVE_MANIFEST)
        or any(_is_file(path / rel) for fmt, rel in MANIFESTS.items() if fmt != "root_json" or not in_manifest_folder)
        or bool(_select_hermes_manifest(path))
    )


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


def _compatibility_facts(root: Path, *, inventory: bool = True) -> dict[str, Any]:
    """Facts about a plugin folder: manifest formats, manifest validity, name and component counts.

    ``invalid_claude`` indicates a Claude manifest that fails strict UTF-8 JSON.
    ``unparsed_claude`` also fails the more lenient decode Claude Code does.
    ``unchecked_claude`` indicates that the manifest could not be inspected safely.
    ``nameless_claude`` covers missing names and names refused by Claude Code's path loader.
    ``default_dirs`` is any default component folder; ``default_layout`` also counts a root ``.mcp.json``
    or ``.lsp.json``. OpenClaw uses separate facts for its selected manifest and default markers.
    ``declares_components`` says a manifest has a key beyond the descriptive ones, or is not an object.
    ``mcp_flat`` counts servers a ``.mcp.json`` names without the ``mcpServers`` wrapper, and
    ``mcp_claude`` counts usable default servers and any effective declarations from the Claude manifest.
    ``other_files`` says the folder holds something besides manifests and documentation.
    """
    facts: dict[str, Any] = {"plugin_name": root.name, "manifest_invalid": False, "declares_components": False}
    facts["invalid_claude"] = facts["unchecked_claude"] = False
    facts["nameless_claude"] = facts["unparsed_claude"] = facts["claude_declares_components"] = False
    claude_manifest = None
    for fmt, rel in MANIFESTS.items():
        path = root / rel
        facts[f"fmt_{fmt}"] = _is_file(path)
        if not facts[f"fmt_{fmt}"] or path.suffix != ".json":
            continue
        try:
            raw = _read_manifest_bytes(root, rel, max_bytes=None if inventory else PLUGIN_CONFIG_MAX_BYTES)
        except (OSError, ValueError, RuntimeError):
            facts["manifest_invalid"] = True
            facts[f"fmt_{fmt}"] = False
            if fmt == "claude":
                facts["unchecked_claude"] = True
            continue
        try:
            data = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            facts["manifest_invalid"] = True
            facts[f"fmt_{fmt}"] = False
            if fmt == "claude":
                facts["invalid_claude"] = True
                lenient = _claude_lenient(raw)
                facts["unparsed_claude"] = lenient is _UNPARSED
                facts["nameless_claude"] = lenient is not _UNPARSED and _claude_name_invalid(lenient)
                facts["claude_declares_components"] = _declares_components(lenient)
                if isinstance(lenient, dict):
                    claude_manifest = lenient
            continue
        if name := _name(data):
            facts["plugin_name"] = name
        if fmt == "claude":
            facts["nameless_claude"] = _claude_name_invalid(data)
        if not isinstance(data, dict) or _declares_components(data):
            facts["declares_components"] = True
        if fmt == "claude" and isinstance(data, dict):
            claude_manifest = data
        if fmt == "root_json":
            facts["fmt_agent_v1"] = isinstance(data, dict) and str(data.get("$schema", "")).startswith(
                AGENT_PLUGINS_SCHEMA
            )
    facts["fmt_copilot"] = facts["fmt_copilot"] or facts.pop("fmt_copilot_alt")
    facts.setdefault("fmt_agent_v1", False)
    hermes_manifest = _select_hermes_manifest(root)
    facts["fmt_hermes_native"] = bool(hermes_manifest)
    facts["hermes_native_manifest"] = hermes_manifest
    facts["hermes_manifest_status"] = _hermes_manifest_status(root, hermes_manifest) if hermes_manifest else "absent"
    facts["any_manifest"] = any(v for k, v in facts.items() if k.startswith("fmt_"))
    facts["default_dirs"] = any(_is_dir(root / d) for d in DEFAULT_DIRS)
    facts["default_layout"] = facts["default_dirs"] or any(_is_file(root / f) for f in DEFAULT_FILES)
    reader = PluginRootReader(root)
    package_extensions = _openclaw_package_extensions(reader)
    check_bundle = package_extensions == "absent"
    selected = next((rel for rel in OPENCLAW_CLIENT_MANIFESTS if _exists(root / rel)), "") if check_bundle else ""
    manifest = _openclaw_manifest(root, selected) if selected else None
    has_native_manifest = _exists(root / OPENCLAW_NATIVE_MANIFEST)
    native_manifest = check_bundle and not selected and has_native_manifest
    agent_path = MANIFESTS["root_json"]
    agent_manifest = (
        _openclaw_manifest(root, agent_path, strict_json=True)
        if check_bundle and not selected and not native_manifest
        else None
    )
    agent_selected = isinstance(agent_manifest, dict) and agent_manifest.get("$schema") == OPENCLAW_AGENT_SCHEMA
    agent_linked = agent_manifest is _LINKED_AGENT_MANIFEST
    agent_name_invalid = agent_selected and not _name(agent_manifest).strip()
    manifest_invalid = agent_linked or (
        bool(selected) and manifest is not _UNCHECKED_MANIFEST and not isinstance(manifest, dict)
    )
    if agent_linked or agent_name_invalid:
        selected = agent_path
    facts["openclaw_agent_manifest"] = agent_selected or agent_linked
    facts["openclaw_agent_name_invalid"] = agent_name_invalid
    facts["openclaw_selected_manifest"] = selected
    facts["openclaw_manifest_invalid"] = manifest_invalid
    unchecked_manifest = ""
    if package_extensions == "unchecked":
        unchecked_manifest = OPENCLAW_PACKAGE_FILE
    elif manifest is _UNCHECKED_MANIFEST or agent_manifest is _UNCHECKED_MANIFEST:
        unchecked_manifest = selected or agent_path
    facts["openclaw_manifest_unchecked"] = bool(unchecked_manifest)
    facts["openclaw_unchecked_manifest"] = unchecked_manifest
    facts["openclaw_package_invalid"] = package_extensions == "invalid"

    native_path = OPENCLAW_NATIVE_MANIFEST if native_manifest else ""
    if package_extensions == "declared":
        native_path = OPENCLAW_PACKAGE_EXTENSIONS
    elif (
        check_bundle
        and not (native_manifest or unchecked_manifest)
        and (not (selected or agent_selected) or manifest_invalid or agent_name_invalid)
    ):
        default_entry = next((rel for rel in OPENCLAW_NATIVE_ENTRIES if _exists(root / rel)), "")
        if not selected or (default_entry and _openclaw_native_fallback_is_file(reader, default_entry)):
            native_path = default_entry
    facts["openclaw_native_path"] = native_path
    facts["openclaw_native_manifest_missing"] = bool(native_path) and not has_native_manifest
    facts["openclaw_default_layout"] = (
        check_bundle and not native_path and any(_exists(root / marker) for marker in OPENCLAW_DEFAULT_MARKERS)
    )
    claude_layout = selected == MANIFESTS["claude"] or not (selected or agent_selected or native_path)
    facts["openclaw_declares_components"] = _declares_components(manifest) or (
        claude_layout and _is_file(root / "settings.json")
    )
    facts["components"] = {kind: count(root) if inventory else 0 for kind, count in COMPONENTS.items()}
    mcp_reader = PluginRootReader(root.resolve())
    wrapped_count, facts["mcp_flat"] = _mcp_file_counts(mcp_reader, ".mcp.json")
    facts["components"]["mcp"] = wrapped_count or _mcp_file_counts(mcp_reader, "mcp.json")[0]
    manifest_rel = MANIFESTS["claude"]
    # Claude Code merges declared configurations with its default .mcp.json by server name.
    mcp = collect_mcp_declarations(
        PluginRootReader(mcp_reader.root),
        claude_manifest,
        contained=True,
        manifest_rel=manifest_rel,
        validate_servers=False,
        compatibility_counts=True,
    )
    blocking_mcp_findings = mcp.blocking_source_findings
    # A missing field is optional, while the Claude manifest schema refuses an explicit null.
    rejects_manifest = (claude_manifest or {}).get("mcpServers", {}) is None or any(
        finding.check_name in MCP_MANIFEST_REJECTION_CHECKS
        and finding.file_path == mcp_reader.display(manifest_rel)
        # A referenced config may itself point to the manifest. Its invalid wrapper is a file error.
        and (finding.check_name != "mcp_servers_not_object" or "plugin_component_ref" not in finding.metadata)
        for finding in blocking_mcp_findings
    )
    facts["mcp_claude_manifest_invalid"] = rejects_manifest
    facts["mcp_claude_limited"] = any(
        finding.check_name == "mcp_config_file_too_large" for finding in blocking_mcp_findings
    )
    facts["mcp_claude"] = (
        0 if rejects_manifest else sum(has_mcp_endpoint(declaration.config) for declaration in mcp.effective)
    )
    facts["other_files"] = _has_other_files(root)
    facts["max_skill_bytes"] = max(_skill_sizes(root).values(), default=0) if inventory else 0
    return facts


def plugin_facts(root: Path, *, harness: str | None = None) -> dict[str, Any]:
    """Combine pinned loader semantics with bounded, target-specific component inventory.

    Without a target, preserve the aggregate facts API used by custom profiles.
    Target-specific callers also receive selected child manifests and explicit
    coverage; parsing a native manifest never proves its runtime registrations.
    """
    root = resolve_plugin_root(root) or plugin_root_for(root, resolve_path=True)
    root_unassessed = False
    if harness is not None:
        try:
            # Open only the root directory, through the same no-follow helper
            # used by component reads. A failed root inspection cannot prove
            # the absence of manifests or default component folders.
            with SecureRoot(root):
                # A readable but unsearchable POSIX directory can be opened,
                # while every child probe fails. Treat that as unknown too.
                root_unassessed = not os.access(root, os.R_OK | os.X_OK)
        except (SecurePathError, OSError):
            root_unassessed = True
    if root_unassessed:
        return {
            "root": str(root),
            "harness": harness,
            "plugin_name": root.name,
            "manifest_path": None,
            "manifest_format": None,
            "manifest_invalid": False,
            "child_skill_paths": [],
            "component_inventory": [],
            "skill_namespace": None,
            "components": dict.fromkeys((*COMPONENTS, "mcp"), 0),
            "max_skill_bytes": 0,
            "coverage": "unassessed",
            "discovery_complete": False,
            "unsafe_root": True,
            "discovery_findings": [
                {
                    "id": "PLUGIN-ROOT-UNASSESSED",
                    "effect": "degraded",
                    "scope": "plugin",
                    "message": "The plugin root could not be safely opened and searched; its contents were not read.",
                    "source_path": str(root),
                }
            ],
        }
    compatibility = _compatibility_facts(root, inventory=harness is None)
    if harness is None:
        return compatibility
    return discovered_plugin_facts(root, harness=harness, compatibility=compatibility)


def _plugin_components(section: dict[str, Any], label: str) -> dict[str, str]:
    """The component outcomes in a profile's plugin section; ``ProfileError`` for ones this version cannot use."""
    components = section.get("components")
    if components is None:
        return {}
    if not isinstance(components, dict):
        raise ProfileError(f"{label}: plugin components must be a mapping")
    for outcome in components.values():
        if not isinstance(outcome, str) or outcome not in OUTCOME_EFFECT:
            raise ProfileError(f"{label}: unknown plugin component outcome {outcome!r}")
    return components


@functools.cache
def _no_target_plugin_facts(harness: str) -> dict[str, Any]:
    """The facts one harness's plugin rules read for a plugin that is not there: every plugin has at least these."""
    compatibility = _compatibility_facts(_NO_TARGET, inventory=False)
    facts = discovered_plugin_facts(_NO_TARGET, harness=harness, compatibility=compatibility)
    # A fact with no value there is text on a real plugin, so empty text stands in for it.
    return {key: "" if value is None else value for key, value in facts.items()}


def check_plugin_section(profile: dict[str, Any], label: str) -> None:
    """Raise ``ProfileError`` for a ``plugin`` section this version cannot evaluate. ``load_profiles`` calls this."""
    section = profile.get("plugin") or {}
    if not isinstance(section, dict):
        raise ProfileError(f"{label}: plugin must be a mapping")
    _plugin_components(section, label)
    if "rules" in section:
        names = {**_no_target_plugin_facts(profile["harness"]), "always": True}
        _check_rules(section["rules"], names, label, "plugin rules")


def evaluate_plugin(
    profile: dict[str, Any], facts: dict[str, Any], config: dict[str, Any] | None = None
) -> HarnessResult:
    """Apply a profile's plugin rules, then add a finding for each component kind the harness does not
    deliver or was not tested with.

    Raises ``ProfileError`` (a ``ValueError``) for an unknown component outcome or a rule that cannot be evaluated.
    """
    section = profile.get("plugin") or {}
    components = _plugin_components(section, f"{profile['harness']} profile")
    findings: list[dict[str, str]] = [dict(finding) for finding in facts.get("discovery_findings", [])]
    if not section:
        findings.append(
            {
                "id": "PLUGIN-TARGET-UNASSESSED",
                "effect": "degraded",
                "scope": "plugin",
                "message": "This harness profile has no plugin compatibility rules; plugin loading is unassessed.",
                "source_path": str(facts.get("manifest_path") or facts.get("root") or ""),
            }
        )
        facts = {**facts, "coverage": "unassessed", "discovery_complete": False}
    evaluation_performed = bool(section) and not (
        facts.get("manifest_format") in {"bundle_yaml", "bundle_yml"}
        or facts.get("schema_unassessed")
        or facts.get("unsafe_root")
        or facts.get("manifest_unchecked")
    )
    rules = section.get("rules", []) if evaluation_performed else []
    findings += _rule_findings(f"{profile['harness']} profile", rules, {**facts, "always": True}, facts)
    worst = max((_EFFECT_RANK[f["effect"]] for f in findings), default=-1)
    openclaw_bundle_unconfirmed = profile["harness"] == "openclaw" and (
        facts.get("openclaw_native_path") or facts.get("openclaw_manifest_unchecked")
    )
    claude_bundle_unconfirmed = profile["harness"] == "claude-code" and facts.get("unchecked_claude")
    if (
        worst < 2
        and section
        and facts.get("coverage") != "unassessed"
        and not (openclaw_bundle_unconfirmed or claude_bundle_unconfirmed)
    ):
        first = (profile.get("rules") or section.get("rules") or [{"id": profile["harness"]}])[0]
        prefix = str(first["id"]).split("-")[0]
        for kind, outcome in components.items():
            n = facts["components"].get(kind, 0)
            if kind == "mcp" and section.get("mcp_flat"):
                n = facts.get("mcp_flat") or n
                # Keep an explicit zero when Claude's own sources have no usable servers.
                if profile["harness"] == "claude-code":
                    n = facts.get("mcp_claude", n)
            effect = OUTCOME_EFFECT[outcome]
            if not n or effect is None or any(f["id"].endswith(f"-{kind.upper()}") for f in findings):
                continue
            message = OUTCOME_TEXT[outcome].format(n=n, kind=kind)
            if kind == "mcp" and profile["harness"] == "claude-code" and facts.get("mcp_claude_limited"):
                message += " This is a partial count of inspected entries."
            finding = {
                "id": f"{prefix}-PLUGIN-{kind.upper()}",
                "effect": effect,
                "outcome": outcome.replace("_", " "),
                "message": message,
            }
            if outcome in OUTCOME_FIX:
                finding["fix"] = OUTCOME_FIX[outcome]
            findings.append(finding)
            worst = max(worst, _EFFECT_RANK[effect])
        if facts.get("mcp_flat") and not section.get("mcp_flat"):
            tested = components.get("mcp") in ("delivered", "deferred")
            findings.append(
                {
                    "id": f"{prefix}-PLUGIN-MCP-FLAT",
                    "effect": "advisory",
                    "message": ".mcp.json names its servers at the top level, without the mcpServers wrapper. "
                    "Claude Code documents that shape; it was not tested on this harness.",
                    "fix": (
                        "Use the mcpServers wrapper, the shape this harness was tested with."
                        if tested
                        else "Check the harness's plugin documentation and try the configuration on that harness."
                    ),
                }
            )
            worst = max(worst, _EFFECT_RANK["advisory"])
        declares_components = facts["declares_components"]
        if profile["harness"] == "claude-code":
            declares_components = declares_components or facts.get("claude_declares_components", False)
        elif profile["harness"] == "openclaw":
            declares_components = declares_components or facts.get("openclaw_declares_components", False)
        # Only a folder that holds nothing but a descriptive manifest is called empty: anything else may be
        # a component this check does not model. Components supplied from outside the folder are not read.
        if (
            facts.get("any_manifest")
            and not facts.get("manifest_invalid")
            and not facts.get(
                "fmt_hermes_native"
            )  # Manifest shape alone cannot establish what a native bundle delivers.
            and not declares_components
            and not facts.get("other_files")
            and not any(facts["components"].values())
            and facts.get("discovery_complete", True)
            and facts.get("coverage", "assessed") == "assessed"
        ):
            findings.append(
                {
                    "id": f"{prefix}-PLUGIN-NO-COMPONENTS",
                    "effect": "advisory",
                    "message": "The folder holds nothing but the manifest (README, license and changelog files "
                    "aside), and the manifest only describes the plugin: on its own the plugin adds nothing.",
                    "fix": "Add components, for example a skill at skills/<name>/SKILL.md. Components supplied "
                    "from outside the folder, such as by a marketplace entry, are not read by this check.",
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
        catalog={
            "scope": "plugin",
            "evaluation_performed": evaluation_performed,
            "coverage": facts.get("coverage", "assessed"),
            "discovery_complete": facts.get("discovery_complete", True),
            "manifest_path": facts.get("manifest_path"),
            "manifest_format": facts.get("manifest_format"),
        },
    )
