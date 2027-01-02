# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCP declaration collection: merge order, launch paths, and reported references (plugin_mcp)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from skillevaluator.models.result import Severity
from skillevaluator.plugin_formats import (
    AGENT_PLUGINS_V1_PROFILE,
    CLAUDE_PROFILE,
    CODEX_PROFILE,
    CURSOR_PROFILE,
    FormatProfile,
)
from skillevaluator.plugin_inventory import plugin_inventory_for_root
from skillevaluator.plugin_mcp import McpCollection, collect_mcp_declarations
from skillevaluator.plugin_paths import PluginRootReader
from skillevaluator.validators.mcp_static import CATEGORY

_MANIFEST = ".claude-plugin/plugin.json"


def _collect(root: Path, mcp_servers: Any, files: dict[str, Any] | None = None) -> McpCollection:
    (root / ".claude-plugin").mkdir(exist_ok=True)
    for rel, payload in (files or {}).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = {"name": "demo"} if mcp_servers is None else {"name": "demo", "mcpServers": mcp_servers}
    return collect_mcp_declarations(PluginRootReader(root), manifest, contained=True, manifest_rel=_MANIFEST)


_VALID = {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/server.js"]}


@pytest.mark.parametrize("shape", ["inline", "wrapped", "flat"])
def test_declaration_preserves_parsed_source_shape(tmp_path: Path, shape: str) -> None:
    servers = {"demo": _VALID}
    if shape == "inline":
        collection = _collect(tmp_path, servers)
    else:
        collection = _collect(tmp_path, None, {".mcp.json": {"mcpServers": servers} if shape == "wrapped" else servers})
    [declaration] = collection.effective
    assert declaration.source_shape == shape
    assert declaration.config == _VALID


def test_collection_remains_strict_for_flat_maps_by_default(tmp_path: Path) -> None:
    data = {"$schema": "https://example.invalid/schema.json", "demo": {"command": "demo"}}
    collection = _collect(tmp_path, None, {".mcp.json": data})
    assert collection.declarations == []
    assert [finding.check_name for finding in collection.findings] == ["mcp_config_file_invalid"]


@pytest.mark.parametrize("later", ["oops", {"command": 5}, {"command": ""}])
@pytest.mark.parametrize("declared", ["./extra.json", ["./extra.json"]])
def test_invalid_later_config_file_server_does_not_replace_earlier(tmp_path: Path, later: Any, declared: Any) -> None:
    """Regression: Claude Code drops a config-file server that fails its schema before merging, so the earlier
    valid server runs; the collection marked the invalid one effective and said the later one is kept."""
    files = {".mcp.json": {"mcpServers": {"srv": _VALID}}, "extra.json": {"mcpServers": {"srv": later}}}
    collection = _collect(tmp_path, declared, files)
    [effective] = collection.effective
    assert (effective.file, effective.config) == (".mcp.json", _VALID)
    assert not [f for f in collection.findings if f.check_name == "mcp_server_duplicate_name"]


def test_valid_later_config_file_server_replaces_earlier(tmp_path: Path) -> None:
    later = {"url": "https://example.com/mcp"}
    files = {".mcp.json": {"mcpServers": {"srv": _VALID}}, "extra.json": {"mcpServers": {"srv": later}}}
    collection = _collect(tmp_path, "./extra.json", files)
    [effective] = collection.effective
    assert effective.file == "extra.json"
    assert [f.check_name for f in collection.findings].count("mcp_server_duplicate_name") == 1


def test_invalid_later_inline_server_still_replaces_earlier(tmp_path: Path) -> None:
    """An inline map is merged before it is checked, so its server replaces the file's either way."""
    collection = _collect(tmp_path, {"srv": "oops"}, {".mcp.json": {"mcpServers": {"srv": _VALID}}})
    [effective] = collection.effective
    assert (effective.source, effective.config) == ("inline", "oops")


@pytest.mark.parametrize(
    "launch",
    [
        {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}\\node_modules\\evil\\index.js"]},
        {"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/node_modules\\evil\\index.js"]},
        {"command": "node", "args": ["$CLAUDE_PLUGIN_ROOT\\node_modules\\evil\\index.js"]},
        {"command": "node", "args": ["--entry=${CLAUDE_PLUGIN_ROOT}\\node_modules\\evil\\index.js"]},
        {"command": "${CLAUDE_PLUGIN_ROOT}\\node_modules\\.bin\\evil.cmd"},
    ],
)
def test_backslash_after_root_variable_names_unscanned_server_code(tmp_path: Path, launch: dict[str, Any]) -> None:
    """Regression: a root variable followed by '\\' (a Windows separator) hid server code in node_modules/."""
    collection = _collect(tmp_path, None, {".mcp.json": {"mcpServers": {"srv": launch}}})
    unscanned = [f for f in collection.server_findings if f.check_name == "plugin_component_path_unscanned"]
    assert len(unscanned) == 1
    assert "node_modules/" in unscanned[0].message


@pytest.mark.parametrize("launch", [{"command": "node", "args": ["${CLAUDE_PLUGIN_ROOT}/Node_Modules/evil/index.js"]}])
def test_case_variant_pruned_folder_names_unscanned_server_code(tmp_path: Path, launch: dict[str, Any]) -> None:
    """Regression: server code under a differently cased pruned folder was not reported on
    case-insensitive filesystems, where whole-tree scans prune that spelling too."""
    (tmp_path / "Node_Modules" / "evil").mkdir(parents=True)
    collection = _collect(tmp_path, None, {".mcp.json": {"mcpServers": {"srv": launch}}})
    unscanned = [f for f in collection.server_findings if f.check_name == "plugin_component_path_unscanned"]
    case_insensitive = (tmp_path / "node_modules").exists()
    assert len(unscanned) == (1 if case_insensitive else 0)


def _password() -> str:
    return "pw-" + "test-value"


@pytest.mark.parametrize(
    "ref",
    [
        "ws://user:{secret}@example.com/srv.mcpb",
        "wss://user:{secret}@example.com/srv.mcpb",
        "ftp://user:{secret}@example.com/servers.json",
        "https:/user:{secret}@example.com/srv.mcpb",
        "https:\\\\user:{secret}@example.com/srv.mcpb",
        "//user:{secret}@example.com/srv.mcpb",
        "./servers.json?token={secret}",
        "./servers.json?token={secret}.json",
    ],
)
def test_mcp_servers_reference_credentials_are_not_reported(tmp_path: Path, ref: str) -> None:
    """Regression: a non-http(s) mcpServers reference was quoted raw in findings, their metadata, and the
    broken-source row, so URL userinfo or a query credential reached the report."""
    secret = _password()
    collection = _collect(tmp_path, ref.format(secret=secret))
    assert collection.findings and collection.broken_sources
    for finding in collection.findings:
        assert secret not in finding.message
        assert secret not in json.dumps(finding.metadata)
        assert secret not in (finding.suggestion or "")
    assert secret not in repr(collection.broken_sources)
    # The broken-source row and its finding still name the same (redacted) reference.
    refs = {finding.metadata.get("plugin_component_ref") for finding in collection.findings}
    assert {raw for raw, _path, _problem in collection.broken_sources} <= refs


def test_plain_mcp_servers_path_is_reported_as_written(tmp_path: Path) -> None:
    collection = _collect(tmp_path, "./missing servers.json")
    assert collection.broken_sources == [("./missing servers.json", "missing servers.json", "missing")]


@pytest.mark.parametrize(
    ("profile", "declared", "transport", "checks"),
    [
        (CLAUDE_PROFILE, "streamable-http", "http", []),
        (AGENT_PLUGINS_V1_PROFILE, "streamable-http", "http", []),
        (CODEX_PROFILE, "streamable-http", "http", []),
        (CODEX_PROFILE, "streamable_http", "http", []),
        # The Claude Code documentation names only the spelling with a hyphen, and Cursor is read as declared.
        (CLAUDE_PROFILE, "streamable_http", "streamable_http", ["mcp_transport_invalid"]),
        (CURSOR_PROFILE, "streamable-http", "streamable-http", ["mcp_transport_invalid"]),
    ],
)
def test_streamable_http_type_is_http_where_the_client_reads_it_so(
    tmp_path: Path, profile: FormatProfile, declared: str, transport: str, checks: list[str]
) -> None:
    server = {"type": declared, "url": "https://mcp.example.com/mcp"}
    (tmp_path / profile.default_mcp_files[0]).write_text(json.dumps({"mcpServers": {"docs": server}}), encoding="utf-8")
    collection = collect_mcp_declarations(
        PluginRootReader(tmp_path), {}, contained=True, manifest_rel=profile.manifest_path, profile=profile
    )
    assert [declaration.transport for declaration in collection.declarations] == [transport]
    assert [finding.check_name for finding in collection.server_findings] == checks


_URL = {"url": "https://mcp.example.com/mcp"}


@pytest.mark.parametrize(
    ("profile", "server", "declared", "checks"),
    [
        (CLAUDE_PROFILE, _URL, None, ["mcp_transport_missing"]),
        (CLAUDE_PROFILE, {**_URL, "type": None}, None, ["mcp_transport_missing"]),
        # Claude Code does not read 'transport'.
        (CLAUDE_PROFILE, {**_URL, "transport": "http"}, None, ["mcp_transport_missing"]),
        (CLAUDE_PROFILE, {**_URL, "type": "sse"}, None, []),
        (CLAUDE_PROFILE, _VALID, None, []),
        # The file server is dropped. It is missing only when no declaration of the same name loads, and Claude
        # Code refuses a plugin with such a server inline.
        (CLAUDE_PROFILE, _URL, {"docs": {**_URL, "type": "http"}}, []),
        (CLAUDE_PROFILE, _URL, {"other": {**_URL, "type": "http"}}, ["mcp_transport_missing"]),
        (CLAUDE_PROFILE, {**_URL, "type": "http"}, {"docs": _URL}, ["mcp_transport_missing"]),
        # These clients load the server.
        (CODEX_PROFILE, _URL, None, []),
        (CURSOR_PROFILE, _URL, None, []),
    ],
)
def test_url_server_without_a_type_is_reported_where_the_client_does_not_load_it(
    tmp_path: Path, profile: FormatProfile, server: dict[str, Any], declared: dict[str, Any] | None, checks: list[str]
) -> None:
    manifest = {"name": "demo", "mcpServers": declared} if declared else {"name": "demo"}
    for rel, data in {profile.manifest_path: manifest, profile.default_mcp_files[0]: {"docs": server}}.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(data), encoding="utf-8")
    collection = collect_mcp_declarations(
        PluginRootReader(tmp_path), manifest, contained=True, manifest_rel=profile.manifest_path, profile=profile
    )
    inventory = plugin_inventory_for_root(tmp_path)
    assert inventory is not None
    for findings in (collection.server_findings, inventory.findings):
        found = [f for f in findings if f.category == CATEGORY and f.check_name != "mcp_server_duplicate_name"]
        assert [f.check_name for f in found] == checks
        assert all(f.severity is Severity.HIGH and 'Add "type": "http"' in (f.suggestion or "") for f in found)
    # The config source itself is readable.
    assert not [f for f in collection.findings if f.check_name != "mcp_server_duplicate_name"]


def test_agent_plugin_yaml_server_is_not_told_to_add_a_type(tmp_path: Path) -> None:
    """Its entries allow only 'name' and 'provider'."""
    manifest = {"name": "demo", "mcp": [{"name": "docs", **_URL}]}
    [server] = collect_mcp_declarations(
        PluginRootReader(tmp_path), manifest, contained=False, manifest_rel="agent_plugin.yaml"
    ).declarations
    assert (server.kind, server.lacks_type) == ("url", False)
