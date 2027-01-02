# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target-specific, bounded plugin discovery and coverage regression cases."""

import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from skillevaluator.harness import evaluate_plugin, load_profiles, overlay, plugin_facts
from skillevaluator.harness.evaluation import discover_targets, evaluate_target
from skillevaluator.harness.plugin import MANIFESTS, is_plugin_root, resolve_plugin_root

SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


def _manifest(root: Path, relative: str, **data) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": "example", "version": "1.0.0", **data}), encoding="utf-8")
    return path


def _skill(root: Path, relative: str) -> Path:
    path = root / relative / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("---\nname: example\ndescription: Use when testing.\n---\n# Example\nBody.\n", encoding="utf-8")
    return path


def _result(root: Path, harness: str):
    profile = next(p for p in load_profiles() if p["harness"] == harness)
    return evaluate_plugin(profile, plugin_facts(root, harness=harness))


@pytest.mark.parametrize("relative", MANIFESTS.values())
def test_root_and_manifest_file_are_equivalent(tmp_path: Path, relative: str):
    manifest = _manifest(tmp_path, relative)
    assert resolve_plugin_root(manifest) == tmp_path
    assert is_plugin_root(manifest)
    assert plugin_facts(manifest) == plugin_facts(tmp_path)


def test_custom_paths_and_inline_components_use_shared_inventory(tmp_path: Path):
    _manifest(
        tmp_path,
        MANIFESTS["claude"],
        skills="./library",
        commands="./actions",
        mcpServers={"local": {"command": "test", "env": {"TOKEN": "not-for-output"}}},
    )
    child = _skill(tmp_path, "library/demo")
    (tmp_path / "actions").mkdir()
    (tmp_path / "actions/run.md").write_text("Run this.", encoding="utf-8")
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert facts["child_skill_paths"] == [str(child)]
    assert facts["components"]["skills"] == facts["components"]["commands"] == facts["components"]["mcp"] == 1
    assert "not-for-output" not in json.dumps(facts)
    assert facts["coverage"] == "assessed"


def test_target_default_merge_and_replacement(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"], skills="./custom")
    default = _skill(tmp_path, "skills/default")
    custom = _skill(tmp_path, "custom/selected")
    assert plugin_facts(tmp_path, harness="claude-code")["child_skill_paths"] == sorted([str(default), str(custom)])
    assert plugin_facts(tmp_path, harness="codex")["child_skill_paths"] == [str(custom)]


def test_codex_dropped_invalid_path_falls_back_but_claude_rejects(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"], skills="custom")
    default = _skill(tmp_path, "skills/default")
    _skill(tmp_path, "custom/ignored")
    codex = plugin_facts(tmp_path, harness="codex")
    assert codex["child_skill_paths"] == [str(default)]
    assert _result(tmp_path, "claude-code").status == "not_loaded"


def test_mixed_formats_select_target_identity_and_paths(tmp_path: Path):
    claude_manifest = _manifest(tmp_path, MANIFESTS["claude"], name="claude-name", skills="./claude-skills")
    codex_manifest = _manifest(tmp_path, MANIFESTS["codex"], name="codex-name", skills="./codex-skills")
    claude = _skill(tmp_path, "claude-skills/a")
    codex = _skill(tmp_path, "codex-skills/b")
    for harness, name, manifest, child in (
        ("claude-code", "claude-name", claude_manifest, claude),
        ("codex", "codex-name", codex_manifest, codex),
    ):
        facts = plugin_facts(tmp_path, harness=harness)
        assert facts["plugin_name"] == facts["skill_namespace"] == name
        assert facts["manifest_path"] == str(manifest)
        assert facts["child_skill_paths"] == [str(child)]


@pytest.mark.parametrize("payload", ["[]", "null", "{", '{"name":false}', '{"name":"p","agents":4}'])
def test_invalid_selected_manifest_never_claims_loads(tmp_path: Path, payload: str):
    manifest = _manifest(tmp_path, MANIFESTS["claude"])
    manifest.write_text(payload, encoding="utf-8")
    _skill(tmp_path, "skills/valid")
    assert _result(tmp_path, "claude-code").status == "not_loaded"


@pytest.mark.parametrize(
    "schema",
    [
        "https://agent-plugins.org/schemas/99.0.0/plugin.schema.json",
        "https://agent-plugins.org/schemas/v1/plugin.json",
        f" {SCHEMA}",
        "https://agent-plugins.org/schemas/1.1.0/plugin.schema.json",
    ],
)
def test_unmodeled_schema_is_not_accepted(tmp_path: Path, schema: str):
    _manifest(tmp_path, "plugin.json", **{"$schema": schema})
    for target in ("codex", "copilot-cli", "hermes", "openclaw"):
        facts = plugin_facts(tmp_path, harness=target)
        assert not facts["fmt_agent_v1"]
        assert facts["coverage"] == "unassessed"
        assert _result(tmp_path, target).status != "loads"


def test_portable_skill_depth_and_client_namespace_are_scoped(tmp_path: Path):
    _manifest(tmp_path, "plugin.json", **{"$schema": SCHEMA})
    direct = _skill(tmp_path, "skills/direct")
    _skill(tmp_path, "skills/group/deep")
    other = tmp_path / "com.github.copilot/commands"
    other.mkdir(parents=True)
    (other / "run.md").write_text("Run.", encoding="utf-8")
    codex = plugin_facts(tmp_path, harness="codex")
    copilot = plugin_facts(tmp_path, harness="copilot-cli")
    assert codex["child_skill_paths"] == [str(direct)]
    assert codex["coverage"] == "assessed"
    assert not any("com.github.copilot" in str(member["path"]) for member in codex["component_inventory"])
    assert copilot["coverage"] == "partial"
    assert _result(tmp_path, "copilot-cli").status == "degraded"


@pytest.mark.parametrize(
    "relative", ["plugin.yaml", "plugin.yml", "openclaw.plugin.json", "agent_plugin.yaml", "agent_plugin.yml"]
)
def test_native_or_reference_manifest_is_explicitly_unassessed(tmp_path: Path, relative: str):
    _manifest(tmp_path, relative, id="native", configSchema={"type": "object"})
    for target in ("claude-code", "codex", "copilot-cli", "hermes", "openclaw", "opencode"):
        facts = plugin_facts(tmp_path, harness=target)
        assert facts["coverage"] == "unassessed"
        result = _result(tmp_path, target)
        # Current pinned profiles can reject an unsupported native format,
        # while native runtime registration itself remains unassessed.
        assert result.status in {"degraded", "not_loaded"}
        assert any(f["id"] == "PLUGIN-FORMAT-UNASSESSED" for f in result.findings)
        if relative.startswith("agent_plugin."):
            assert result.catalog["evaluation_performed"] is False


def test_native_openclaw_reads_only_declared_skills_with_runtime_gap(tmp_path: Path):
    _manifest(tmp_path, "openclaw.plugin.json", id="native", configSchema={}, skills=["./included"])
    selected = _skill(tmp_path, "included/a")
    _skill(tmp_path, "skills/ignored")
    facts = plugin_facts(tmp_path, harness="openclaw")
    assert facts["child_skill_paths"] == [str(selected)]
    assert facts["coverage"] == "unassessed"


@pytest.mark.parametrize("relative", ["plugin.yaml", "plugin.yml", "openclaw.plugin.json"])
@pytest.mark.parametrize("has_child", [False, True])
def test_collection_preserves_native_plugin_coverage_and_child_ownership(
    tmp_path: Path, relative: str, has_child: bool
):
    root = tmp_path / "native"
    _manifest(root, relative, id="native", configSchema={}, skills=["./skills"])
    if has_child:
        _skill(root, "skills/demo")

    targets = discover_targets(tmp_path)
    assert targets.plugins == [root]
    assert not targets.skills

    profiles = load_profiles()
    direct = evaluate_target(root, profiles)
    collection = evaluate_target(tmp_path, profiles)
    assert collection == direct
    parents = [row for rows in collection.values() for row in rows if row["artifact_type"] == "plugin"]
    assert len(parents) == len(profiles)
    native_harness = "openclaw" if relative == "openclaw.plugin.json" else "hermes"
    assert next(row for row in parents if row["harness"] == native_harness)["coverage"] == "unassessed"
    children = [row for rows in collection.values() for row in rows if row["artifact_type"] == "skill"]
    if relative == "openclaw.plugin.json" and has_child:
        assert children
    for row in children:
        assert row["parent_plugin"] == str(root)
        assert row["requires_plugin_load"]
        if row["parent_plugin_coverage"] != "assessed" or row["parent_plugin_status"] != "loads":
            assert row["status"] != "loads"


@pytest.mark.parametrize("relative", [".claude-plugin/plugin.json", "plugin.yaml", "openclaw.plugin.json"])
@pytest.mark.parametrize("has_sibling_plugin", [False, True])
def test_collection_skill_owns_nested_plugin_templates(tmp_path: Path, relative: str, has_sibling_plugin: bool):
    collection = tmp_path.resolve()
    skill = _skill(collection, "demo").parent
    _manifest(skill / "templates", relative, id="template", configSchema={})
    _skill(skill / "templates", "skills/nested")
    sibling = collection / "sibling"
    if has_sibling_plugin:
        _manifest(sibling, ".claude-plugin/plugin.json")

    targets = discover_targets(collection)
    assert targets.skills == [skill]
    assert targets.plugins == ([sibling] if has_sibling_plugin else [])
    profiles = load_profiles()
    direct = evaluate_target(skill, profiles)
    combined = evaluate_target(collection, profiles)
    assert combined[str(skill)] == direct[str(skill)]
    if not has_sibling_plugin:
        assert combined == direct


@pytest.mark.parametrize("relative", [".claude-plugin/plugin.json", "plugin.yaml", "openclaw.plugin.json"])
def test_collection_plugin_wins_over_skill_at_same_root(tmp_path: Path, relative: str):
    root = _skill(tmp_path.resolve(), "mixed").parent
    _manifest(root, relative, id="mixed", configSchema={})

    targets = discover_targets(root.parent)
    assert targets.plugins == [root]
    assert not targets.skills


def test_collection_ownership_compares_trusted_system_aliases():
    # Select an existing OS alias explicitly even when the runner canonicalizes
    # TMPDIR. Arbitrary user-created symlinks remain forbidden by discovery.
    with TemporaryDirectory() as directory:
        collection = Path(directory)
        canonical = collection.resolve()
        for alias, physical in ((Path("/var"), Path("/private/var")), (Path("/tmp"), Path("/private/tmp"))):
            if canonical.is_relative_to(physical):
                candidate = alias / canonical.relative_to(physical)
                if candidate.is_dir() and candidate.samefile(canonical):
                    collection = candidate
                    break
        if collection == collection.resolve():
            pytest.skip("temporary directory has no distinct trusted system alias spelling")
        assert collection != collection.resolve()
        skill = _skill(collection, "demo").parent
        _manifest(skill / "templates", ".claude-plugin/plugin.json")

        targets = discover_targets(collection)
        assert targets.skills == [skill]
        assert not targets.plugins


@pytest.mark.parametrize("installed_root", [".agents/skills", ".codex/skills"])
@pytest.mark.parametrize("collection_scope", ["installed-root", "repository"])
def test_collection_assesses_nested_installed_skills(tmp_path: Path, installed_root: str, collection_scope: str):
    repository = tmp_path.resolve()
    installed = repository / installed_root
    writer = _skill(installed, "writer").parent
    reviewer = _skill(writer, "reviewer")
    reviewer.write_text("---\nname: reviewer\ndescription: First.\ndescription: Duplicate.\n---\n# Reviewer\n")
    # A plugin template remains owned by the installed skill, including its
    # own member skills; it is not a separately installed package.
    template = writer / "templates/package"
    _manifest(template, ".claude-plugin/plugin.json")
    _skill(template, "skills/example")
    target = installed if collection_scope == "installed-root" else repository

    targets = discover_targets(target)
    assert targets.skills == [writer, reviewer.parent]
    assert not targets.plugins
    block = evaluate_target(target, load_profiles("codex,claude-code"))
    codex_child = next(row for row in block[str(reviewer.parent)] if row["harness"] == "codex")
    assert codex_child["status"] == "not_loaded"
    assert "CX-STRICT-YAML" in {finding["id"] for finding in codex_child["findings"]}
    assert codex_child["artifact_type"] == "skill" and "parent_plugin" not in codex_child
    claude_child = next(row for row in block[str(reviewer.parent)] if row["harness"] == "claude-code")
    assert claude_child["status"] == "not_loaded"
    assert "CC-ROOT" in {finding["id"] for finding in claude_child["findings"]}


def test_collection_reads_shared_catalog_data_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    descriptions = [f"Use when case {number} needs monthly finance report charts." for number in range(5)]
    for number, description in enumerate(descriptions):
        manifest = _skill(tmp_path, f"skills/case-{number}")
        manifest.write_text(f"---\nname: case-{number}\ndescription: {description}\n---\n# Case\n", encoding="utf-8")
    split, listed = Counter(), Counter()
    groupby, listdir = overlay.groupby, os.listdir
    monkeypatch.setattr(overlay, "groupby", lambda text, key: split.update([text]) or groupby(text, key))
    monkeypatch.setattr(os, "listdir", lambda folder=".": listed.update([folder]) or listdir(folder))

    evaluate_target(tmp_path / "skills", load_profiles())

    # Every skill is compared with the other four, but each description is split into words once,
    # and a folder above all of them is listed once.
    assert split == Counter(description.casefold() for description in descriptions)
    assert listed[tmp_path.parent] == 1


def test_symlink_component_is_incomplete_not_empty_success(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"], commands="./outside")
    (tmp_path / "outside").symlink_to(tmp_path.parent, target_is_directory=True)
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert not facts["discovery_complete"]
    assert facts["coverage"] == "partial"
    assert _result(tmp_path, "claude-code").status == "degraded"
    assert not any(f["id"].endswith("NO-COMPONENTS") for f in _result(tmp_path, "claude-code").findings)


def test_oversized_manifest_refused_with_no_content_leak(tmp_path: Path):
    manifest = _manifest(tmp_path, MANIFESTS["claude"])
    manifest.write_text('{"name":"example","secret":"' + "a" * 1_100_000 + '"}', encoding="utf-8")
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert facts["unchecked_claude"] and not facts["manifest_invalid"]
    assert facts["coverage"] == "unassessed" and not facts["discovery_complete"]
    assert len(json.dumps(facts)) < 6000
    assert _result(tmp_path, "claude-code").status == "degraded"


def test_claude_manifest_alias_within_plugin_preserves_loader_semantics(tmp_path: Path):
    source = tmp_path / "source.json"
    source.write_text('{"name":"example"}', encoding="utf-8")
    manifest = tmp_path / MANIFESTS["claude"]
    manifest.parent.mkdir()
    manifest.symlink_to(source)
    assert resolve_plugin_root(manifest) == tmp_path
    assert _result(tmp_path, "claude-code").status == "loads"


def test_unknown_profile_has_no_favorable_plugin_default(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"])
    result = evaluate_plugin({"harness": "custom", "rules": []}, plugin_facts(tmp_path))
    assert result.status == "degraded"
    assert result.catalog["coverage"] == "unassessed"


def test_portable_manifest_precedes_codex_native_without_falling_back_on_unknown_schema(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["codex"], name="native-name", skills="./custom")
    _skill(tmp_path, "custom/native")
    portable_skill = _skill(tmp_path, "skills/portable")
    manifest = _manifest(tmp_path, "plugin.json", name="portable-name", **{"$schema": SCHEMA})
    facts = plugin_facts(tmp_path, harness="codex")
    assert facts["manifest_path"] == str(manifest)
    assert facts["plugin_name"] == "portable-name"
    assert facts["child_skill_paths"] == [str(portable_skill)]
    assert facts["fmt_agent_v1"] and not facts["fmt_codex"]
    manifest.write_text(
        json.dumps({"name": "portable-name", "$schema": "https://agent-plugins.org/schemas/99.0.0/plugin.schema.json"}),
        encoding="utf-8",
    )
    assert _result(tmp_path, "codex").status == "degraded"
    assert plugin_facts(tmp_path, harness="codex")["manifest_path"] == str(manifest)


def test_plain_root_manifest_does_not_shadow_codex_native(tmp_path: Path):
    _manifest(tmp_path, "plugin.json", name="plain-name")
    native = _manifest(tmp_path, MANIFESTS["codex"], name="native-name")
    facts = plugin_facts(tmp_path, harness="codex")
    assert facts["manifest_path"] == str(native)
    assert facts["plugin_name"] == "native-name"


@pytest.mark.parametrize(
    "payload", ["{", '{"name":"p","$schema":"https://agent-plugins.org/schemas/99.0.0/plugin.schema.json"}']
)
def test_claude_defaults_do_not_read_foreign_manifest(tmp_path: Path, payload: str):
    (tmp_path / "plugin.json").write_text(payload, encoding="utf-8")
    child = _skill(tmp_path, "skills/a")
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert facts["manifest_path"] is None
    assert facts["child_skill_paths"] == [str(child)]
    assert _result(tmp_path, "claude-code").status == "loads"


def test_malformed_nonportable_root_does_not_shadow_codex_native(tmp_path: Path):
    (tmp_path / "plugin.json").write_text("{", encoding="utf-8")
    native = _manifest(tmp_path, MANIFESTS["codex"])
    facts = plugin_facts(tmp_path, harness="codex")
    assert facts["manifest_path"] == str(native)
    assert not facts["manifest_invalid"]


def test_plugin_only_profile_does_not_need_skill_rules(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"])
    _skill(tmp_path, "skills/a")
    result = evaluate_plugin(
        {"harness": "claude-code", "rules": [], "plugin": {"components": {"skills": "not_observed"}}},
        plugin_facts(tmp_path),
    )
    assert result.status == "degraded"
    assert result.findings[0]["id"] == "claude-PLUGIN-SKILLS"


def test_mcp_provider_or_invalid_server_is_not_counted_as_delivered(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["codex"], mcpServers={"bad": {"command": 42}})
    facts = plugin_facts(tmp_path, harness="codex")
    assert facts["components"]["mcp"] == 0
    assert facts["coverage"] == "partial"
    assert _result(tmp_path, "codex").status == "degraded"


@pytest.mark.parametrize("harness", ["claude-code", "codex", "copilot-cli", "openclaw"])
def test_url_server_without_a_type_does_not_change_coverage_or_status(tmp_path: Path, harness: str):
    """Regression: the Tier 1 finding of the server read as a config source that could not be read."""
    _manifest(tmp_path, MANIFESTS["claude"])
    results = []
    for server in ({"type": "http", "url": "https://example.invalid/mcp"}, {"url": "https://example.invalid/mcp"}):
        (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": {"demo": server}}), encoding="utf-8")
        result = _result(tmp_path, harness)
        coverage = plugin_facts(tmp_path, harness=harness)["coverage"]
        results.append((coverage, result.status, [finding["id"] for finding in result.findings]))
    assert results[0] == results[1]
    assert results[0][0] == "assessed"


def test_broken_inline_declaration_does_not_echo_values(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"], skills={"password": "private-config-canary"}, hooks=3)
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert "private-config-canary" not in json.dumps(facts)
    assert facts["manifest_invalid"]


def test_max_skill_bytes_includes_utf8_bom(tmp_path: Path):
    _manifest(tmp_path, "plugin.json", **{"$schema": SCHEMA})
    child = _skill(tmp_path, "skills/a")
    child.write_bytes(b"\xef\xbb\xbf" + child.read_bytes())
    assert plugin_facts(tmp_path, harness="codex")["max_skill_bytes"] == child.stat().st_size


@pytest.mark.parametrize("version", ["1.1.0", "2.0.0", "99.0.0"])
@pytest.mark.parametrize("target", ["codex", "copilot-cli", "hermes", "openclaw"])
def test_valid_unmodeled_schema_is_unknown_not_rejected(tmp_path: Path, version: str, target: str):
    _manifest(tmp_path, "plugin.json", **{"$schema": f"https://agent-plugins.org/schemas/{version}/plugin.schema.json"})
    _skill(tmp_path, "skills/a")
    facts = plugin_facts(tmp_path, harness=target)
    assert facts["schema_unassessed"]
    assert not facts["manifest_invalid"]
    assert facts["coverage"] == "unassessed"
    assert not facts["discovery_complete"]
    assert not facts["child_skill_paths"]
    result = _result(tmp_path, target)
    assert result.status == "degraded"
    assert [finding["id"] for finding in result.findings] == ["PLUGIN-SCHEMA-UNASSESSED"]
    assert result.catalog["evaluation_performed"] is False
    assert "no acceptance or rejection is predicted" in result.findings[0]["message"]


@pytest.mark.parametrize(
    "payload",
    [
        '{"$schema": "https://agent-plugins.org/schemas/99.0.0/plugin.schema.json",',
        '{"$schema": "https://agent-plugins.org/schemas/v1/plugin.json"}',
    ],
)
def test_malformed_portable_manifest_remains_invalid(tmp_path: Path, payload: str):
    (tmp_path / "plugin.json").write_text(payload, encoding="utf-8")
    for target in ("codex", "hermes"):
        facts = plugin_facts(tmp_path, harness=target)
        assert facts["manifest_invalid"]
        assert not facts["schema_unassessed"]
        assert _result(tmp_path, target).status == "not_loaded"


def _fail_on_compatibility_read(monkeypatch: pytest.MonkeyPatch, message: str, *roots: Path) -> None:
    """Fail the test when the compatibility facts of one of the roots are read.

    Other reads go through: loading a profile reads the facts of a path that does not exist, and whether
    that has already happened in this process depends on which tests ran before.
    """
    from skillevaluator.harness import plugin

    compatibility_facts = plugin._compatibility_facts

    def read(path, *args, **kwargs):
        if Path(path) in roots:
            pytest.fail(message)
        return compatibility_facts(path, *args, **kwargs)

    monkeypatch.setattr(plugin, "_compatibility_facts", read)


def test_target_specific_root_alias_is_refused_before_any_content_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    real = tmp_path / "real"
    _manifest(real, MANIFESTS["claude"])
    alias = tmp_path / "alias"
    alias.symlink_to(real, target_is_directory=True)

    _fail_on_compatibility_read(
        monkeypatch, "A refused plugin root must not reach compatibility manifest or MCP reads", alias, real
    )
    facts = plugin_facts(alias, harness="claude-code")
    assert facts["root"] == str(alias)
    assert facts["coverage"] == "unassessed" and not facts["child_skill_paths"]
    assert _result(alias, "claude-code").status == "degraded"


def test_target_specific_mcp_config_parse_error_keeps_usable_default(tmp_path: Path):
    _manifest(tmp_path, MANIFESTS["claude"], mcpServers="./broken.json")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / ".mcp.json").write_text(json.dumps({"demo": {"command": "demo"}}), encoding="utf-8")
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert not facts["mcp_claude_manifest_invalid"]
    assert facts["mcp_claude"] == 1 and facts["coverage"] == "partial"
    result = _result(tmp_path, "claude-code")
    assert result.status == "loads"
    assert [finding["id"] for finding in result.findings] == ["CC-PLUGIN-MCP"]


def test_target_specific_invalid_hermes_yaml_keeps_known_rejection(tmp_path: Path):
    (tmp_path / "plugin.yml").write_text("[unterminated", encoding="utf-8")
    facts = plugin_facts(tmp_path, harness="hermes")
    assert facts["manifest_format"] == "hermes_native"
    assert facts["coverage"] == "unassessed"
    assert facts["hermes_manifest_status"] == "invalid"
    result = _result(tmp_path, "hermes")
    assert result.status == "not_loaded"
    assert "HM-PLUGIN-NATIVE-MANIFEST-INVALID" in {finding["id"] for finding in result.findings}


@pytest.mark.parametrize(
    "harness, relative", [("codex", ".codex-plugin/plugin.json"), ("copilot-cli", ".github/plugin/plugin.json")]
)
def test_manifest_inspection_limit_is_unknown_but_malformed_json_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, harness: str, relative: str
):
    from skillevaluator.harness import plugin_discovery

    manifest = _manifest(tmp_path, relative, description="x" * 100)
    monkeypatch.setattr(plugin_discovery, "PLUGIN_CONFIG_MAX_BYTES", 80)
    facts = plugin_facts(tmp_path, harness=harness)
    assert facts["manifest_unchecked"] and not facts["manifest_invalid"]
    assert facts["coverage"] == "unassessed" and not facts["discovery_complete"]
    assert _result(tmp_path, harness).status == "degraded"

    manifest.write_text("{", encoding="utf-8")
    facts = plugin_facts(tmp_path, harness=harness)
    assert facts["manifest_invalid"] and not facts.get("manifest_unchecked")
    assert _result(tmp_path, harness).status == "not_loaded"


@pytest.mark.parametrize("mode", [0o000, 0o400])
@pytest.mark.parametrize("has_manifest", [False, True])
def test_unreadable_plugin_root_is_unknown_before_compatibility_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, has_manifest: bool
):
    import os

    if os.name != "posix":
        pytest.skip("requires POSIX directory permissions")
    root = tmp_path / "plugin"
    root.mkdir()
    if has_manifest:
        _manifest(root, MANIFESTS["claude"])

    root.chmod(mode)
    try:
        if os.access(root, os.R_OK | os.X_OK):
            pytest.skip("filesystem or account bypasses directory permissions")
        _fail_on_compatibility_read(monkeypatch, "An unreadable root must not reach manifest or component reads", root)
        facts = plugin_facts(root, harness="claude-code")
        assert facts["coverage"] == "unassessed" and not facts["manifest_invalid"]
        assert facts["manifest_path"] is None
        assert not facts["child_skill_paths"] and not facts["discovery_complete"]
        result = _result(root, "claude-code")
        assert result.status == "degraded"
        assert result.catalog["evaluation_performed"] is False
        assert [finding["id"] for finding in result.findings] == ["PLUGIN-ROOT-UNASSESSED"]
    finally:
        root.chmod(0o700)


def test_dangling_claude_manifest_remains_unassessed_not_known_empty(tmp_path: Path):
    manifest = tmp_path / MANIFESTS["claude"]
    manifest.parent.mkdir()
    manifest.symlink_to(tmp_path / "missing.json")
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert facts["manifest_unchecked"] and not facts["manifest_invalid"]
    assert facts["coverage"] == "unassessed"
    result = _result(tmp_path, "claude-code")
    assert result.status == "degraded"
    assert [finding["id"] for finding in result.findings] == ["PLUGIN-MANIFEST-UNCHECKED"]


@pytest.mark.parametrize("payload", [{"name": "unrelated"}, {"description": "not a plugin"}, {}])
def test_unrelated_root_json_does_not_override_directory_skill(tmp_path: Path, payload: dict):
    root = _skill(tmp_path.resolve(), "demo").parent
    manifest = _manifest(root, "plugin.json", **payload)
    assert resolve_plugin_root(root) is None
    assert resolve_plugin_root(manifest) == root
    for target in (root, root.parent):
        targets = discover_targets(target)
        assert targets.skills == [root]
        assert not targets.plugins
        rows = [row for group in evaluate_target(target, load_profiles()).values() for row in group]
        assert rows and all(row["artifact_type"] == "skill" for row in rows)
    assert discover_targets(manifest).plugins == [root]


def test_opted_in_root_json_still_owns_root_skill(tmp_path: Path):
    root = _skill(tmp_path.resolve(), "demo").parent
    _manifest(root, "plugin.json", **{"$schema": SCHEMA})
    assert resolve_plugin_root(root) == root
    assert discover_targets(root.parent).plugins == [root]
    assert not discover_targets(root.parent).skills


@pytest.mark.parametrize("relative", ["plugin.yaml", "plugin.yml"])
@pytest.mark.parametrize("harness", ["claude-code", "openclaw"])
def test_foreign_native_manifest_does_not_hide_default_loader_skills(tmp_path: Path, relative: str, harness: str):
    root = tmp_path.resolve()
    native = _manifest(root, relative, skills=["./ignored"])
    child = _skill(root, "skills/demo")
    _skill(root, "ignored/not-selected")
    facts = plugin_facts(root, harness=harness)
    assert facts["manifest_format"] is None
    assert facts["manifest_path"] is None
    assert facts["package_manifest_path"] == str(native)
    assert facts["child_skill_paths"] == [str(child)]
    assert facts["coverage"] == "assessed"
    result = _result(root, harness)
    assert result.status == "loads"
    assert not any(finding["id"] == "PLUGIN-FORMAT-UNASSESSED" for finding in result.findings)


@pytest.mark.parametrize(
    "harness,prefix", [("codex", "CX"), ("copilot-cli", "CP"), ("openclaw", "OW"), ("hermes", "HM")]
)
@pytest.mark.parametrize("wrapped", [False, True])
def test_mcp_inventory_shape_limits_compatibility_counts(tmp_path: Path, harness: str, prefix: str, wrapped: bool):
    root = tmp_path.resolve()
    if harness == "hermes":
        _manifest(root, "plugin.json", **{"$schema": SCHEMA})
    else:
        _manifest(root, ".codex-plugin/plugin.json" if harness == "openclaw" else ".claude-plugin/plugin.json")
    servers = {"db": {"command": "node", "args": ["server.js"]}}
    config_path = root / ("mcp.json" if harness == "hermes" else ".mcp.json")
    config_path.write_text(json.dumps({"mcpServers": servers} if wrapped else servers))
    facts = plugin_facts(root, harness=harness)
    members = [member for member in facts["component_inventory"] if member["type"] == "mcp"]
    assert len(members) == 1
    assert members[0]["source_shape"] == ("wrapped" if wrapped else "flat")
    assert members[0]["effective"]
    assert members[0]["compatibility_counted"] is wrapped
    assert facts["components"]["mcp"] == int(wrapped)
    findings = {finding["id"] for finding in _result(root, harness).findings}
    if not wrapped:
        assert f"{prefix}-PLUGIN-MCP-FLAT" in findings
        assert not {"OW-PLUGIN-CODEX-MCP", "CP-PLUGIN-MCP-NAMES", f"{prefix}-PLUGIN-MCP"} & findings


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("file_count", [32, 33])
def test_mcp_shape_reuses_discovery_parse_at_config_budget(tmp_path: Path, wrapped: bool, file_count: int):
    root = tmp_path.resolve()
    paths = []
    for index in range(file_count):
        path = root / f"mcp-{index:02}.json"
        servers = {f"db-{index:02}": {"command": "node", "args": ["server.js"]}}
        # 32 valid files fit below the 8 MiB shared budget, but a reread does not.
        path.write_text(json.dumps({"mcpServers": servers} if wrapped else servers).ljust(260_000))
        paths.append(f"./{path.name}")
    _manifest(root, ".codex-plugin/plugin.json", mcpServers=paths)
    facts = plugin_facts(root, harness="codex")
    members = [member for member in facts["component_inventory"] if member["type"] == "mcp"]
    parsed = [member for member in members if not member["problem"]]
    assert len(members) == file_count
    assert len(parsed) == 32
    assert all(member["source_shape"] == ("wrapped" if wrapped else "flat") for member in parsed)
    assert all(member["compatibility_counted"] is wrapped for member in parsed)
    assert facts["components"]["mcp"] == (32 if wrapped else 0)
    assert facts["discovery_complete"] is (file_count == 32)
    assert facts["coverage"] == ("assessed" if file_count == 32 else "partial")
    findings = {finding["id"] for finding in facts["discovery_findings"]}
    assert "PLUGIN-MCP-UNASSESSED" not in findings
    if file_count == 33:
        assert "PLUGIN-MCP-CONFIG-FILE-TOO-LARGE" in findings
        assert "PLUGIN-DISCOVERY-INCOMPLETE" in findings


@pytest.mark.parametrize("scoped", [False, True])
def test_collection_quality_distinguishes_duplicate_skill_basenames(tmp_path: Path, scoped: bool):
    from skillevaluator.tier1.member_scope import SkillMemberScope, member_validator
    from skillevaluator.validators.quality_score import QualityScoreValidator

    root = tmp_path.resolve()
    first = _skill(root, "first/skills/demo").parent
    second = _skill(root, "second/skills/demo").parent
    unique = _skill(root, "unique").parent
    (first / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Use when planning a release.\n---\n# Demo\n\n"
        "## Instructions\n1. Read the release notes.\n2. List changes.\n\n"
        "## Examples\nInput: release notes.\nOutput: a summary.\n\n"
        "## Prerequisites\nRead access to the repository.\n\n"
        "## Troubleshooting\nIf notes are missing, ask the user to supply them.\n"
    )
    (second / "SKILL.md").write_text("---\nname: demo\n---\n# Demo\nDo something.\n")
    expected = {}
    for label, path in (("first/skills/demo", first), ("second/skills/demo", second), ("unique", unique)):
        singleton = QualityScoreValidator().validate(path).metadata["quality_scores"]
        assert singleton["skill_name"] == path.name
        expected[label] = {
            **singleton,
            "skill_name": label,
            "collection_skill_path": path.relative_to(root).as_posix(),
        }
    assert expected["first/skills/demo"]["dimensions"] != expected["second/skills/demo"]["dimensions"]
    scope = SkillMemberScope([first, second, unique]) if scoped else None
    result = member_validator(QualityScoreValidator, scope).validate(root)
    actual = {record["skill_name"]: record for record in result.metadata["quality_scores_all"]}
    assert actual == expected
    assert result.metadata["quality_scores"]["skill_count"] == 3
    assert {finding.file_path.split("]", 1)[0][1:] for finding in result.findings} <= expected.keys()
    assert {detail.check_name.split("]", 1)[0][1:] for detail in result.success_details} <= expected.keys()


@pytest.mark.parametrize("alias_target", ["AGENTS.md", "./AGENTS.md", "../outside.md"])
def test_collection_context_alias_is_verified_without_following(tmp_path: Path, alias_target: str):
    collection = tmp_path.resolve() / "collection"
    root = _skill(collection, "demo").parent
    (collection / "AGENTS.md").write_text("Context.")
    (collection.parent / "outside.md").write_text("Outside.")
    (collection / "CLAUDE.md").symlink_to(alias_target)
    targets = discover_targets(collection)
    if alias_target != "AGENTS.md":
        assert targets.problem
        assert not targets.skills
    else:
        assert not targets.problem
        assert targets.skills == [root]
        assert not targets.plugins


@pytest.mark.parametrize(
    "relative", [".claude-plugin/Plugin.json", ".Claude-Plugin/plugin.json", ".codex-plugin/PLUGIN.JSON"]
)
def test_case_variant_manifest_retains_physical_source_and_unknown_loader_coverage(tmp_path: Path, relative: str):
    root = tmp_path.resolve() / "package"
    manifest = _manifest(root, relative)
    commands = root / "commands"
    commands.mkdir()
    (commands / "hello.md").write_text("Say hello.")
    for target in (root, manifest, root.parent):
        targets = discover_targets(target)
        assert targets.plugins == [root]
        assert not targets.skills
        block = evaluate_target(target, load_profiles("claude-code,codex"))
        rows = [row for group in block.values() for row in group]
        assert len(rows) == 2
        assert all(row["source_path"] == str(manifest) for row in rows)
        assert all(row["coverage"] == "unassessed" and row["status"] == "degraded" for row in rows)
        assert all("PLUGIN-MANIFEST-CASE-UNASSESSED" in {f["id"] for f in row["findings"]} for row in rows)


@pytest.mark.parametrize("parent_coverage", ["degraded", "unassessed"])
def test_degraded_child_delivery_is_conditional_for_limited_parent(tmp_path: Path, parent_coverage: str):
    from skillevaluator.harness.report import harness_note

    root = tmp_path.resolve()
    _manifest(root, ".claude-plugin/plugin.json")
    child = _skill(root, "skills/demo").parent
    profile = {
        "harness": "claude-code",
        "rules": [{"id": "CHILD-DEGRADED", "when": "always", "effect": "degraded", "message": "Child limitation."}],
    }
    if parent_coverage == "degraded":
        profile["plugin"] = {"components": {"skills": "not_observed"}}
    block = evaluate_target(root, [profile])
    row = block[str(child)][0]
    assert row["status"] == row["skill_content_status"] == "degraded"
    assert row["delivery_status"] == "conditional"
    assert row["parent_plugin_status"] == "degraded"
    assert any(finding["id"] == "HARNESS-PLUGIN-PREREQUISITE" for finding in row["findings"])
    note = harness_note({str(child): [row]})
    assert "further assessment" in note
    assert "loads" not in note
