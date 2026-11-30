# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for plugin facts and per-harness plugin rules."""

import json
import os
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.harness import evaluate_plugin, is_plugin_root, load_profiles, plugin_facts

AGENT_V1 = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


def _plugin(
    root: Path, manifest: str | None, data: dict | None = None, components: tuple[str, ...] = ("skills",)
) -> Path:
    root.mkdir(parents=True)
    if manifest:
        (root / manifest).parent.mkdir(parents=True, exist_ok=True)
        (root / manifest).write_text(json.dumps(data or {"name": "demo", "version": "0.1.0"}))
    if "skills" in components:
        (root / "skills/demo").mkdir(parents=True)
        (root / "skills/demo/SKILL.md").write_text("---\nname: demo\ndescription: Use when testing.\n---\nBody\n")
    if "commands" in components:
        (root / "commands").mkdir()
        (root / "commands/run.md").write_text("---\ndescription: Run\n---\nRun $ARGUMENTS\n")
    if "mcp" in components:
        (root / ".mcp.json").write_text(json.dumps({"mcpServers": {"a": {"command": "x"}, "b": {"command": "y"}}}))
    return root


def _status(root: Path) -> dict[str, tuple[str, list[str]]]:
    facts = plugin_facts(root)
    out = {}
    for profile in load_profiles():
        result = evaluate_plugin(profile, facts)
        out[result.harness] = (result.status, [f["id"] for f in result.findings])
    return out


@pytest.fixture(autouse=True)
def _empty_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setattr(Path, "home", lambda: home)


def test_every_profile_has_plugin_section():
    for profile in load_profiles():
        assert "rules" in profile["plugin"] and "components" in profile["plugin"]


def test_facts_detect_formats_name_and_components(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "commands", "mcp"))
    facts = plugin_facts(root)
    assert is_plugin_root(root) and facts["fmt_claude"] and not facts["fmt_codex"]
    assert facts["plugin_name"] == "demo"
    assert facts["components"] == {"skills": 1, "commands": 1, "agents": 0, "hooks": 0, "mcp": 2, "lsp": 0}


def test_claude_format_acceptance_matrix(tmp_path: Path):
    s = _status(_plugin(tmp_path / "p", ".claude-plugin/plugin.json"))
    assert {h: v[0] for h, v in s.items()} == {
        "claude-code": "loads",
        "codex": "loads",
        "copilot-cli": "loads",
        "hermes": "not_loaded",
        "openclaw": "loads",
        "opencode": "not_loaded",
        "pi": "not_loaded",
    }
    assert "CX-PLUGIN-NAMESPACE" in s["codex"][1]


def test_codex_only_bundle_is_refused_by_copilot(tmp_path: Path):
    s = _status(_plugin(tmp_path / "p", ".codex-plugin/plugin.json"))
    assert s["copilot-cli"][0] == "not_loaded" and s["codex"][0] == "loads"


def test_agent_v1_needs_schema_for_hermes(tmp_path: Path):
    good = _status(_plugin(tmp_path / "a", "plugin.json", {"$schema": AGENT_V1, "name": "demo", "version": "1"}))
    plain = _status(_plugin(tmp_path / "b", "plugin.json", {"name": "demo"}))
    assert good["hermes"][0] == "loads" and "HM-PLUGIN-DISABLED" in good["hermes"][1]
    assert plain["hermes"][0] == "not_loaded"


def test_undelivered_components_degrade(tmp_path: Path):
    s = _status(_plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "commands", "mcp")))
    assert s["codex"][0] == "degraded" and "CX-PLUGIN-COMMANDS" in s["codex"][1]
    assert s["openclaw"][0] == "degraded" and "OW-PLUGIN-MCP" in s["openclaw"][1]
    assert s["claude-code"][0] == "loads" and "CC-PLUGIN-MCP" in s["claude-code"][1]


def test_claude_inline_plugin_needs_default_folders(tmp_path: Path):
    inline = tmp_path / "inline"
    _plugin(inline, None)
    (inline / "plugin.json").write_text(json.dumps({"name": "inline"}))
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "plugin.json").write_text(json.dumps({"name": "empty"}))
    assert plugin_facts(inline)["default_dirs"] and _status(inline)["claude-code"][0] == "loads"
    assert _status(empty)["claude-code"] == ("not_loaded", ["CC-PLUGIN-EMPTY"])


def test_malformed_manifest_is_a_fact_not_a_crash(tmp_path: Path):
    root = _plugin(tmp_path / "p", None)
    (root / ".claude-plugin").mkdir()
    (root / ".claude-plugin/plugin.json").write_text("{not json")
    facts = plugin_facts(root)
    assert facts["manifest_invalid"] and facts["plugin_name"] == "p"


def test_harness_check_prints_plugin_panel(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    result = CliRunner().invoke(cli, ["harness-check", str(root)])
    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output and "opencode" in result.output


def test_codex_agent_plugins_cap_and_hooks(tmp_path: Path):
    def bundle(name: str, manifest: str, data: dict) -> Path:
        root = _plugin(tmp_path / name, manifest, data)
        (root / "skills/demo/SKILL.md").write_text(
            "---\nname: demo\ndescription: Use when testing.\n---\n" + "x" * 8200
        )
        (root / "hooks").mkdir()
        (root / "hooks/hooks.json").write_text(json.dumps({"hooks": {"Stop": []}}))
        return root

    agent = _status(bundle("a", "plugin.json", {"$schema": AGENT_V1, "name": "demo", "version": "1"}))["codex"]
    codex = _status(bundle("c", ".codex-plugin/plugin.json", {"name": "demo", "version": "1"}))["codex"]
    assert agent[0] == "degraded" and {"CX-PLUGIN-SKILL-CAP", "CX-PLUGIN-AGENT-HOOKS"} <= set(agent[1])
    assert codex[0] == "loads" and "CX-PLUGIN-HOOKS" in codex[1] and "CX-PLUGIN-SKILL-CAP" not in codex[1]


def test_unreadable_or_malformed_manifest_is_not_an_accepted_format(tmp_path: Path):
    from skillevaluator.harness.plugin import plugin_facts

    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text("{not json", encoding="utf-8")
    facts = plugin_facts(tmp_path)
    assert facts["manifest_invalid"] and not facts["fmt_claude"] and not facts["any_manifest"]


def test_manifest_only_plugin_is_flagged_as_adding_nothing(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text('{"name": "empty"}', encoding="utf-8")
    facts = plugin_facts(tmp_path)
    claude = next(p for p in load_profiles() if p["harness"] == "claude-code")
    result = evaluate_plugin(claude, facts)
    assert result.status == "loads"
    assert [f["id"] for f in result.findings] == ["CC-PLUGIN-NO-COMPONENTS"]


def test_dangling_skill_link_does_not_abort_plugin_facts(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text('{"name": "p"}', encoding="utf-8")
    (tmp_path / "skills" / "gone").mkdir(parents=True)
    (tmp_path / "skills" / "gone" / "SKILL.md").symlink_to(tmp_path / "missing.md")
    assert plugin_facts(tmp_path)["max_skill_bytes"] == 0


def test_unreadable_skill_is_not_counted_as_delivered(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text('{"name": "p"}', encoding="utf-8")
    (tmp_path / "skills" / "gone").mkdir(parents=True)
    (tmp_path / "skills" / "gone" / "SKILL.md").symlink_to(tmp_path / "missing.md")
    (tmp_path / "skills" / "loop").mkdir()
    (tmp_path / "skills" / "loop" / "SKILL.md").symlink_to(tmp_path / "skills" / "loop" / "SKILL.md")
    facts = plugin_facts(tmp_path)
    assert facts["components"]["skills"] == 0
    assert facts["max_skill_bytes"] == 0
    claude = next(p for p in load_profiles() if p["harness"] == "claude-code")
    assert [f["id"] for f in evaluate_plugin(claude, facts).findings] == ["CC-PLUGIN-NO-COMPONENTS"]
    (tmp_path / "skills" / "real").mkdir()
    (tmp_path / "skills" / "real" / "SKILL.md").write_text("---\nname: real\n---\n", encoding="utf-8")
    facts = plugin_facts(tmp_path)
    assert facts["components"]["skills"] == 1
    assert facts["max_skill_bytes"] > 0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_named_pipe_skill_is_skipped_without_blocking(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text('{"name": "p"}', encoding="utf-8")
    (tmp_path / "skills" / "pipe").mkdir(parents=True)
    fifo = tmp_path / "skills" / "pipe" / "SKILL.md"
    os.mkfifo(fifo)
    out: dict = {}
    worker = threading.Thread(target=lambda: out.update(plugin_facts(tmp_path)), daemon=True)
    worker.start()
    worker.join(5)
    if worker.is_alive():  # still blocked in open(); unblock it so the thread can end
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
        pytest.fail("plugin_facts blocked on a named-pipe SKILL.md")
    assert out["components"]["skills"] == 0
    assert out["max_skill_bytes"] == 0


def test_components_declared_in_the_manifest_are_not_reported_missing(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    manifest = {"name": "p", "commands": "./custom/commands"}
    (tmp_path / ".claude-plugin" / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    claude = next(p for p in load_profiles() if p["harness"] == "claude-code")
    assert not evaluate_plugin(claude, plugin_facts(tmp_path)).findings


def test_component_rule_replaces_the_generic_delivery_finding(tmp_path: Path):
    manifest = {"$schema": "https://agent-plugins.org/schemas/v1/plugin.json", "name": "p"}
    (tmp_path / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "hooks").mkdir()
    (tmp_path / "hooks" / "hooks.json").write_text('{"hooks": {"PreToolUse": []}}', encoding="utf-8")
    codex = next(p for p in load_profiles() if p["harness"] == "codex")
    ids = [f["id"] for f in evaluate_plugin(codex, plugin_facts(tmp_path)).findings]
    assert "CX-PLUGIN-AGENT-HOOKS" in ids and "CX-PLUGIN-HOOKS" not in ids


def _quoted_skill(tmp_path: Path) -> Path:
    skill = tmp_path / ".claude" / "skills" / "demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        '---\nname: demo\ndescription: Use when testing "quoted" text.\n---\nBody.\n', encoding="utf-8"
    )
    return skill


def test_findings_carry_their_rule_confidence(tmp_path: Path):
    out = tmp_path / "h.json"
    CliRunner().invoke(cli, ["harness-check", str(_quoted_skill(tmp_path)), "--json", str(out)])
    block = json.loads(out.read_text(encoding="utf-8"))["harness_compatibility"]
    findings = [f for rows in block.values() for row in rows for f in row["findings"]]
    assert findings and all(f.get("confidence") for f in findings)


def test_plugin_rows_flag_an_unverified_release(tmp_path: Path):
    (tmp_path / ".codex-plugin").mkdir()
    (tmp_path / ".codex-plugin" / "plugin.json").write_text('{"name": "p"}', encoding="utf-8")
    codex = next(p for p in load_profiles() if p["harness"] == "codex")
    result = evaluate_plugin(codex, plugin_facts(tmp_path), {"harness_versions": {"codex": "9.9.9"}})
    assert "VERSION-UNVERIFIED" in [f["id"] for f in result.findings]


def test_unknown_harness_version_name_is_a_usage_error(tmp_path: Path):
    result = CliRunner().invoke(cli, ["harness-check", str(_quoted_skill(tmp_path)), "--harness-version", "codeex=1.0"])
    assert result.exit_code == 2 and "codeex" in result.output


def test_json_key_count_survives_a_file_nested_past_the_parser_recursion_limit(tmp_path: Path):
    from skillevaluator.harness.plugin import _json_keys

    nested = tmp_path / "hooks.json"
    nested.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

    assert _json_keys(nested) == 1


def test_plugin_json_nested_past_the_parser_recursion_limit_is_an_invalid_manifest(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin" / "plugin.json").write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")

    assert plugin_facts(tmp_path)["manifest_invalid"] is True


MANIFEST_LOCATIONS = (
    ".claude-plugin/plugin.json",
    ".codex-plugin/plugin.json",
    ".cursor-plugin/plugin.json",
    ".github/plugin/plugin.json",
    ".plugin/plugin.json",
    "plugin.json",
    "plugin.yaml",
)


def _report(target: Path, out: Path) -> tuple[str, dict]:
    """The plugin panel and schema hints as printed, and the JSON block, of ``harness-check <target>``."""
    result = CliRunner().invoke(cli, ["harness-check", str(target), "--json", str(out)])
    assert result.exit_code == 0, result.output
    panel = result.output.split("Harness compatibility")[0] + "\n".join(_schema_hints(result.output))
    return panel, json.loads(out.read_text(encoding="utf-8"))["harness_compatibility"]


@pytest.mark.parametrize("manifest", MANIFEST_LOCATIONS)
def test_manifest_path_reports_the_same_as_the_plugin_folder(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "demo-plugin", manifest, components=("skills", "commands", "mcp")).resolve()
    panel, block = _report(root, tmp_path / "out.json")
    assert "Plugin compatibility · demo" in panel
    assert list(block) == [f"{root} (plugin)", str(root / "skills" / "demo")]
    assert _report(root / manifest, tmp_path / "out.json") == (panel, block)
    assert _report((root / manifest).parent, tmp_path / "out.json") == (panel, block)


@pytest.mark.parametrize("manifest", [".claude-plugin/plugin.json", ".github/plugin/plugin.json"])
def test_case_aliases_of_manifest_paths_use_the_same_plugin_report(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "demo-plugin", manifest).resolve()
    alias = root / manifest.upper()
    if not alias.exists():
        pytest.skip("requires a case-insensitive filesystem")

    out = tmp_path / "out.json"
    expected = _report(root, out)
    assert _report(alias.parent, out) == expected
    assert _report(alias, out) == expected


def test_distinct_case_variant_folder_does_not_promote_its_parent(tmp_path: Path):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json").resolve()
    other = root / ".CLAUDE-PLUGIN"
    if other.exists():
        pytest.skip("requires a case-sensitive filesystem")
    other.mkdir()
    marketplace = other / "marketplace.json"
    marketplace.write_text('{"name": "separate", "plugins": []}', encoding="utf-8")

    for target in (other, marketplace):
        result = CliRunner().invoke(cli, ["harness-check", str(target)])
        assert result.exit_code != 0 and "No skills found" in result.output


def test_explicit_manifest_uses_its_owner_even_when_its_folder_is_a_plugin(tmp_path: Path):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json").resolve()
    nested = root / ".claude-plugin"
    (nested / "plugin.yaml").write_text("name: nested\n", encoding="utf-8")

    out = tmp_path / "out.json"
    owner_report = _report(root, out)
    assert list(_report(nested, out)[1]) == [f"{nested} (plugin)"]
    assert _report(nested / "plugin.json", out) == owner_report


@pytest.mark.parametrize("manifest", [rel for rel in MANIFEST_LOCATIONS if "/" in rel])
def test_manifest_folder_is_not_a_plugin_root(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "demo-plugin", manifest)
    assert is_plugin_root(root) and not is_plugin_root((root / manifest).parent)


def test_plugin_called_plugin_or_under_dot_github_is_checked_as_itself(tmp_path: Path):
    plugins = [
        (tmp_path / "a" / "plugin", "plugin.json"),
        (tmp_path / "b" / "plugin", ".claude-plugin/plugin.json"),
        (tmp_path / "c" / ".github" / "plugins" / "demo", ".claude-plugin/plugin.json"),
        (tmp_path / "d" / ".github" / "plugin", ".claude-plugin/plugin.json"),
    ]
    for folder, manifest in plugins:
        root = _plugin(folder, manifest).resolve()
        assert is_plugin_root(root)
        assert f"{root} (plugin)" in _report(root, tmp_path / "out.json")[1]
        assert f"{root} (plugin)" in _report(root / manifest, tmp_path / "out.json")[1]


def test_other_files_and_skill_paths_are_read_as_before(tmp_path: Path):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json").resolve()
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    expected = _report(root, tmp_path / "out.json")
    assert _report(root / "README.md", tmp_path / "out.json") == expected
    for skill in (root / "skills" / "demo", root / "skills" / "demo" / "SKILL.md"):
        assert list(_report(skill, tmp_path / "out.json")[1]) == [str(root / "skills" / "demo")]


def test_another_file_in_the_manifest_folder_stands_for_the_plugin(tmp_path: Path):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json").resolve()
    marketplace = root / ".claude-plugin" / "marketplace.json"
    marketplace.write_text('{"name": "m", "plugins": []}', encoding="utf-8")
    assert _report(marketplace, tmp_path / "out.json") == _report(root, tmp_path / "out.json")


@pytest.mark.parametrize("with_codex_manifest", [False, True])
def test_manifest_folder_without_a_plugin_manifest_is_not_read_as_its_parent(tmp_path: Path, with_codex_manifest: bool):
    repo = tmp_path / "repo"
    (repo / ".claude-plugin").mkdir(parents=True)
    marketplace = repo / ".claude-plugin" / "marketplace.json"
    marketplace.write_text('{"name": "m", "plugins": []}', encoding="utf-8")
    if with_codex_manifest:
        (repo / ".codex-plugin").mkdir()
        (repo / ".codex-plugin/plugin.json").write_text('{"name": "codex-demo"}', encoding="utf-8")
    (repo / "skills" / "demo").mkdir(parents=True)
    (repo / "skills" / "demo" / "SKILL.md").write_text("---\nname: demo\ndescription: Use when testing.\n---\nBody\n")
    for target in (marketplace.parent, marketplace):
        result = CliRunner().invoke(cli, ["harness-check", str(target)])
        assert result.exit_code != 0 and "No skills found" in result.output


@pytest.mark.parametrize("manifest", [".claude-plugin/plugin.json", "plugin.json", "plugin.yaml"])
def test_symlinked_manifest_is_checked_from_its_plugin_root(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "demo-plugin", manifest)
    link = root / manifest
    contents = tmp_path / "shared-manifest"
    link.rename(contents)
    try:
        link.symlink_to(contents)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    assert _report(link, tmp_path / "out.json") == _report(root, tmp_path / "out.json")


@pytest.mark.parametrize("alias_folder", ["", ".claude-plugin"])
def test_other_symlinked_file_still_checks_its_destination_directory(tmp_path: Path, alias_folder: str):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json")
    readme = root / "README.md"
    readme.write_text("# Demo", encoding="utf-8")
    other = _plugin(tmp_path / "other-plugin", ".claude-plugin/plugin.json")
    alias = other / alias_folder / "shared-readme.md"
    try:
        alias.symlink_to(readme)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    assert _report(alias, tmp_path / "out.json") == _report(root, tmp_path / "out.json")


def test_plugin_root_for_keeps_relative_paths_and_agrees_with_validate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from skillevaluator.cli_core import resolve_plugin_path
    from skillevaluator.harness.plugin import plugin_root_for

    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json")
    manifest = root / ".claude-plugin" / "plugin.json"
    assert plugin_root_for(manifest) == resolve_plugin_path(manifest) == root
    monkeypatch.chdir(tmp_path)
    assert plugin_root_for(Path("demo-plugin/.claude-plugin")) == Path("demo-plugin")
    monkeypatch.chdir(root)
    assert plugin_root_for(Path(".claude-plugin/plugin.json")) == Path()
    assert is_plugin_root(Path()) and not is_plugin_root(Path(".claude-plugin"))


_CLEAN_SKILL = "---\nname: demo\ndescription: Use when testing.\n---\n# Demo\n\nBody\n"


def _schema_hints(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("Tier 1 schema also fails for ")]


def test_harness_check_prints_no_schema_hint_for_the_plugin_entry(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    (root / "skills/demo/SKILL.md").write_text(_CLEAN_SKILL, encoding="utf-8")
    out = tmp_path / "h.json"
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--json", str(out)])
    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output and _schema_hints(result.output) == []
    block = json.loads(out.read_text(encoding="utf-8"))["harness_compatibility"]
    assert [key.endswith(" (plugin)") for key in block] == [True, False]  # the plugin rows stay in the JSON


@pytest.mark.parametrize("manifest", [".claude-plugin/plugin.json", ".github/plugin/plugin.json"])
def test_manifest_file_under_a_directory_alias_uses_the_plugin_report(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "demo-bundle", manifest).resolve()
    alias = tmp_path / "manifest-folder"
    try:
        alias.symlink_to((root / manifest).parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable: {exc}")

    # Place a sibling at the synthetic report label to catch filesystem-based filtering.
    root.with_name(f"{root.name} (plugin)").mkdir()
    out = tmp_path / "out.json"
    expected = _report(root, out)
    panel, block = expected
    assert list(block) == [f"{root} (plugin)", str(root / "skills" / "demo")]
    assert panel.count("Tier 1 schema also fails for ") == 1
    assert "Tier 1 schema also fails for demo: " in panel
    assert _report(alias, out) == expected
    assert _report(alias / "plugin.json", out) == expected


def test_harness_check_prints_no_schema_hint_for_a_plugin_without_skills(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=("commands",))
    result = CliRunner().invoke(cli, ["harness-check", str(root)])
    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output and _schema_hints(result.output) == []


def test_harness_check_keeps_the_schema_hint_for_a_plugin_member_skill(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")  # its skill has no top-level heading
    result = CliRunner().invoke(cli, ["harness-check", str(root)])
    assert result.exit_code == 0, result.output
    assert _schema_hints(result.output) == [
        "Tier 1 schema also fails for demo: [SCHEMA-HIGH] Missing top-level heading (# Title) in SKILL.md body. "
        "Run `skillevaluator validate --tiers 1` for details."
    ]


def test_skill_folder_named_like_a_plugin_entry_keeps_its_schema_hint(tmp_path: Path):
    _plugin(tmp_path / "demo", ".claude-plugin/plugin.json", components=())
    skill = tmp_path / "demo (plugin)"  # the same text as the key of the plugin entry for ./demo
    skill.mkdir()
    (skill / "SKILL.md").write_text(_CLEAN_SKILL, encoding="utf-8")
    for target in (skill, tmp_path):
        result = CliRunner().invoke(cli, ["harness-check", str(target)])
        assert result.exit_code == 0, result.output
        hints = _schema_hints(result.output)
        assert len(hints) == 1 and hints[0].startswith(
            "Tier 1 schema also fails for demo (plugin): [SCHEMA-HIGH] Folder 'demo (plugin)' must be kebab-case"
        )


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs file permissions")
@pytest.mark.parametrize("target", [".claude-plugin/plugin.json", ".claude-plugin", "."])
def test_folder_that_cannot_be_examined_does_not_stop_the_check(tmp_path: Path, target: str):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    (root / ".github").mkdir()
    (root / ".github").chmod(0)
    try:
        result = CliRunner().invoke(cli, ["harness-check", str(root / target), "--harness", "claude-code"])
    finally:
        (root / ".github").chmod(0o755)
    assert result.exit_code == 0 and "Plugin compatibility" in result.output, result.output


def test_relative_manifest_from_its_folder_uses_the_plugin_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=())
    direct_report = tmp_path / "direct.json"
    relative_report = tmp_path / "relative.json"
    direct = CliRunner().invoke(cli, ["harness-check", str(root), "--json", str(direct_report)])
    assert direct.exit_code == 0, direct.output
    monkeypatch.chdir(root / ".claude-plugin")
    relative = CliRunner().invoke(cli, ["harness-check", "plugin.json", "--json", str(relative_report)])
    assert relative.exit_code == 0, relative.output
    assert "Tier 1 schema also fails" not in relative.output
    assert relative_report.read_bytes() == direct_report.read_bytes()
