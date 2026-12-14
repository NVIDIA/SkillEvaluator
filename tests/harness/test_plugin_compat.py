# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for plugin facts and per-harness plugin rules."""

import copy
import json
import os
import threading
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.constants import PLUGIN_COMPONENT_MAX_ITEMS, PLUGIN_CONFIG_MAX_BYTES
from skillevaluator.harness import (
    ProfileError,
    evaluate_plugin,
    evaluate_profile,
    facts_for,
    is_plugin_root,
    load_profiles,
    plugin_facts,
)
from skillevaluator.harness.evaluation import evaluate_target
from skillevaluator.harness.overlay import _no_target_facts, _Rule, profile_names, skill_facts
from skillevaluator.harness.plugin import _no_target_plugin_facts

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


def _plugin_rows(block: dict) -> list[dict]:
    return [row for rows in block.values() for row in rows if row.get("artifact_type") == "plugin"]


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
    # OpenClaw reads this bundle as Claude format, where commands were not verified: a note, not a degraded status.
    assert s["openclaw"][0] == "loads" and {"OW-PLUGIN-COMMANDS", "OW-PLUGIN-MCP"} <= set(s["openclaw"][1])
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


@pytest.mark.parametrize("harnesses", ["openclaw", "openclaw,copilot-cli"])
def test_harness_check_reports_a_native_only_openclaw_plugin(tmp_path: Path, harnesses: str):
    root = _plugin(
        tmp_path / "demo",
        "openclaw.plugin.json",
        {"id": "demo", "configSchema": {"type": "object", "properties": {}}},
        components=(),
    )
    _manifest(
        root,
        "package.json",
        json.dumps({"name": "demo", "version": "1.0.0", "openclaw": {"extensions": ["./index.js"]}}),
    )
    _manifest(root, "index.js", "module.exports = function register() {};")
    report = tmp_path / "report.json"
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", harnesses, "--json", str(report)])

    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output
    assert "Tier 1 schema also fails" not in result.output
    block = json.loads(report.read_text(encoding="utf-8"))["harness_compatibility"]
    assert set(block) == {str(root / "openclaw.plugin.json")}
    rows = {row["harness"]: row for row in _plugin_rows(block)}
    assert set(rows) == set(harnesses.split(","))
    assert rows["openclaw"]["status"] == "degraded"
    assert "OW-PLUGIN-NATIVE-UNCHECKED" in {finding["id"] for finding in rows["openclaw"]["findings"]}
    assert rows["openclaw"]["coverage"] == "unassessed"


def test_harness_check_reports_bundled_skill_failures_without_rereading_schema(tmp_path: Path):
    root = _plugin(tmp_path / "demo", ".claude-plugin/plugin.json")
    (root / "skills/demo/SKILL.md").write_text("# Missing frontmatter\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", "openclaw"])

    assert result.exit_code == 0, result.output
    assert "not loaded" in result.output
    assert "Tier 1 schema also fails" not in result.output
    assert "Tier 1 schema also fails for demo (plugin)" not in result.output


def test_default_only_skill_folder_still_has_no_plugin_panel(tmp_path: Path):
    root = _plugin(tmp_path / "workspace", None)
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", "openclaw"])
    assert result.exit_code == 0, result.output
    assert "Harness compatibility" in result.output
    assert "Plugin compatibility" not in result.output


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
    facts = plugin_facts(tmp_path, harness="claude-code")
    assert facts["components"]["skills"] == 0
    assert facts["max_skill_bytes"] == 0
    claude = next(p for p in load_profiles() if p["harness"] == "claude-code")
    result = evaluate_plugin(claude, facts)
    assert result.status == "degraded"
    assert "PLUGIN-DISCOVERY-INCOMPLETE" in [f["id"] for f in result.findings]
    (tmp_path / "skills" / "real").mkdir()
    (tmp_path / "skills" / "real" / "SKILL.md").write_text("---\nname: real\n---\n", encoding="utf-8")
    (tmp_path / "skills/gone/SKILL.md").unlink()
    (tmp_path / "skills/loop/SKILL.md").unlink()
    facts = plugin_facts(tmp_path, harness="claude-code")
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


def test_declared_missing_components_are_reported(tmp_path: Path):
    (tmp_path / ".claude-plugin").mkdir()
    manifest = {"name": "p", "commands": "./custom/commands"}
    (tmp_path / ".claude-plugin" / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    claude = next(p for p in load_profiles() if p["harness"] == "claude-code")
    result = evaluate_plugin(claude, plugin_facts(tmp_path, harness="claude-code"))
    assert result.status == "degraded"
    assert "PLUGIN-COMPONENT-PATH-MISSING" in [f["id"] for f in result.findings]


def test_component_rule_replaces_the_generic_delivery_finding(tmp_path: Path):
    manifest = {"$schema": AGENT_V1, "name": "p", "version": "1.0.0"}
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


def _openclaw(root: Path):
    profile = next(p for p in load_profiles() if p["harness"] == "openclaw")
    return evaluate_plugin(profile, plugin_facts(root))


@pytest.mark.parametrize("components", [("skills", "mcp"), ("mcp",)], ids=["with-skills", "mcp-only"])
def test_openclaw_preserves_the_codex_mcp_probe_result(tmp_path: Path, components: tuple[str, ...]):
    result = _openclaw(_plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=components))
    assert result.status == "degraded"
    assert [(finding["id"], finding["effect"]) for finding in result.findings] == [
        ("OW-PLUGIN-CODEX-MCP", "degraded"),
    ]
    assert result.findings[0]["confidence"] == "high"


def test_openclaw_keeps_the_deferred_mcp_advisory_for_a_claude_bundle(tmp_path: Path):
    result = _openclaw(_plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "mcp")))
    assert result.status == "loads"
    assert [(finding["id"], finding["effect"]) for finding in result.findings] == [("OW-PLUGIN-MCP", "advisory")]


BROKEN = '{"name": "demo", "version": '
VALID = '{"name": "demo", "version": "0.1.0"}'


def _manifest(root: Path, rel: str, text: str) -> Path:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text, encoding="utf-8")
    return root


def _bundle(root: Path, manifests: tuple[str, ...], kinds: tuple[str, ...] = ()) -> Path:
    """A bundle with one skill, the given manifests and one component of each kind in ``kinds``.

    ``agent`` stands for a root plugin.json that carries the Agent Plugins schema.
    """
    _plugin(root, None, components=("skills", "commands") if "commands" in kinds else ("skills",))
    for manifest in manifests:
        path = root / ("plugin.json" if manifest == "agent" else manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"$schema": AGENT_V1, "name": "demo"} if manifest == "agent" else {"name": "demo"}))
    if "agents" in kinds:
        (root / "agents").mkdir()
        (root / "agents/helper.md").write_text("---\nname: helper\ndescription: Helps.\n---\nHelp\n")
    if "hooks" in kinds:
        (root / "hooks").mkdir()
        (root / "hooks/hooks.json").write_text(json.dumps({"hooks": {"Stop": []}}))
    if "mcp" in kinds:
        (root / "mcp.json").write_text(json.dumps({"mcpServers": {"a": {"type": "stdio", "command": "x"}}}))
    if "lsp" in kinds:
        (root / ".lsp.json").write_text(json.dumps({"srv": {"command": "x"}}))
    return root


def _plugin_findings(root: Path, harness: str) -> tuple[str, dict[str, dict[str, str]]]:
    profile = next(p for p in load_profiles() if p["harness"] == harness)
    result = evaluate_plugin(profile, plugin_facts(root))
    assert len({f["id"] for f in result.findings}) == len(result.findings)
    return result.status, {f["id"]: f for f in result.findings}


def test_component_tables_separate_tested_from_untested_kinds():
    cells = {p["harness"]: p["plugin"]["components"] for p in load_profiles()}

    def kinds(outcome: str) -> dict[str, list[str]]:
        found = {h: sorted(k for k, v in table.items() if v == outcome) for h, table in cells.items()}
        return {h: k for h, k in found.items() if k}

    assert kinds("not_observed") == {"codex": ["agents", "commands"], "openclaw": ["agents", "hooks"]}
    assert kinds("untested") == {
        "codex": ["lsp"],
        "copilot-cli": ["lsp"],
        "hermes": ["agents", "commands", "hooks", "lsp", "mcp"],
        "openclaw": ["commands"],
    }


def test_every_component_outcome_has_an_effect_and_a_message():
    from skillevaluator.harness.plugin import OUTCOME_EFFECT, OUTCOME_TEXT

    used = {v for p in load_profiles() for v in p["plugin"]["components"].values()}
    assert used <= set(OUTCOME_EFFECT)
    assert {o for o, effect in OUTCOME_EFFECT.items() if effect} == set(OUTCOME_TEXT)
    assert OUTCOME_EFFECT["untested"] == "advisory"
    assert "when tested" not in OUTCOME_TEXT["untested"]
    assert "not registered" not in OUTCOME_TEXT["not_observed"]
    # What one harness's documentation says belongs in that harness's profile, not in a shared outcome text.
    assert not any("documentation" in text for text in OUTCOME_TEXT.values())


def test_untested_component_kind_is_a_note_and_does_not_degrade(tmp_path: Path):
    with_lsp = _bundle(tmp_path / "l", (".claude-plugin/plugin.json",), ("lsp",))
    with_commands = _bundle(tmp_path / "c", (".claude-plugin/plugin.json",), ("commands",))
    agent = _bundle(tmp_path / "a", ("agent",), ("lsp",))
    native = _bundle(tmp_path / "n", ("plugin.yaml",), ("commands", "agents", "hooks", "mcp", "lsp"))
    cases = [
        (with_lsp, "codex", ["CX-PLUGIN-LSP"]),
        (with_commands, "openclaw", ["OW-PLUGIN-COMMANDS"]),
        (agent, "hermes", ["HM-PLUGIN-LSP"]),
        (native, "hermes", [f"HM-PLUGIN-{kind}" for kind in ("COMMANDS", "AGENTS", "HOOKS", "MCP", "LSP")]),
    ]
    for root, harness, ids in cases:
        status, findings = _plugin_findings(root, harness)
        assert status == "loads", harness
        for rule_id in ids:
            finding = findings[rule_id]
            assert finding["effect"] == "advisory" and finding["outcome"] == "untested", rule_id
            assert "not tested on this harness" in finding["message"] and "when tested" not in finding["message"]
            assert finding["fix"]


def test_component_kinds_with_a_negative_test_still_degrade(tmp_path: Path):
    claude = _bundle(tmp_path / "c", (".claude-plugin/plugin.json",), ("agents", "hooks"))
    for harness, ids in (("codex", ["CX-PLUGIN-AGENTS"]), ("openclaw", ["OW-PLUGIN-AGENTS", "OW-PLUGIN-HOOKS"])):
        status, findings = _plugin_findings(claude, harness)
        assert status == "degraded", harness
        for rule_id in ids:
            finding = findings[rule_id]
            assert finding["effect"] == "degraded" and finding["outcome"] == "not observed", rule_id
            assert finding["message"].endswith("did not reach the model or run when tested.")


def test_codex_commands_stay_degraded_and_say_what_was_tested(tmp_path: Path):
    # The helper's command body uses $ARGUMENTS, the one command shape that was tested on Codex.
    manifests = {"c": ".claude-plugin/plugin.json", "x": ".codex-plugin/plugin.json", "u": ".cursor-plugin/plugin.json"}
    bundles = [_bundle(tmp_path / name, (manifest,), ("commands",)) for name, manifest in manifests.items()]
    for root in [*bundles, _bundle(tmp_path / "a", ("agent",), ("commands",))]:
        status, findings = _plugin_findings(root, "codex")
        finding = findings["CX-PLUGIN-COMMANDS"]
        assert status == "degraded", root.name
        assert finding["effect"] == "degraded" and finding["outcome"] == "not observed"
        assert finding["message"] == (
            "Plugin commands did not reach the model when tested. "
            "The tested command used $ARGUMENTS; commands without $ARGUMENTS were not tested."
        )
        assert finding["fix"] and finding["confidence"] == "medium"
    refused = tmp_path / "refused"
    _plugin(refused, "plugin.yaml", components=("commands",))
    assert _status(refused)["codex"] == ("not_loaded", ["CX-PLUGIN-FORMAT"])


def test_openclaw_commands_degrade_unless_the_bundle_is_read_as_claude_format(tmp_path: Path):
    claude, codex, cursor = (f".{name}-plugin/plugin.json" for name in ("claude", "codex", "cursor"))
    cases = {
        "claude": ((claude,), "untested"),
        "claude-agent": ((claude, "agent"), "untested"),
        "plain-json": (("plugin.json",), "untested"),
        "codex": ((codex,), "not observed"),
        "cursor": ((cursor,), "not observed"),
        "agent": (("agent",), "not observed"),
        # .codex-plugin and .cursor-plugin win over .claude-plugin when OpenClaw picks the bundle format.
        "claude-codex": ((claude, codex), "not observed"),
        "claude-cursor": ((claude, cursor), "not observed"),
    }
    for name, (manifests, outcome) in cases.items():
        status, findings = _plugin_findings(_bundle(tmp_path / name, manifests, ("commands",)), "openclaw")
        finding = findings["OW-PLUGIN-COMMANDS"]
        assert finding["outcome"] == outcome, name
        if outcome == "untested":
            assert status == "loads" and finding["effect"] == "advisory", name
            assert finding["message"] == "1 commands: not tested on this harness."
        else:
            assert status == "degraded" and finding["effect"] == "degraded", name
            assert "only for Claude-format bundles" in finding["message"] and finding["fix"]
    refused = _manifest(
        _plugin(tmp_path / "refused", None, components=("commands",)), ".codex-plugin/plugin.json", BROKEN
    )
    status, ids = _status(refused)["openclaw"]
    assert status == "not_loaded" and "OW-PLUGIN-COMMANDS" not in ids


def test_hermes_component_findings_are_scoped_to_portable_packages(tmp_path: Path):
    # Hermes was tested with an Agent Plugins bundle (a portable package) only, so only that shape has a result.
    package = _bundle(tmp_path / "a", ("agent",), ("commands", "agents", "hooks", "mcp"))
    status, findings = _plugin_findings(package, "hermes")
    assert status == "degraded"
    for kind, confidence in (("COMMANDS", "high"), ("AGENTS", "medium"), ("HOOKS", "high")):
        finding = findings[f"HM-PLUGIN-{kind}"]
        assert finding["effect"] == "degraded" and finding["outcome"] == "not observed", kind
        assert "portable package" in finding["message"] and finding["message"].endswith("when tested.")
        assert finding["confidence"] == confidence, kind
    mcp = findings["HM-PLUGIN-MCP"]
    assert (mcp["effect"], mcp["outcome"], mcp["confidence"]) == ("advisory", "disputed", "medium")
    assert mcp["message"] == (
        "MCP servers of a portable package did not start when tested, "
        "although Hermes documents stdio servers from a root mcp.json."
    )
    assert mcp["fix"]
    only_mcp = _bundle(tmp_path / "m", ("agent",), ("mcp",))
    assert _plugin_findings(only_mcp, "hermes")[0] == "loads"


@pytest.mark.parametrize("filename", ["plugin.yaml", "plugin.yml"])
def test_hermes_prefers_native_manifest_over_portable_manifest(tmp_path: Path, filename: str):
    kinds = ("commands", "agents", "hooks", "mcp", "lsp")
    mixed = _bundle(tmp_path / "mixed", ("agent", filename), kinds)
    native = _bundle(tmp_path / "native", (filename,), kinds)

    status, findings = _plugin_findings(mixed, "hermes")
    assert status == "loads"
    assert (status, findings) == _plugin_findings(native, "hermes")
    assert "HM-PLUGIN-DISABLED" not in findings
    assert {finding["outcome"] for finding in findings.values()} == {"untested"}


@pytest.mark.parametrize(
    "manifest",
    [
        "name: [\n",
        "- not a mapping\n",
        "42",
        "!!str n",
        "name: first\nname: second\n",
        "config_schema:\n  on: [\n",
        "config_schema: {on: *missing}\n",
        "%YAML 1.2\n---\nconfig_schema: [\n",
        "config_schema: {on: true}\n---\nname: other\n",
    ],
    ids=[
        "syntax-error",
        "non-mapping",
        "truthy-scalar",
        "tagged-truthy-string",
        "duplicate-name",
        "syntax-after-ambiguous-key",
        "undefined-alias-after-ambiguous-key",
        "syntax-after-directive",
        "multiple-documents",
    ],
)
def test_hermes_rejects_invalid_native_manifest_without_portable_fallback(tmp_path: Path, manifest: str):
    mixed = _bundle(tmp_path / "mixed", ("agent", "plugin.yaml"), ("commands",))
    (mixed / "plugin.yaml").write_text(manifest, encoding="utf-8")
    assert _status(mixed)["hermes"] == ("not_loaded", ["HM-PLUGIN-NATIVE-MANIFEST-INVALID"])


@pytest.mark.parametrize(
    ("manifest", "installable"),
    [
        ("", True),
        ("null\n", True),
        ("config_schema: {'n': {}, 'no': {}}\n", True),
        ("name: sample\nversion: !!str 1.0\n", True),
        ("config_schema: {!!str n: {}, 'no': {}}\n", True),
        ("[]", False),
        ("false", False),
        ("0", False),
        ('""', False),
        ('!!str ""', False),
    ],
    ids=[
        "empty-document",
        "null",
        "mapping",
        "tagged-version",
        "tagged-key",
        "empty-list",
        "false",
        "zero",
        "empty-string",
        "tagged-empty-string",
    ],
)
def test_hermes_distinguishes_runtime_defaults_from_installable_manifests(
    tmp_path: Path, manifest: str, installable: bool
):
    root = _plugin(tmp_path / "native", None, components=("commands",) if installable else ())
    (root / "plugin.yaml").write_text(manifest, encoding="utf-8")
    if installable:
        assert _status(root)["hermes"] == ("loads", ["HM-PLUGIN-COMMANDS"])
    else:
        status, findings = _plugin_findings(root, "hermes")
        assert status == "degraded"
        assert list(findings) == ["HM-PLUGIN-NATIVE-MANIFEST-INSTALL-REJECTED"]
        finding = findings["HM-PLUGIN-NATIVE-MANIFEST-INSTALL-REJECTED"]
        assert finding["outcome"] == "installation rejected"
        assert "runtime discovery" in finding["message"] and "hermes plugins install" in finding["message"]


@pytest.mark.parametrize(
    "manifest",
    [
        "%YAML 1.2\n---\nconfig_schema: {on: {}, true: {}}\n",
        "config_schema: {n: {}, no: {}}\n",
        "config_schema: {n, no}\n",
        "config_schema: {1e3: {}, 1000: {}}\n",
        "first: &item one\nsecond: &item two\nthird: *item\n",
        "n",
        "0e0",
    ],
    ids=[
        "yaml-1.2",
        "yaml-1.1-bools",
        "implicit-flow-keys",
        "numeric-keys",
        "repeated-anchor",
        "bare-n",
        "exponent-zero",
    ],
)
def test_hermes_leaves_dialect_sensitive_yaml_unchecked(tmp_path: Path, manifest: str):
    root = _bundle(tmp_path / "mixed", ("agent", "plugin.yaml"))
    (root / "plugin.yaml").write_text(manifest, encoding="utf-8")
    assert _status(root)["hermes"] == ("degraded", ["HM-PLUGIN-NATIVE-MANIFEST-UNCHECKED"])


def test_hermes_selects_plugin_yaml_before_plugin_yml(tmp_path: Path):
    root = _bundle(tmp_path / "mixed", ("agent", "plugin.yaml", "plugin.yml"), ("commands",))
    (root / "plugin.yaml").write_text("- not a mapping", encoding="utf-8")
    status, findings = _plugin_findings(root, "hermes")
    assert status == "not_loaded"
    assert "plugin.yaml" in findings["HM-PLUGIN-NATIVE-MANIFEST-INVALID"]["message"]
    (root / "plugin.yaml").unlink()
    assert _status(root)["hermes"] == ("loads", ["HM-PLUGIN-COMMANDS"])


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_hermes_leaves_external_native_manifest_unchecked(tmp_path: Path, link: str):
    root = _bundle(tmp_path / "mixed", ("agent", "plugin.yml"))
    outside = tmp_path / "outside.yaml"
    outside.write_text("name: outside\n", encoding="utf-8")
    native = root / "plugin.yaml"
    try:
        if link == "symlink":
            native.symlink_to(outside)
        else:
            native.hardlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Filesystem links unavailable ({exc})")
    expected = ("degraded", ["HM-PLUGIN-NATIVE-MANIFEST-UNCHECKED"])
    assert _status(root)["hermes"] == expected
    outside.write_text("name: [broken\n", encoding="utf-8")
    assert _status(root)["hermes"] == expected


def test_hermes_reports_native_manifest_over_read_limit_as_unchecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from skillevaluator.harness import plugin

    mixed = _bundle(tmp_path / "mixed", ("agent", "plugin.yaml"), ("commands",))
    monkeypatch.setattr(plugin, "PLUGIN_CONFIG_MAX_BYTES", 8)
    status, findings = _plugin_findings(mixed, "hermes")

    assert status == "degraded"
    assert "HM-PLUGIN-NATIVE-MANIFEST-UNCHECKED" in findings
    assert "HM-PLUGIN-DISABLED" not in findings
    assert findings["HM-PLUGIN-COMMANDS"]["outcome"] == "untested"


def test_copilot_lsp_note_says_the_file_is_not_a_documented_place(tmp_path: Path):
    root = _bundle(tmp_path / "c", (".claude-plugin/plugin.json",), ("lsp",))
    status, findings = _plugin_findings(root, "copilot-cli")
    finding = findings["CP-PLUGIN-LSP"]
    assert status == "loads"
    assert (finding["effect"], finding["outcome"], finding["confidence"]) == ("advisory", "untested", "medium")
    assert ".lsp.json" in finding["message"] and "when tested" not in finding["message"]
    # The file stays where Claude Code reads it; Copilot's own config is added next to it.
    assert finding["fix"].startswith("Keep .lsp.json") and "plugin reference" in finding["fix"]
    refused = _bundle(tmp_path / "x", (".codex-plugin/plugin.json",), ("lsp",))
    assert "CP-PLUGIN-LSP" not in _plugin_findings(refused, "copilot-cli")[1]


def test_plugin_rule_confidence_labels():
    labels = {r["id"]: r["confidence"] for p in load_profiles() for r in p["plugin"]["rules"]}
    medium = {
        "CX-PLUGIN-NAMESPACE",
        "CX-PLUGIN-COMMANDS",
        "CP-PLUGIN-MCP-NAMES",
        "CP-PLUGIN-LSP",
        "HM-PLUGIN-DISABLED",
        "HM-PLUGIN-AGENTS",
        "HM-PLUGIN-MCP",
        "OW-PLUGIN-COMMANDS",
    }
    high = {
        "CX-PLUGIN-FORMAT",
        "CX-PLUGIN-SKILL-CAP",
        "CX-PLUGIN-AGENT-HOOKS",
        "CP-PLUGIN-FORMAT",
        "CP-PLUGIN-AGENTV1",
        "HM-PLUGIN-FORMAT",
        "HM-PLUGIN-COMMANDS",
        "HM-PLUGIN-HOOKS",
        "OC-PLUGIN-FORMAT",
    }
    assert {rule_id: labels[rule_id] for rule_id in medium} == dict.fromkeys(medium, "medium")
    assert {rule_id: labels[rule_id] for rule_id in high} == dict.fromkeys(high, "high")


def test_unverified_component_note_reaches_the_panel_and_the_json(tmp_path: Path):
    root = _bundle(tmp_path / "p", (".claude-plugin/plugin.json",), ("lsp",))
    out = tmp_path / "h.json"
    args = ["harness-check", str(root), "-v", "--harness", "codex", "--json", str(out)]
    result = CliRunner().invoke(cli, args, env={"COLUMNS": "120"})
    assert result.exit_code == 0, result.output
    printed = " ".join(result.output.split())
    assert "not tested on this harness" in printed and "when tested" not in printed
    block = json.loads(out.read_text(encoding="utf-8"))["harness_compatibility"]
    row = _plugin_rows(block)[0]
    finding = next(f for f in row["findings"] if f["id"] == "CX-PLUGIN-LSP")
    assert row["status"] == "loads"
    assert (finding["effect"], finding["outcome"]) == ("advisory", "untested") and finding["fix"]


def _profile_copy(harness: str = "claude-code") -> dict:
    return copy.deepcopy(next(p for p in load_profiles() if p["harness"] == harness))


def test_profile_that_names_an_unknown_fact_or_outcome_is_a_clear_error(tmp_path: Path):
    facts = plugin_facts(_plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "mcp")))
    newer_fact, newer_outcome = _profile_copy(), _profile_copy()
    newer_fact["plugin"]["rules"].append(
        {"id": "CC-PLUGIN-NEW", "when": "not_a_fact", "effect": "advisory", "message": "m"}
    )
    newer_outcome["plugin"]["components"]["mcp"] = "not_an_outcome"
    with pytest.raises(ValueError, match="CC-PLUGIN-NEW reads the fact 'not_a_fact'"):
        evaluate_plugin(newer_fact, facts)
    with pytest.raises(ValueError, match="unknown plugin component outcome 'not_an_outcome'"):
        evaluate_plugin(newer_outcome, facts)
    # A skill rule gets the same error as a plugin rule.
    skill = _quoted_skill(tmp_path)
    newer_fact["rules"].append({"id": "CC-NEW", "when": "not_a_fact", "effect": "advisory", "message": "m"})
    with pytest.raises(ProfileError, match="claude-code profile: rule CC-NEW reads the fact 'not_a_fact'"):
        evaluate_profile(newer_fact, facts_for([skill], [newer_fact])[skill])


@pytest.mark.parametrize("outcome", ["not_an_outcome", ["delivered"]])
def test_invalid_profile_outcome_is_reported_even_if_plugin_is_not_loaded(tmp_path: Path, outcome):
    facts = plugin_facts(_plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=()))
    profile = _profile_copy()
    assert evaluate_plugin(profile, facts).status == "not_loaded"
    profile["plugin"]["components"]["mcp"] = outcome
    with pytest.raises(ValueError, match="unknown plugin component outcome"):
        evaluate_plugin(profile, facts)


def test_profile_component_map_must_be_a_mapping(tmp_path: Path):
    facts = plugin_facts(_plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=()))
    profile = _profile_copy()
    profile["plugin"]["components"] = ["delivered"]
    with pytest.raises(ValueError, match="plugin components must be a mapping"):
        evaluate_plugin(profile, facts)


def test_plugin_only_profile_can_report_an_untested_component(tmp_path: Path):
    facts = plugin_facts(_plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("mcp",)))
    profile = _profile_copy()
    profile["rules"] = []
    profile["plugin"]["components"]["mcp"] = "untested"
    result = evaluate_plugin(profile, facts)
    assert result.status == "loads"
    assert any(finding["outcome"] == "untested" for finding in result.findings)


def test_incompatible_profile_comparison_names_the_rule(tmp_path: Path):
    facts = plugin_facts(_plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("mcp",)))
    profile = _profile_copy()
    profile["plugin"]["rules"].append(
        {"id": "CC-PLUGIN-NEW", "when": "components.not_a_kind > 0", "effect": "advisory", "message": "m"}
    )
    with pytest.raises(ValueError, match="cannot evaluate rule CC-PLUGIN-NEW"):
        evaluate_plugin(profile, facts)
    skill = _quoted_skill(tmp_path)
    profile["rules"].append({"id": "CC-NEW", "when": "skill_name > 3", "effect": "advisory", "message": "m"})
    with pytest.raises(ProfileError, match="claude-code profile: cannot evaluate rule CC-NEW: "):
        evaluate_profile(profile, facts_for([skill], [profile])[skill])


def test_harness_check_reports_a_profile_it_cannot_read_as_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "mcp"))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    source = Path(evaluate_plugin.__code__.co_filename).parent / "profiles" / "claude-code.yaml"
    text = source.read_text(encoding="utf-8").replace("mcp: deferred", "mcp: not_an_outcome")
    (profiles / "claude-code.yaml").write_text(text, encoding="utf-8")
    args = ["harness-check", str(root), "--harness", "claude-code", "--harness-profiles", str(profiles)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2 and "unknown plugin component outcome" in result.output

    # A profile problem that shows only while a target is evaluated is reported the same way, before any panel.
    def late(*_args, **_kwargs):
        raise ProfileError("fixture profile: cannot evaluate rule FX-DESC: late")

    monkeypatch.setattr("skillevaluator.harness.report.evaluate_target", late)
    folder = _profiles(tmp_path / "late", _PROFILE)
    result = CliRunner().invoke(cli, ["harness-check", str(_quoted_skill(tmp_path)), "--harness-profiles", str(folder)])
    assert result.exit_code == 2 and len(result.output.splitlines()) == 4, result.output
    assert "Invalid value for --harness-profiles: fixture profile: cannot evaluate rule FX-DESC: late" in result.output


_PROFILE = """\
harness: fixture
verified: {version: 1.0.0, date: 2026-01-01}
roots: {project: [.agents/skills], user: [~/.agents/skills]}
listing: {cut: 1024}
rules:
  - {id: FX-DESC, when: description_missing, effect: not_loaded, message: A description is required.}
  - {id: FX-LONG, when: "description_codepoints > 1024", effect: degraded, message: The description is cut.}
plugin:
  rules:
    - {id: FX-PLUGIN-FORMAT, when: not fmt_claude, effect: not_loaded, message: A Claude manifest is required.}
  components: {skills: listed, commands: not_observed}
"""
# Case -> (profile text, or None for a folder with no profile files; the start of the error message).
_USAGE_ERRORS = {
    "malformed-yaml": ("harness: fixture\nrules: [\n  - {id: FX-DESC\n", "fixture.yaml: cannot read the file (line 3"),
    "empty-file": ("", "fixture.yaml: the profile is empty"),
    "list": ("- harness: fixture\n- rules: []\n", "fixture.yaml: the profile must be a mapping"),
    "no-harness": (_PROFILE.replace("harness: fixture\n", ""), "fixture.yaml: the profile has no harness name"),
    "no-effect": (
        _PROFILE.replace("effect: not_loaded, message: A description", "message: A description"),
        "fixture.yaml: rule FX-DESC has no text for 'effect'",
    ),
    "unknown-component-outcome": (
        _PROFILE.replace("commands: not_observed", "commands: not_an_outcome"),
        "fixture.yaml: unknown plugin component outcome 'not_an_outcome'",
    ),
    "skill-rule-fact": (
        _PROFILE.replace("when: description_missing", "when: no_such_fact"),
        "fixture.yaml: rule FX-DESC reads the fact 'no_such_fact', which this version does not provide",
    ),
    "plugin-rule-fact": (
        _PROFILE.replace("when: not fmt_claude", "when: not no_such_fact"),
        "fixture.yaml: rule FX-PLUGIN-FORMAT reads the fact 'no_such_fact', which this version does not provide",
    ),
    "skill-rule-unlike-values": (
        _PROFILE.replace("when: description_missing", 'when: "skill_name > 3"'),
        "fixture.yaml: cannot evaluate rule FX-DESC: '>' not supported between instances of 'str' and 'int'",
    ),
    "plugin-rule-unlike-values": (
        _PROFILE.replace("when: not fmt_claude", 'when: "plugin_name > 3"'),
        "fixture.yaml: cannot evaluate rule FX-PLUGIN-FORMAT: '>' not supported between instances of 'str' and 'int'",
    ),
    "roots-not-a-list": (
        _PROFILE.replace("project: [.agents/skills]", "project: 3"),
        "fixture.yaml: roots.project must be a list of text",
    ),
    "listing-not-a-number": (
        _PROFILE.replace("cut: 1024", "cut: abc"),
        "fixture.yaml: listing.cut must be a whole number, not 'abc'",
    ),
    "empty-folder": (None, "No harness profiles (*.yaml) found in "),
}


def _profiles(root: Path, text: str | None) -> Path:
    folder = root / "profiles"
    folder.mkdir(parents=True)
    if text is not None:
        # Latin-1 writes ASCII as UTF-8 does, and turns any other character into a byte that is not UTF-8.
        (folder / "fixture.yaml").write_text(text, encoding="latin-1")
    return folder


def _targets(root: Path) -> dict[str, Path]:
    """One target of each kind the two commands take."""
    skill, plugin = _quoted_skill(root), _plugin(root / "plugins" / "p", ".claude-plugin/plugin.json")
    return {
        "skill": skill,
        "skill-file": skill / "SKILL.md",
        "skills-folder": skill.parent,
        "plugin": plugin,
        "plugin-manifest": plugin / ".claude-plugin" / "plugin.json",
        "plugins-folder": plugin.parent,
    }


@pytest.mark.parametrize(
    "target", ["skill", "skill-file", "skills-folder", "plugin", "plugin-manifest", "plugins-folder"]
)
@pytest.mark.parametrize("case", [*_USAGE_ERRORS, "unknown-harness-name"])
def test_a_profile_the_code_cannot_read_is_a_usage_error_before_anything_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, target: str
):
    text, message = _USAGE_ERRORS.get(case, (_PROFILE, "Unknown harness: nope. Supported: fixture"))
    profiles, path = _profiles(tmp_path, text), str(_targets(tmp_path)[target])
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    # No output option: validate would write to ``reports/`` in the working folder.
    commands = [
        ["harness-check", path],
        ["validate", path, "--tiers", "1", "--checks", "schema,harness"],
        ["validate", path, "--tiers", "1", "--checks", "schema", "--skip", "harness"],
    ]
    option, selections = "--harness", [["--harness", "nope"]]
    if case in _USAGE_ERRORS:
        option, selections = "--harness-profiles", [[], ["--harness", "fixture"]]

    for argv in commands:
        for selection in selections:
            result = CliRunner().invoke(cli, [*argv, "--harness-profiles", str(profiles), *selection])

            lines = result.output.splitlines()
            assert result.exit_code == 2, result.output
            # The usage lines, then the one error line: no panel, no progress line and no traceback.
            assert len(lines) == 4 and lines[0].startswith("Usage: "), result.output
            assert lines[3].startswith(f"Error: Invalid value for {option}: {message}"), result.output
            assert list(work.iterdir()) == []


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("display_name: Fixture", "display_name: Fixturé", "cannot read the file ('utf-8' codec"),
        ("harness: fixture", "harness: ''", "the profile has no harness name"),
        ("harness: fixture", "harness: [fixture]", "the profile has no harness name"),
        ("rules:\n", "rules: {a: b}\nold_rules:\n", "rules must be a list"),
        ("rules:\n", "rules:\nold_rules:\n", "rules must be a list"),
        ("  - {id: FX-DESC,", "  - FX-DESC\n  - {id: FX-NEXT,", "rules entry 1 must be a mapping with a text id"),
        ("{id: FX-LONG, ", "{", "rules entry 2 must be a mapping with a text id"),
        ("{id: FX-LONG, ", "{id: 7, ", "rules entry 2 must be a mapping with a text id"),
        ("when: description_missing, ", "", "rule FX-DESC has no text for 'when'"),
        ("message: A description is required.", "fix: Add one.", "rule FX-DESC has no text for 'message'"),
        # A list or a mapping is not text. Read as text, this list would be a rule that fires on every skill.
        ("when: description_missing", "when: [description_missing]", "rule FX-DESC has no text for 'when'"),
        ("message: A description is required.", "message: {skill_name}", "rule FX-DESC has no text for 'message'"),
        ("effect: degraded", "effect: catastrophic", "rule FX-LONG has the unknown effect 'catastrophic'"),
        ("effect: degraded", "effect: [degraded]", "rule FX-LONG has no text for 'effect'"),
        ("when: description_missing", 'when: "description_missing and"', "cannot read: 'description_missing and'"),
        ("when: description_missing", 'when: "len(skill_name) > 3"', "rule FX-DESC has a when expression"),
        ("when: description_missing", "when: \"skill_name == 'a' or no_such_fact\"", "reads the fact 'no_such_fact'"),
        ("when: description_missing", 'when: "skill_md_bytes > None > no_such_fact"', "reads the fact 'no_such_fact'"),
        # A rule that would fail only on some targets is found without one: every operand is evaluated.
        ("when: description_missing", 'when: "description_missing or skill_name > 3"', "cannot evaluate rule FX-DESC"),
        ("when: description_missing", 'when: "description_text.first"', "a str value has no attribute 'first'"),
        ("when: description_missing", "when: \"'a' in skill_md_bytes\"", "cannot evaluate rule FX-DESC"),
        ("when: not fmt_claude", 'when: "components.not_a_kind > 0"', "cannot evaluate rule FX-PLUGIN-FORMAT"),
        ("when: not fmt_claude", 'when: "fmt_claude and plugin_name.first"', "cannot evaluate rule FX-PLUGIN-FORMAT"),
        # A fact with no value on some targets is checked with a value of the kind it has on the others.
        ("when: description_missing", 'when: "install_root > 3"', "cannot evaluate rule FX-DESC: '>' not supported"),
        ("when: description_missing", "when: \"trigger_end > 'a'\"", "cannot evaluate rule FX-DESC: '>' not supported"),
        ("when: not fmt_claude", 'when: "manifest_format > 3"', "cannot evaluate rule FX-PLUGIN-FORMAT: '>' not"),
        ("when: not fmt_claude", 'when: "skill_namespace > 3"', "cannot evaluate rule FX-PLUGIN-FORMAT: '>' not"),
        # Every link of a chained comparison is checked, also after one that does not hold.
        ("when: description_missing", "when: \"skill_md_bytes > 9 > 'a'\"", "cannot evaluate rule FX-DESC: '>' not"),
        ("listing: {cut: 1024}", "listing: {text_fact: no_such_fact}", "listing.text_fact is 'no_such_fact'"),
        ("listing: {cut: 1024}", "listing: {text_fact: }", "listing.text_fact is None"),
        ("listing: {cut: 1024}", "listing: {size_fact: census_sise}", "listing.size_fact is 'census_sise'"),
        ("listing: {cut: 1024}", "listing: {text_fact: catalog_size}", "is 'catalog_size', not a text fact"),
        ("listing: {cut: 1024}", "listing: {size_fact: description_text}", "is 'description_text', not a number fact"),
        ("listing: {cut: 1024}", "listing: {chars_fact: skill_name}", "is 'skill_name', not a number fact"),
        (
            "listing: {cut: 1024}",
            "listing: {dropped_when: [pi_not_loaded]}",
            "listing.dropped_when is ['pi_not_loaded']",
        ),
        ("listing: {cut: 1024}", "listing: [cut]", "listing must be a mapping"),
        ("listing: {cut: 1024}", "listing: {cut: 10.5}", "listing.cut must be a whole number, not 10.5"),
        ("listing: {cut: 1024}", "listing: {drop_over_utf16: true}", "listing.drop_over_utf16 must be a whole number"),
        ("listing: {cut: 1024}", "listing: {budget: 8000}", "listing.budget must be a mapping"),
        (
            "listing: {cut: 1024}",
            "listing: {budget: {desc_chars: many}}",
            "listing.budget.desc_chars must be a whole number",
        ),
        ("listing: {cut: 1024}", "listing: {budget: {chars_per_context_token: '4%'}}", "must be a number, not '4%'"),
        ("listing: {cut: 1024}", "listing: {budget: {chars_per_context_token: .nan}}", "must be a number, not nan"),
        ("listing: {cut: 1024}", "listing: {budget: {chars_per_context_token: .inf}}", "must be a number, not inf"),
        ("listing: {cut: 1024}", "listing: {cut: 10000000000000000}", "listing.cut must be a whole number, not 1000"),
        (
            "listing: {cut: 1024}",
            "config_defaults: {custom_provider_context_tokens: abc}",
            "config_defaults.custom_provider_context_tokens must be a whole number, not 'abc'",
        ),
        ("roots: {project: [.agents/skills], user: [~/.agents/skills]}", "roots: [.agents/skills]", "roots must be"),
        ("project: [.agents/skills]", "project: .agents/skills", "roots.project must be a list of text"),
        ("user: [~/.agents/skills]", "user: [[~/.agents/skills]]", "roots.user must be a list of text"),
        ("verified: {version: 1.0.0, date: 2026-01-01}", "verified: 1.0.0", "verified must be a mapping"),
        ("plugin:\n", "plugin: [rules]\nold_plugin:\n", "plugin must be a mapping"),
        ("components: {skills: listed, commands: not_observed}", "components: [skills]", "plugin components must be"),
        ("commands: not_observed", "commands: [not_observed]", "component outcome ['not_observed']"),
        ("  rules:\n", "  rules: FX-PLUGIN-FORMAT\n  old_rules:\n", "plugin rules must be a list"),
        ("{id: FX-PLUGIN-FORMAT, ", "{", "plugin rules entry 1 must be a mapping with a text id"),
        ("effect: not_loaded, message: A Claude", "effect: fatal, message: A Claude", "unknown effect 'fatal'"),
        ("when: not fmt_claude", 'when: "components.skills > 0 and not skill_name"', "reads the fact 'skill_name'"),
    ],
)
def test_load_profiles_refuses_a_profile_the_code_cannot_read(tmp_path: Path, old: str, new: str, message: str):
    text = "display_name: Fixture\n" + _PROFILE
    assert text.count(old) >= 1

    with pytest.raises(ValueError) as caught:
        load_profiles("all", _profiles(tmp_path, text.replace(old, new, 1)))

    assert type(caught.value) is ProfileError
    assert str(caught.value).startswith("fixture.yaml: ") and message in str(caught.value)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("", ""),
        ("when: description_missing", "when: always"),
        ("when: description_missing", "when: true"),
        ("when: description_missing", 'when: "install_root not in roots"'),
        ("when: description_missing", 'when: "install_root in roots.project or install_root in roots.user"'),
        # A fact with no value on some targets: an ordering or a membership test with it does not hold there.
        ("when: description_missing", "when: \"'.claude' in install_root and trigger_end > 3\""),
        ("when: description_missing", 'when: "3 < trigger_end or not 60 >= trigger_end"'),
        ("when: not fmt_claude", "when: \"'x' in skill_namespace or 'claude' not in manifest_format\""),
        ("when: description_missing", 'when: "context_tokens > 0 and not custom_provider"'),
        ("when: description_missing", 'when: "explicit_invocation or headless or native_root or plugin_skill"'),
        ("when: description_missing", "when: \"harness_version != ''\""),
        ("when: description_missing", 'when: "catalog_desc_chars > list_budget_chars"'),
        ("when: description_missing", "when: \"user_copy and user_copy_paths != ''\""),
        ("when: description_missing", 'when: "not plugin_skill and user_copies"'),
        ("when: not fmt_claude", "when: \"always and components.skills > 0 and plugin_name != ''\""),
        ("when: not fmt_claude", "when: \"manifest_format in ['claude', 'codex'] and skill_namespace != 'p'\""),
        ("project: [.agents/skills], user: [~/.agents/skills]", "user: [], project_requires_trust: true"),
        ("listing: {cut: 1024}", "listing:"),
        (
            "listing: {cut: 1024}",
            "listing: {dropped_when: pi_not_loaded, size_fact: census_size, chars_fact: census_desc_chars}",
        ),
        ("listing: {cut: 1024}", "listing: {size_fact: trigger_end, chars_fact: trigger_end}"),
        (
            "listing: {cut: 1024}",
            "listing: {text_fact: claude_listing_text, name_only_over: 900, drop_over_utf16: 2048}",
        ),
        (
            "listing: {cut: 1024}",
            "listing: {budget: {skills: 150, desc_chars: 18000, cut: 220, chars_per_context_token: 0.04}}\n"
            "config_defaults: {custom_provider_context_tokens: 128000}",
        ),
        (_PROFILE, "harness: fixture\nplugin:\n"),
    ],
)
def test_a_profile_that_loads_can_be_evaluated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str):
    """A profile that loads runs on every kind of target: real targets give its rules what it was checked with."""
    assert old in _PROFILE
    targets, folder = _targets(tmp_path), _profiles(tmp_path, _PROFILE.replace(old, new, 1))
    skill, plugin = targets["skill"], targets["plugin"]

    (profile,) = load_profiles("fixture", folder)

    for config in (None, {"context_tokens": 200000, "custom_provider": True, "harness_versions": {"fixture": "2"}}):
        facts, parent = facts_for([skill], [profile])[skill], plugin_facts(plugin, harness="fixture")
        # The same skill and plugin again with no value for the facts that may have none.
        for missing in ({}, {"install_root": None, "trigger_end": None, "manifest_format": None}):
            assert evaluate_profile(profile, {**facts, **missing}, config).harness == "fixture"
            assert evaluate_plugin(profile, {**parent, **missing}, config).harness == "fixture"
        assert all(evaluate_target(path, [profile], config) for path in (skill.parent, plugin.parent))
    # The check reads the facts of a target that is not there. A real skill, loose or bundled in a plugin, and a
    # real plugin give their rules the same names, with the same kinds of value.
    loose, bundled = facts_for([skill], [profile])[skill], skill_facts(plugin / "skills" / "demo")
    pairs = [(loose, _no_target_facts()), (bundled, _no_target_facts())]
    pairs += [
        (plugin_facts(plugin, harness=name), _no_target_plugin_facts(name)) for name in [*profile_names(), "fixture"]
    ]
    for real, checked in pairs:
        assert set(real) - {"user_copies"} == set(checked) and None not in checked.values()
        assert all(type(real[key]) is type(value) for key, value in checked.items() if None not in (real[key], value))
    if old:
        return
    monkeypatch.chdir(tmp_path)  # validate writes its reports to the working folder
    for path in targets.values():
        for argv in (["harness-check", str(path)], ["validate", str(path), "--tiers", "1", "--checks", "harness"]):
            result = CliRunner().invoke(cli, [*argv, "--harness-profiles", str(folder)])
            assert result.exit_code == 0 and "fixture" in result.output, result.output


def test_not_in_holds_against_a_fact_with_no_value(tmp_path: Path):
    names = {"skill_namespace": None}
    assert _Rule.evaluate("'plug' not in skill_namespace", names)
    assert _Rule.evaluate("not 'plug' in skill_namespace", names)
    assert not _Rule.evaluate("'plug' in skill_namespace", names)
    # A left side with no value still makes the test not hold, as an ordering does.
    assert not _Rule.evaluate("skill_namespace not in ['a']", names)
    assert not _Rule.evaluate("skill_namespace < 3", names)
    # A plugin rule written either way gives the same status on a plugin with no skill namespace.
    plugin, statuses = _plugin(tmp_path / "plugins" / "p", ".claude-plugin/plugin.json"), []
    for when in ("'plug' not in skill_namespace", "not 'plug' in skill_namespace"):
        folder = _profiles(tmp_path / when[:5].strip("' "), _PROFILE.replace("when: not fmt_claude", f'when: "{when}"'))
        (profile,) = load_profiles("fixture", folder)
        facts = {**plugin_facts(plugin, harness="fixture"), "skill_namespace": None}
        statuses.append(evaluate_plugin(profile, facts).status)
    assert statuses == ["not_loaded", "not_loaded"]


def test_harness_check_reports_a_listing_fact_that_has_no_value(tmp_path: Path):
    listing = "listing: {size_fact: trigger_end, chars_fact: trigger_end}"
    folder, skill = _profiles(tmp_path, _PROFILE.replace("listing: {cut: 1024}", listing)), _quoted_skill(tmp_path)
    # A description that names no trigger, so the fact has no value.
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Formats tables.\n---\nBody.\n", encoding="utf-8")
    (profile,) = load_profiles("fixture", folder)
    assert facts_for([skill], [profile])[skill]["trigger_end"] is None

    result = CliRunner().invoke(cli, ["harness-check", str(skill), "--harness-profiles", str(folder), "-v"])

    assert result.exit_code == 0, result.output
    assert "fixture" in result.output


def test_a_profile_file_that_cannot_be_opened_is_a_profile_error(tmp_path: Path):
    folder = _profiles(tmp_path, None)
    (folder / "fixture.yaml").mkdir()

    with pytest.raises(ProfileError, match=r"fixture\.yaml: cannot read the file"):
        load_profiles("all", folder)
    assert profile_names(folder) == ["fixture"]


@pytest.mark.parametrize(
    ("rel", "text", "claude_code_loads", "openclaw_installs"),
    [
        (".cursor-plugin/plugin.json", VALID, True, True),
        (".claude-plugin/plugin.json", BROKEN, False, False),
        (".codex-plugin/plugin.json", BROKEN, True, False),
        (".cursor-plugin/plugin.json", BROKEN, True, False),
        ("plugin.json", BROKEN, True, True),
        (".claude-plugin/plugin.json", '{"version": "0.1.0"}', False, True),
    ],
    ids=["cursor-valid", "claude-broken", "codex-broken", "cursor-broken", "root-broken", "claude-nameless"],
)
def test_edge_case_manifest_next_to_default_folders(
    tmp_path: Path, rel: str, text: str, claude_code_loads: bool, openclaw_installs: bool
):
    s = _status(_manifest(_plugin(tmp_path / "p", None, components=("skills", "commands", "mcp")), rel, text))
    assert (s["claude-code"][0] != "not_loaded") is claude_code_loads
    assert (s["openclaw"][0] != "not_loaded") is openclaw_installs


def test_claude_code_names_the_broken_or_nameless_manifest(tmp_path: Path):
    broken = _manifest(_plugin(tmp_path / "broken", None), ".claude-plugin/plugin.json", BROKEN)
    bare = _manifest(tmp_path / "bare", ".claude-plugin/plugin.json", BROKEN)
    nameless = _plugin(tmp_path / "nameless", ".claude-plugin/plugin.json", {"version": "0.1.0"})
    assert _status(broken)["claude-code"] == ("not_loaded", ["CC-PLUGIN-MANIFEST-INVALID"])
    assert _status(bare)["claude-code"] == ("not_loaded", ["CC-PLUGIN-MANIFEST-INVALID"])
    assert plugin_facts(nameless)["nameless_claude"] and not plugin_facts(broken)["nameless_claude"]
    s = _status(nameless)
    assert s["claude-code"] == ("not_loaded", ["CC-PLUGIN-MANIFEST-NAME"])
    assert s["copilot-cli"][0] == "loads" and s["openclaw"][0] == "loads"
    named = _status(_plugin(tmp_path / "named", ".claude-plugin/plugin.json"))["claude-code"]
    assert named[0] == "loads" and not plugin_facts(tmp_path / "named")["nameless_claude"]


@pytest.mark.parametrize(
    "text",
    [
        '{"version": "0.1.0"}',
        '{"name": "", "version": "0.1.0"}',
        '{"name": 42, "version": "0.1.0"}',
        "[]",
        '{"name": "Demo Tools"}',
        '\ufeff{"name": "Demo Tools"}',
        '{"name": "demo/tools"}',
    ],
    ids=["missing", "empty", "not-a-string", "not-an-object", "spaces", "bom-with-spaces", "slash"],
)
def test_claude_code_does_not_load_a_manifest_without_a_usable_name(tmp_path: Path, text: str):
    root = _manifest(_plugin(tmp_path / "p", None), ".claude-plugin/plugin.json", text)
    assert _status(root)["claude-code"] == ("not_loaded", ["CC-PLUGIN-MANIFEST-NAME"])
    assert plugin_facts(root)["nameless_claude"] and not plugin_facts(root)["unparsed_claude"]


def test_claude_code_loads_a_bundle_whose_only_default_content_is_mcp_or_lsp_config(tmp_path: Path):
    mcp = _plugin(tmp_path / "mcp", ".codex-plugin/plugin.json", components=("mcp",))
    servers = json.dumps({"go": {"command": "gopls", "extensionToLanguage": {".go": "go"}}})
    lsp = _manifest(_plugin(tmp_path / "lsp", ".codex-plugin/plugin.json", components=()), ".lsp.json", servers)
    apps = _manifest(_plugin(tmp_path / "apps", ".codex-plugin/plugin.json", components=()), ".app.json", "{}")
    for root in (mcp, lsp):
        status, ids = _status(root)["claude-code"]
        assert status != "not_loaded" and "CC-PLUGIN-EMPTY" not in ids
        facts = plugin_facts(root)
        assert facts["default_layout"] and not facts["default_dirs"]
    assert _status(apps)["claude-code"] == ("not_loaded", ["CC-PLUGIN-EMPTY"])
    assert not plugin_facts(apps)["default_layout"]
    folders = plugin_facts(_plugin(tmp_path / "folders", ".codex-plugin/plugin.json"))
    assert folders["default_layout"] and folders["default_dirs"]


def test_openclaw_installs_a_default_layout_without_a_manifest_it_reads(tmp_path: Path):
    with_skills = _manifest(_plugin(tmp_path / "skills", None), "plugin.yaml", "name: demo\n")
    bare = _manifest(tmp_path / "bare", "plugin.yaml", "name: demo\n")
    status, ids = _status(with_skills)["openclaw"]
    assert status != "not_loaded" and "OW-PLUGIN-FORMAT" not in ids
    assert _status(bare)["openclaw"] == ("not_loaded", ["OW-PLUGIN-FORMAT"])


@pytest.mark.parametrize(
    "rel", [".claude-plugin/plugin.json", ".codex-plugin/plugin.json", ".cursor-plugin/plugin.json"]
)
def test_openclaw_names_the_broken_manifest_with_or_without_default_folders(tmp_path: Path, rel: str):
    with_folders = _manifest(_plugin(tmp_path / "folders", None), rel, BROKEN)
    bare = _manifest(tmp_path / "bare", rel, BROKEN)
    assert _status(with_folders)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])
    assert _status(bare)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])


def test_format_acceptance_rules_carry_medium_confidence():
    labels = {r["id"]: r["confidence"] for p in load_profiles() for r in p["plugin"]["rules"]}
    medium = {
        "CC-PLUGIN-EMPTY",
        "CC-PLUGIN-MANIFEST-INVALID",
        "CC-PLUGIN-MANIFEST-NAME",
        "CC-PLUGIN-MCP-MANIFEST",
        "OW-PLUGIN-FORMAT",
        "OW-PLUGIN-MANIFEST-INVALID",
    }
    assert {rule_id: labels[rule_id] for rule_id in medium} == dict.fromkeys(medium, "medium")


@pytest.mark.parametrize(
    "rel",
    [
        ".codex-plugin/plugin.json",
        ".cursor-plugin/plugin.json",
        ".github/plugin/plugin.json",
        ".plugin/plugin.json",
        "plugin.json",
    ],
)
@pytest.mark.parametrize("text", ['{"version": "0.1.0"}', "[]"], ids=["no-name", "not-an-object"])
def test_only_the_claude_manifest_can_be_nameless_for_claude_code(tmp_path: Path, rel: str, text: str):
    root = _manifest(_plugin(tmp_path / "p", None), rel, text)
    assert not plugin_facts(root)["nameless_claude"]
    assert _status(root)["claude-code"][0] == "loads"


def test_openclaw_default_layout_counts_a_root_mcp_or_lsp_file(tmp_path: Path):
    mcp = _manifest(
        _manifest(tmp_path / "mcp", "plugin.yaml", "name: demo\n"),
        ".mcp.json",
        '{"mcpServers": {"a": {"command": "x"}}}',
    )
    lsp = _manifest(
        _manifest(tmp_path / "lsp", "plugin.yaml", "name: demo\n"), ".lsp.json", '{"go": {"command": "gopls"}}'
    )
    for root in (mcp, lsp):
        status, ids = _status(root)["openclaw"]
        assert status != "not_loaded" and "OW-PLUGIN-FORMAT" not in ids


@pytest.mark.parametrize("valid", [".codex-plugin/plugin.json", ".cursor-plugin/plugin.json"])
def test_openclaw_reads_the_valid_manifest_it_prefers_over_a_broken_claude_one(tmp_path: Path, valid: str):
    # OpenClaw picks .codex-plugin, then .cursor-plugin, before .claude-plugin.
    root = _manifest(_plugin(tmp_path / "p", valid), ".claude-plugin/plugin.json", BROKEN)
    status, ids = _status(root)["openclaw"]
    assert status == "loads" and "OW-PLUGIN-MANIFEST-INVALID" not in ids


@pytest.mark.parametrize(
    ("preferred", "fallback"),
    [
        (".codex-plugin/plugin.json", ".claude-plugin/plugin.json"),
        (".codex-plugin/plugin.json", ".cursor-plugin/plugin.json"),
        (".cursor-plugin/plugin.json", ".claude-plugin/plugin.json"),
        (".claude-plugin/plugin.json", "plugin.json"),
    ],
)
@pytest.mark.parametrize("invalid", [BROKEN, "[]"], ids=["corrupt", "non-object"])
def test_openclaw_does_not_fall_back_after_selecting_a_bundle_manifest(
    tmp_path: Path, preferred: str, fallback: str, invalid: str
):
    root = _plugin(tmp_path / "p", fallback, {"name": "fallback", "$schema": AGENT_V1})
    _manifest(root, preferred, invalid)
    result = _openclaw(root)
    assert result.status == "not_loaded"
    assert [finding["id"] for finding in result.findings] == ["OW-PLUGIN-MANIFEST-INVALID"]
    assert preferred in result.findings[0]["message"]


@pytest.mark.parametrize("content", ['{"name": "demo",}', "// comment\n{name: 'demo',}"])
def test_openclaw_accepts_json5_in_the_selected_manifest(tmp_path: Path, content: str):
    root = _manifest(_plugin(tmp_path / "p", None), ".claude-plugin/plugin.json", BROKEN)
    _manifest(root, ".codex-plugin/plugin.json", content)
    assert _status(root)["openclaw"] == ("loads", [])
    assert not plugin_facts(root)["fmt_codex"]


@pytest.mark.parametrize("link", ["hard", "symlink", "directory-symlink", "escaping-symlink"])
def test_openclaw_rejects_a_linked_preferred_manifest(tmp_path: Path, link: str):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json").resolve()
    manifest = root / ".codex-plugin/plugin.json"
    target = root / "dist/plugin.json" if link != "escaping-symlink" else tmp_path / "outside.json"
    _manifest(target.parent, target.name, '{"name": "linked-manifest"}')
    try:
        if link == "directory-symlink":
            manifest.parent.symlink_to(target.parent, target_is_directory=True)
        else:
            manifest.parent.mkdir()
            if link == "hard":
                manifest.hardlink_to(target)
            else:
                manifest.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Filesystem links unavailable ({exc})")

    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])
    if link == "escaping-symlink":
        assert plugin_facts(root)["plugin_name"] == "demo"


@pytest.mark.parametrize("key", [r"\u0030", r"na\u006de"])
def test_openclaw_leaves_escaped_bare_json5_keys_unchecked(tmp_path: Path, key: str):
    root = _manifest(_plugin(tmp_path / "p", None), ".codex-plugin/plugin.json", f"{{{key}: 'demo'}}")
    assert _status(root)["openclaw"] == ("degraded", ["OW-PLUGIN-MANIFEST-UNCHECKED"])


def test_openclaw_checks_json5_with_escapes_in_quoted_keys_and_comments(tmp_path: Path):
    content = r"""/* \u0030 */ {"\u0030": "demo", name: 'demo',}"""

    root = _manifest(_plugin(tmp_path / "p", None), ".codex-plugin/plugin.json", content)
    assert _status(root)["openclaw"] == ("loads", [])


def test_openclaw_commands_follow_the_selected_json5_codex_manifest(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "commands"))
    _manifest(root, ".codex-plugin/plugin.json", "{name: 'codex',}")
    assert _status(root)["openclaw"] == ("degraded", ["OW-PLUGIN-COMMANDS"])


def test_openclaw_native_package_gets_no_bundle_command_verdict(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=("skills", "commands"))
    _manifest(root, "package.json", '{"openclaw":{"extensions":["./index.js"]}}')
    _manifest(root, "openclaw.plugin.json", '{"id":"demo"}')
    assert _status(root)["openclaw"] == ("degraded", ["OW-PLUGIN-NATIVE-UNCHECKED"])


def test_openclaw_selected_manifest_respects_the_loader_byte_limit(tmp_path: Path):
    relative_path = ".codex-plugin/plugin.json"
    root = _manifest(_plugin(tmp_path / "p", None), relative_path, VALID.ljust(PLUGIN_CONFIG_MAX_BYTES))
    assert _status(root)["openclaw"] == ("loads", [])
    _manifest(root, relative_path, VALID.ljust(PLUGIN_CONFIG_MAX_BYTES + 1))
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])
    assert _status(root)["codex"][0] == "loads"


def test_openclaw_reports_a_selected_nonregular_manifest(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    (root / ".codex-plugin/plugin.json").mkdir(parents=True)
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])


@pytest.mark.parametrize("rel", [".codex-plugin/plugin.json", "plugin.json"])
def test_openclaw_reports_a_manifest_that_reaches_the_local_nesting_limit(
    tmp_path: Path, rel: str, monkeypatch: pytest.MonkeyPatch
):
    manifest = json.dumps({"name": "demo", "$schema": AGENT_V1})
    json_loads = json.loads

    def loads(source, **kwargs):
        # CPython versions differ in where their JSON decoder reaches a nesting limit.
        if source == manifest:
            raise RecursionError("OpenClaw manifest decoder reached its nesting limit")
        return json_loads(source, **kwargs)

    monkeypatch.setattr(json, "loads", loads)
    root = _manifest(tmp_path / "p", rel, manifest)
    result = _openclaw(root)
    assert result.status == "degraded"
    assert [finding["id"] for finding in result.findings] == ["OW-PLUGIN-MANIFEST-UNCHECKED"]
    assert rel in result.findings[0]["message"]


def test_openclaw_portable_manifest_over_the_byte_limit_leaves_default_discovery_available(tmp_path: Path):
    portable = json.dumps({"$schema": AGENT_V1})
    root = _manifest(_plugin(tmp_path / "p", None), "plugin.json", portable.ljust(PLUGIN_CONFIG_MAX_BYTES))
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-NAME"])
    _manifest(root, "plugin.json", portable.ljust(PLUGIN_CONFIG_MAX_BYTES + 1))
    assert _status(root)["openclaw"] == ("loads", [])
    assert plugin_facts(root)["fmt_agent_v1"]


@pytest.mark.parametrize("link", ["hard", "symlink"])
def test_openclaw_applies_link_policy_to_a_portable_manifest(tmp_path: Path, link: str):
    root = _plugin(tmp_path / "p", None)
    target = tmp_path / "portable.json"
    target.write_text(json.dumps({"$schema": AGENT_V1, "name": "portable"}), encoding="utf-8")
    manifest = root / "plugin.json"
    try:
        if link == "hard":
            manifest.hardlink_to(target)
        else:
            manifest.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Filesystem links unavailable ({exc})")

    if link == "hard":
        assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])
    else:
        assert not plugin_facts(root)["openclaw_agent_manifest"]
        assert _status(root)["openclaw"] == ("loads", [])


def test_openclaw_portable_manifest_needs_strict_json(tmp_path: Path):
    portable = '{"$schema":"' + AGENT_V1 + '","name":"demo","description":NaN}'
    root = _manifest(_plugin(tmp_path / "p", None, components=()), "plugin.json", portable)
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-FORMAT"])


@pytest.mark.parametrize(
    ("path", "loads"),
    [("hooks/readme.txt", False), ("hooks/hooks.json", True), ("settings.json", True)],
)
def test_openclaw_default_markers_match_bundle_discovery(tmp_path: Path, path: str, loads: bool):
    root = _manifest(_plugin(tmp_path / "p", None, components=()), "plugin.yaml", "name: demo\n")
    _manifest(root, path, "{}")
    status, ids = _status(root)["openclaw"]
    assert status == ("loads" if loads else "not_loaded")
    assert ("OW-PLUGIN-FORMAT" in ids) is not loads
    if path == "settings.json":
        assert "OW-PLUGIN-NO-COMPONENTS" not in ids


@pytest.mark.parametrize("entry", ["index.ts", "index.js", "index.mjs", "index.cjs"])
def test_openclaw_default_entry_suppresses_bundle_markers(tmp_path: Path, entry: str):
    root = _plugin(tmp_path / "p", ".github/plugin/plugin.json")
    _manifest(root, "settings.json", "{}")
    _manifest(root, entry, "// Benign entrypoint")
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-NATIVE-MANIFEST-MISSING"])


@pytest.mark.parametrize(
    ("client_manifest", "native_manifest", "portable_manifest", "expected"),
    [
        (False, False, False, ("not_loaded", ["OW-PLUGIN-NATIVE-MANIFEST-MISSING"])),
        (True, False, False, ("degraded", ["OW-PLUGIN-COMMANDS"])),
        (False, False, True, ("degraded", ["OW-PLUGIN-COMMANDS"])),
        (True, True, False, ("degraded", ["OW-PLUGIN-COMMANDS"])),
        (False, True, True, ("degraded", ["OW-PLUGIN-NATIVE-UNCHECKED"])),
    ],
)
def test_openclaw_manifest_precedence_with_native_entry(
    tmp_path: Path, client_manifest: bool, native_manifest: bool, portable_manifest: bool, expected
):
    root = _plugin(tmp_path / "p", ".github/plugin/plugin.json", components=("skills", "commands"))
    _manifest(root, "index.js", "module.exports = function register() {};")
    if client_manifest:
        _manifest(root, ".codex-plugin/plugin.json", VALID)
    if native_manifest:
        _manifest(root, "openclaw.plugin.json", '{"id":"demo","configSchema":{"type":"object"}}')
    if portable_manifest:
        _manifest(root, "plugin.json", json.dumps({"name": "demo", "$schema": AGENT_V1}))
    assert _status(root)["openclaw"] == expected


@pytest.mark.parametrize("bundle", [VALID, BROKEN], ids=["valid-bundle", "broken-bundle"])
@pytest.mark.parametrize("harnesses", ["openclaw", "openclaw,codex"])
def test_openclaw_package_extensions_precede_client_bundles(tmp_path: Path, bundle: str, harnesses: str):
    root = _manifest(_plugin(tmp_path / "p", None), ".codex-plugin/plugin.json", bundle)
    _manifest(root, "openclaw.plugin.json", '{"id":"native-demo","configSchema":{"type":"object"}}')
    _manifest(root, "package.json", '{"openclaw":{"extensions":["./lib/start.js"]}}')
    _manifest(root, "lib/start.js", "module.exports = function register() {};")
    report = tmp_path / "report.json"
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", harnesses, "--json", str(report)])

    assert result.exit_code == 0, result.output
    rows = _plugin_rows(json.loads(report.read_text(encoding="utf-8"))["harness_compatibility"])
    rows_by_harness = {row["harness"]: row for row in rows}
    assert set(rows_by_harness) == set(harnesses.split(","))
    openclaw = rows_by_harness["openclaw"]
    assert openclaw["status"] == "degraded"
    assert {finding["id"] for finding in openclaw["findings"]} == {
        "PLUGIN-FORMAT-UNASSESSED",
        "OW-PLUGIN-NATIVE-UNCHECKED",
    }
    assert "package.json#openclaw.extensions" in next(
        finding["message"] for finding in openclaw["findings"] if finding["id"] == "OW-PLUGIN-NATIVE-UNCHECKED"
    )
    if "codex" in rows_by_harness:
        assert rows_by_harness["codex"]["status"] == ("loads" if bundle == VALID else "not_loaded")


@pytest.mark.parametrize(
    ("extensions", "status", "findings"),
    [
        (None, "loads", []),
        ([], "not_loaded", ["OW-PLUGIN-PACKAGE-INVALID"]),
        (["./missing.js"], "degraded", ["OW-PLUGIN-NATIVE-UNCHECKED"]),
    ],
    ids=["null-declaration", "empty-declaration", "unresolved-entry"],
)
def test_openclaw_package_declaration_controls_bundle_discovery(
    tmp_path: Path, extensions: object, status: str, findings: list[str]
):
    root = _plugin(tmp_path / "p", ".codex-plugin/plugin.json")
    _manifest(root, "openclaw.plugin.json", '{"id":"native-demo","configSchema":{"type":"object"}}')
    _manifest(root, "package.json", json.dumps({"openclaw": {"extensions": extensions}}))
    assert _status(root)["openclaw"] == (status, findings)


@pytest.mark.parametrize("read_error", [False, True], ids=["size-limit", "read-error"])
def test_openclaw_unread_package_leaves_bundle_compatibility_unchecked(
    tmp_path: Path, read_error: bool, monkeypatch: pytest.MonkeyPatch
):
    root = _plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=("commands",))
    package = '{"openclaw":{"extensions":["./lib/start.js"]}}'
    if read_error:

        def fail_read(*args, **kwargs):
            raise OSError("Unable to read package")

        monkeypatch.setattr("skillevaluator.harness.plugin.SecureRoot.read_bytes", fail_read)
    else:
        package = package.ljust(PLUGIN_CONFIG_MAX_BYTES + 1)
    _manifest(root, "package.json", package)

    result = _openclaw(root)
    assert result.status == "degraded"
    assert [finding["id"] for finding in result.findings] == ["OW-PLUGIN-MANIFEST-UNCHECKED"]
    assert result.findings[0]["message"] == (
        "The compatibility check could not inspect package.json. OpenClaw acceptance is unverified."
    )


@pytest.mark.parametrize("entry", ["index.ts", "index.js", "index.mjs", "index.cjs"])
def test_openclaw_attempts_native_index_after_broken_client_bundle(tmp_path: Path, entry: str):
    root = _manifest(_plugin(tmp_path / "p", None), ".codex-plugin/plugin.json", BROKEN)
    _manifest(root, "openclaw.plugin.json", '{"id":"native-demo","configSchema":{"type":"object"}}')
    _manifest(root, entry, "module.exports = function register() {};")

    result = _openclaw(root)
    assert result.status == "degraded"
    assert [finding["id"] for finding in result.findings] == [
        "OW-PLUGIN-MANIFEST-FALLBACK",
        "OW-PLUGIN-NATIVE-UNCHECKED",
    ]
    assert entry in result.findings[1]["message"]


@pytest.mark.parametrize(
    ("bundle", "status", "findings"),
    [
        (BROKEN, "degraded", ["OW-PLUGIN-MANIFEST-FALLBACK", "OW-PLUGIN-NATIVE-UNCHECKED"]),
        (VALID, "loads", []),
    ],
    ids=["broken-bundle", "valid-bundle"],
)
def test_openclaw_native_index_link_respects_bundle_discovery(
    tmp_path: Path, bundle: str, status: str, findings: list[str]
):
    root = _manifest(_plugin(tmp_path / "p", None), ".codex-plugin/plugin.json", bundle)
    _manifest(root, "openclaw.plugin.json", '{"id":"native-demo","configSchema":{"type":"object"}}')
    _manifest(root, "dist/start.js", "module.exports = function register() {};")
    try:
        (root / "index.js").symlink_to("dist/start.js")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"File symlinks unavailable ({exc})")

    assert _status(root)["openclaw"] == (status, findings)


@pytest.mark.parametrize("schema", [None, AGENT_V1, "https://agent-plugins.org/schemas/9.9.0/plugin.schema.json"])
def test_openclaw_accepts_root_manifest_only_with_supported_agent_schema(tmp_path: Path, schema: str | None):
    data = {"name": "root-demo"}
    if schema is not None:
        data["$schema"] = schema
    root = _plugin(tmp_path / "p", "plugin.json", data, components=())
    status, ids = _status(root)["openclaw"]
    assert status == ("loads" if schema == AGENT_V1 else "not_loaded")
    assert ("OW-PLUGIN-FORMAT" in ids) is (schema != AGENT_V1)


@pytest.mark.parametrize("name", [None, "", " \t ", 42], ids=["missing", "empty", "blank", "not-a-string"])
def test_openclaw_selected_agent_manifest_needs_a_name_even_with_default_markers(tmp_path: Path, name: object):
    data = {"$schema": AGENT_V1}
    if name is not None:
        data["name"] = name
    root = _plugin(tmp_path / "p", "plugin.json", data)
    assert _status(root)["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-NAME"])
    _manifest(root, ".claude-plugin/plugin.json", VALID)
    assert _status(root)["openclaw"] == ("loads", [])


def test_openclaw_considers_native_entry_after_a_nameless_portable_manifest(tmp_path: Path):
    root = _plugin(tmp_path / "p", "plugin.json", {"$schema": AGENT_V1})
    _manifest(root, "index.js", "module.exports = {};")
    assert _status(root)["openclaw"] == (
        "not_loaded",
        ["OW-PLUGIN-MANIFEST-FALLBACK", "OW-PLUGIN-NATIVE-MANIFEST-MISSING"],
    )


@pytest.mark.parametrize("link", ["hard", "external-symlink"])
def test_claude_compatibility_is_unchecked_when_a_linked_manifest_cannot_be_inspected(tmp_path: Path, link: str):
    root = _plugin(tmp_path / "p", None, components=("mcp",) if link == "hard" else ())
    target = tmp_path / "shared.json"
    target.write_text(VALID, encoding="utf-8")
    manifest = root / ".claude-plugin/plugin.json"
    manifest.parent.mkdir()
    try:
        if link == "hard":
            manifest.hardlink_to(target)
        else:
            manifest.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Filesystem links unavailable ({exc})")

    report_path = tmp_path / "report.json"
    result = CliRunner().invoke(
        cli, ["harness-check", str(root), "--harness", "claude-code,openclaw", "--json", str(report_path)]
    )
    assert result.exit_code == 0, result.output
    rows = _plugin_rows(json.loads(report_path.read_text(encoding="utf-8"))["harness_compatibility"])
    statuses = {row["harness"]: (row["status"], [finding["id"] for finding in row["findings"]]) for row in rows}
    assert statuses["claude-code"] == ("degraded", ["CC-PLUGIN-MANIFEST-UNCHECKED"])
    assert statuses["openclaw"] == ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"])


def test_claude_lenient_manifest_keeps_its_declared_components(tmp_path: Path):
    root = _manifest(tmp_path / "mixed", "plugin.yaml", "name: demo\n")
    _manifest(root, "custom/commands/hello.md", "# Hello\n")
    _manifest(root, ".claude-plugin/plugin.json", '\ufeff{"name": "demo", "commands": "./custom/commands"}')
    assert _status(root)["claude-code"] == ("loads", [])
    assert not plugin_facts(root)["declares_components"]


@pytest.mark.parametrize(
    ("content", "claude_code", "openclaw_loads"),
    [
        (b"\xef\xbb\xbf" + VALID.encode(), ("loads", []), True),
        (b'{"name": "demo", "description": "caf\xe9"}', ("loads", []), True),
        (b"\xef\xbb\xbf" + b'{"version": "0.1.0"}', ("not_loaded", ["CC-PLUGIN-MANIFEST-NAME"]), True),
        (VALID.encode("utf-16"), ("not_loaded", ["CC-PLUGIN-MANIFEST-INVALID"]), False),
        (BROKEN.encode(), ("not_loaded", ["CC-PLUGIN-MANIFEST-INVALID"]), False),
    ],
    ids=["byte-order-mark", "stray-byte", "byte-order-mark-no-name", "utf-16", "truncated"],
)
def test_claude_code_reads_its_manifest_more_leniently_than_strict_json(
    tmp_path: Path, content: bytes, claude_code: tuple[str, list[str]], openclaw_loads: bool
):
    root = _plugin(tmp_path / "p", None)
    (root / ".claude-plugin").mkdir()
    (root / ".claude-plugin/plugin.json").write_bytes(content)
    s = _status(root)
    assert s["claude-code"] == claude_code
    assert plugin_facts(root)["invalid_claude"]
    assert s["openclaw"] == (("loads", []) if openclaw_loads else ("not_loaded", ["OW-PLUGIN-MANIFEST-INVALID"]))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_claude_code_rejects_nonstandard_constants_that_openclaw_json5_accepts(
    tmp_path: Path, encoding: str, constant: str
):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    (root / ".claude-plugin/plugin.json").write_text('{"name":"demo","x":' + constant + "}", encoding=encoding)
    statuses = _status(root)
    assert statuses["claude-code"] == ("not_loaded", ["CC-PLUGIN-MANIFEST-INVALID"])
    assert statuses["openclaw"] == ("loads", [])


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX directory permissions")
@pytest.mark.parametrize("unreadable", [".codex-plugin/plugin.json", "hooks/hooks.json"])
def test_harness_check_skips_paths_beneath_unsearchable_directories(tmp_path: Path, unreadable: str):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")
    _manifest(root, unreadable, VALID)
    folder = (root / unreadable).parent
    report = tmp_path / "report.json"
    original_mode = folder.stat().st_mode
    folder.chmod(0)
    try:
        if os.access(folder, os.X_OK):
            pytest.skip("filesystem or account permits access despite directory mode")
        result = CliRunner().invoke(
            cli, ["harness-check", str(root), "--harness", "claude-code,openclaw", "--json", str(report)]
        )
        assert result.exit_code == 0, result.exception
        rows = _plugin_rows(json.loads(report.read_text())["harness_compatibility"])
        expected = "degraded" if unreadable == "hooks/hooks.json" else "loads"
        assert {row["harness"]: row["status"] for row in rows} == {"claude-code": expected, "openclaw": expected}
    finally:
        folder.chmod(original_mode)


MANIFEST_LOCATIONS = (
    ".claude-plugin/plugin.json",
    ".codex-plugin/plugin.json",
    ".cursor-plugin/plugin.json",
    ".github/plugin/plugin.json",
    ".plugin/plugin.json",
    "plugin.json",
    "plugin.yaml",
    "plugin.yml",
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
    assert _plugin_rows(block)
    assert all("(plugin)" not in key for key in block)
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
        assert result.exit_code != 0 and "No skills or plugins found" in result.output


def test_explicit_manifest_uses_its_owner_even_when_its_folder_is_a_plugin(tmp_path: Path):
    root = _plugin(tmp_path / "demo-plugin", ".claude-plugin/plugin.json").resolve()
    nested = root / ".claude-plugin"
    (nested / "plugin.yaml").write_text("name: nested\n", encoding="utf-8")

    out = tmp_path / "out.json"
    owner_report = _report(root, out)
    assert _plugin_rows(_report(nested, out)[1])
    assert all(row["plugin_root"] == str(nested) for row in _plugin_rows(_report(nested, out)[1]))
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
        assert _plugin_rows(_report(root, tmp_path / "out.json")[1])
        assert _plugin_rows(_report(root / manifest, tmp_path / "out.json")[1])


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
        assert result.exit_code != 0 and "No skills or plugins found" in result.output


@pytest.mark.parametrize(
    "manifest", [".claude-plugin/plugin.json", "plugin.json", "plugin.yaml", "plugin.yml", "openclaw.plugin.json"]
)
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
    assert _plugin_rows(block)
    assert any(row.get("artifact_type") == "skill" for rows in block.values() for row in rows)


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
    assert _plugin_rows(block)
    assert all("(plugin)" not in key for key in block)
    assert "Tier 1 schema also fails" not in panel
    assert _report(alias, out) == expected
    assert _report(alias / "plugin.json", out) == expected


def test_harness_check_prints_no_schema_hint_for_a_plugin_without_skills(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".codex-plugin/plugin.json", components=("commands",))
    result = CliRunner().invoke(cli, ["harness-check", str(root)])
    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output and _schema_hints(result.output) == []


def test_harness_check_does_not_reread_bundled_skill_for_schema_hint(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json")  # its skill has no top-level heading
    result = CliRunner().invoke(cli, ["harness-check", str(root)])
    assert result.exit_code == 0, result.output
    assert _schema_hints(result.output) == []
    assert "Harness compatibility" in result.output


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


def _component_rows(root: Path) -> dict[str, list[dict]]:
    facts = plugin_facts(root)
    return {p["harness"]: evaluate_plugin(p, facts).findings for p in load_profiles()}


def _bare_manifest(root: Path, manifest: str = ".claude-plugin/plugin.json", data: dict | None = None) -> Path:
    return _plugin(root, manifest, data or {"name": "demo", "version": "0.1.0"}, components=())


def test_flat_mcp_json_is_counted_for_claude_code(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    (root / ".mcp.json").write_text(json.dumps({"github": {"type": "http", "url": "https://example.com/mcp"}}))
    facts = plugin_facts(root)
    assert facts["mcp_flat"] == 1
    assert facts["components"]["mcp"] == 0  # the wrapped-shape count, the shape every harness was tested with
    claude = {f["id"]: f for f in _component_rows(root)["claude-code"]}
    assert claude["CC-PLUGIN-MCP"]["message"].startswith("1 ")
    assert "CC-PLUGIN-MCP-FLAT" not in claude and "CC-PLUGIN-NO-COMPONENTS" not in claude


def test_flat_mcp_json_is_reported_untested_elsewhere_and_drives_no_other_rule(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    agent = _bare_manifest(tmp_path / "a", "plugin.json", {"$schema": AGENT_V1, "name": "demo", "version": "1"})
    for bundle in (root, agent):
        (bundle / ".mcp.json").write_text(json.dumps({"db": {"command": "node", "args": ["server.js"]}}))
    rows = {**_component_rows(root), "hermes": _component_rows(agent)["hermes"]}
    for harness, prefix in (("codex", "CX"), ("copilot-cli", "CP"), ("openclaw", "OW"), ("hermes", "HM")):
        found = {f["id"]: f for f in rows[harness]}
        note = found[f"{prefix}-PLUGIN-MCP-FLAT"]
        assert note["effect"] == "advisory" and "not tested" in note["message"], harness
        # The fix names the wrapped shape as tested only where it was: on Hermes the wrapped servers did not start.
        assert note["fix"].endswith("the shape this harness was tested with.") is (harness != "hermes"), harness
        # The servers are not counted as delivered, registered or named for a harness that was never tested with them.
        assert not {f"{prefix}-PLUGIN-MCP", "CP-PLUGIN-MCP-NAMES"} & set(found), harness
    assert not any(f["id"].endswith("NO-COMPONENTS") for findings in rows.values() for f in findings)


def test_flat_mcp_count_skips_entries_that_are_not_servers(tmp_path: Path):
    flat = _bare_manifest(tmp_path / "flat")
    (flat / ".mcp.json").write_text(
        json.dumps({"$schema": "https://example.com/s.json", "servers": {"a": {}}, "db": {"command": "node"}})
    )
    wrapped = _plugin(tmp_path / "wrapped", ".claude-plugin/plugin.json", components=("mcp",))
    assert plugin_facts(flat)["mcp_flat"] == 1
    assert plugin_facts(wrapped)["mcp_flat"] == 0 and plugin_facts(wrapped)["components"]["mcp"] == 2
    assert "CP-PLUGIN-MCP-NAMES" in _status(wrapped)["copilot-cli"][1]
    assert not any(i.endswith("MCP-FLAT") for _, ids in _status(wrapped).values() for i in ids)


@pytest.mark.parametrize(
    ("declared", "name", "count"),
    [(False, "another", 1), (True, "another", 2), (True, "demo", 1)],
    ids=["other-format", "explicit-distinct-server", "explicit-override"],
)
def test_flat_mcp_count_respects_claude_config_sources(tmp_path: Path, declared: bool, name: str, count: int):
    manifest = {"name": "demo", **({"mcpServers": "./mcp.json"} if declared else {})}
    root = _bare_manifest(tmp_path / "p", data=manifest)
    (root / ".mcp.json").write_text(json.dumps({"demo": {"url": "https://example.invalid/flat"}}))
    (root / "mcp.json").write_text(json.dumps({"mcpServers": {name: {"url": "https://example.invalid/wrapped"}}}))
    rows = _component_rows(root)
    claude = next(f for f in rows["claude-code"] if f["id"] == "CC-PLUGIN-MCP")
    assert claude["message"].startswith(f"{count} mcp:")
    assert "CP-PLUGIN-MCP-NAMES" in {f["id"] for f in rows["copilot-cli"]}


def test_flat_mcp_count_requires_a_nonempty_string_endpoint(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    path = root / ".mcp.json"
    invalid = {"blank": {"command": ""}, "numeric": {"url": 42}, "null": {"command": None}}
    path.write_text(json.dumps(invalid))
    assert _component_rows(root)["claude-code"] == []
    path.write_text(json.dumps({**invalid, "valid": {"command": "", "url": "https://example.invalid/mcp"}}))
    claude = next(f for f in _component_rows(root)["claude-code"] if f["id"] == "CC-PLUGIN-MCP")
    assert claude["message"].startswith("1 mcp:")


@pytest.mark.parametrize(
    ("default_file", "expected"),
    [
        (None, 1),
        ({}, 1),
        ({"$schema": "https://example.invalid/schema.json", "db": {"command": "demo"}}, 2),
        ({"noise": None, "db": {"command": "demo"}}, 2),
        ({"mcpServers": {"db": {"command": "demo"}}}, 2),
    ],
    ids=["manifest-only", "empty-default", "schema-metadata", "invalid-entry", "wrapped-default"],
)
def test_claude_mcp_manifest_merges_with_any_default_shape(tmp_path: Path, default_file: dict | None, expected: int):
    manifest = {"name": "demo", "mcpServers": {"search": {"url": "https://example.invalid/mcp"}}}
    root = _bare_manifest(tmp_path / "p", data=manifest)
    if default_file is not None:
        (root / ".mcp.json").write_text(json.dumps(default_file))
    finding = next((f for f in _component_rows(root)["claude-code"] if f["id"] == "CC-PLUGIN-MCP"), None)
    assert finding is not None
    assert finding["message"].startswith(f"{expected} mcp:")


@pytest.mark.parametrize("limit", ["bytes", "entries"])
def test_claude_mcp_count_reports_inspection_limits(tmp_path: Path, limit: str):
    root = _bare_manifest(tmp_path / "p")
    if limit == "bytes":
        default = '{"demo": {"command": "demo"}}'.ljust(PLUGIN_CONFIG_MAX_BYTES + 1)
        expected_count = 0
    else:
        default = json.dumps({f"demo-{index}": {"command": "demo"} for index in range(PLUGIN_COMPONENT_MAX_ITEMS + 1)})
        expected_count = PLUGIN_COMPONENT_MAX_ITEMS
    (root / ".mcp.json").write_text(default, encoding="utf-8")

    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", "claude-code"])
    assert result.exit_code == 0, result.output
    assert "loads" in result.output and "MCP discovery is incomplete" in result.output

    findings = {finding["id"]: finding for finding in _component_rows(root)["claude-code"]}
    assert findings["CC-PLUGIN-MCP-LIMITS"]["effect"] == "advisory"
    if expected_count:
        message = findings["CC-PLUGIN-MCP"]["message"]
        assert message.startswith(f"{expected_count} mcp:")
        assert "inspected" in message
    else:
        assert "CC-PLUGIN-MCP" not in findings


@pytest.mark.parametrize(
    ("manifest_mcp", "expected"),
    [
        ({}, 1),
        ({"mcpServers": []}, 1),
        ({"mcpServers": {}}, 1),
        ({"mcpServers": {"search": {"command": "demo"}}}, 2),
        ({"mcpServers": ["./.mcp.json", {"search": {"command": "demo"}}]}, 2),
    ],
    ids=["absent", "empty-list", "empty-map", "distinct-inline", "explicit-default"],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["flat", "wrapped"])
def test_claude_mcp_keeps_bundled_default_alias(tmp_path: Path, manifest_mcp: dict, expected: int, wrapped: bool):
    root = _bare_manifest(tmp_path / "p", data={"name": "demo", **manifest_mcp})
    servers = {"demo": {"command": "demo"}}
    (root / "servers.json").write_text(json.dumps({"mcpServers": servers} if wrapped else servers), encoding="utf-8")
    (root / ".mcp.json").symlink_to("servers.json")

    [finding] = _component_rows(root)["claude-code"]
    assert (finding["id"], finding["outcome"]) == ("CC-PLUGIN-MCP", "deferred")
    assert finding["message"].startswith(f"{expected} mcp:")


@pytest.mark.parametrize("name", [".mcp.json", "mcp.json"])
def test_mcp_discovery_ignores_aliases_leaving_the_bundle(tmp_path: Path, name: str):
    root = _bare_manifest(tmp_path / "p")
    (tmp_path / "outside.json").write_text('{"mcpServers": {"demo": {"command": "demo"}}}', encoding="utf-8")
    (root / name).symlink_to("../outside.json")

    assert not any("MCP" in finding["id"] for findings in _component_rows(root).values() for finding in findings)


@pytest.mark.parametrize("source", ["default-alias", "declared-file"])
def test_claude_mcp_config_parse_error_does_not_reject_manifest(tmp_path: Path, source: str):
    declaration = "./servers.json"
    if source == "declared-file":
        declaration = ["./.claude-plugin/plugin.json", "./servers.json"]
    root = _bare_manifest(tmp_path / "p", data={"name": "demo", "mcpServers": declaration})
    (root / "servers.json").write_text('{"demo": {"command": "demo"}}', encoding="utf-8")
    if source == "default-alias":
        (root / ".mcp.json").symlink_to(".claude-plugin/plugin.json")

    [finding] = _component_rows(root)["claude-code"]
    assert finding["id"] == "CC-PLUGIN-MCP"
    assert finding["message"].startswith("1 mcp:")


@pytest.mark.parametrize("manifest_mcp", [{}, {"mcpServers": []}, {"mcpServers": {}}], ids=["absent", "list", "map"])
@pytest.mark.parametrize(
    ("default_servers", "expected"),
    [(None, 0), ({"blank": {"command": ""}}, 0), ({"blank": {"command": ""}, "usable": {"command": "demo"}}, 1)],
    ids=["no-default", "blank-only", "mixed"],
)
def test_claude_reports_usable_servers_from_its_default_file_only(
    tmp_path: Path, manifest_mcp, default_servers, expected
):
    root = _bare_manifest(tmp_path / "p", data={"name": "demo", **manifest_mcp})
    (root / "mcp.json").write_text(json.dumps({"mcpServers": {"other": {"command": "demo"}}}))
    if default_servers is not None:
        (root / ".mcp.json").write_text(json.dumps({"mcpServers": default_servers}))

    rows = _component_rows(root)
    findings = [f for f in rows["claude-code"] if f["id"] == "CC-PLUGIN-MCP"]
    assert len(findings) == (1 if expected else 0)
    if findings:
        assert findings[0]["message"].startswith(f"{expected} mcp:")
    assert "CP-PLUGIN-MCP-NAMES" in {f["id"] for f in rows["copilot-cli"]}


@pytest.mark.parametrize("filename", [".mcp.json", "servers.json"])
def test_claude_mcp_manifest_can_explicitly_name_a_flat_config_file(tmp_path: Path, filename: str):
    manifest = {
        "name": "demo",
        "mcpServers": [f"./{filename}", {"search": {"url": "https://example.invalid/mcp"}}],
    }
    root = _bare_manifest(tmp_path / "p", data=manifest)
    (root / filename).write_text(
        json.dumps({"$schema": "https://example.invalid/schema.json", "db": {"command": "demo"}})
    )
    finding = next(f for f in _component_rows(root)["claude-code"] if f["id"] == "CC-PLUGIN-MCP")
    assert finding["message"].startswith("2 mcp:")


@pytest.mark.parametrize("declaration", ["servers.json", ["servers.json", {}], False, [7], None])
def test_claude_invalid_mcp_manifest_refuses_plugin_even_with_valid_mcp_files(tmp_path: Path, declaration: object):
    root = _bare_manifest(tmp_path / "p", data={"name": "demo", "mcpServers": declaration})
    servers = {"mcpServers": {"demo": {"command": "demo"}}}
    for filename in (".mcp.json", "servers.json"):
        (root / filename).write_text(json.dumps(servers))
    rows = _status(root)
    assert rows["claude-code"] == ("not_loaded", ["CC-PLUGIN-MCP-MANIFEST"])
    assert rows["copilot-cli"][0] == "loads"


@pytest.mark.parametrize("path", ["./servers.json", "./missing.json"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_claude_valid_mcp_manifest_preserves_default_and_available_config(tmp_path: Path, path: str, encoding: str):
    root = _bare_manifest(tmp_path / "p")
    manifest = {"name": "demo", "mcpServers": path}
    (root / ".claude-plugin/plugin.json").write_text(json.dumps(manifest), encoding=encoding)
    (root / ".mcp.json").write_text(json.dumps({"default": {"command": "demo"}}))
    (root / "servers.json").write_text(json.dumps({"ref": {"command": "demo"}}))
    rows = _component_rows(root)
    [finding] = rows["claude-code"]
    count = 2 if path == "./servers.json" else 1
    assert (finding["id"], finding["outcome"]) == ("CC-PLUGIN-MCP", "deferred")
    assert finding["message"].startswith(f"{count} mcp:")


def test_invalid_flat_mcp_does_not_count_a_different_formats_file(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    (root / ".mcp.json").write_text(json.dumps({"invalid": {"command": ""}}))
    wrapped = {"mcpServers": {"demo": {"url": "https://example.invalid/mcp"}}}
    (root / "mcp.json").write_text(json.dumps(wrapped))
    rows = _component_rows(root)
    assert "CC-PLUGIN-MCP" not in {f["id"] for f in rows["claude-code"]}
    assert "CP-PLUGIN-MCP-NAMES" in {f["id"] for f in rows["copilot-cli"]}


def test_flat_mcp_note_avoids_wrapper_advice_where_its_delivery_was_unverified(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p", "plugin.json", {"$schema": AGENT_V1, "name": "demo"})
    (root / ".mcp.json").write_text(json.dumps({"demo": {"url": "https://example.invalid/mcp"}}))
    note = next(f for f in _component_rows(root)["hermes"] if f["id"] == "HM-PLUGIN-MCP-FLAT")
    assert "wrapper" not in note["fix"]


def _codex_app(root: Path) -> None:
    _bare_manifest(root, ".codex-plugin/plugin.json", {"name": "demo", "apps": "./.app.json"})
    (root / ".app.json").write_text(json.dumps({"apps": {"demo": {"id": "connector_1"}}}))


def _app_file_only(root: Path) -> None:
    _bare_manifest(root, ".codex-plugin/plugin.json")
    (root / ".app.json").write_text(json.dumps({"apps": {"demo": {"id": "connector_1"}}}))


def _hook_modules(root: Path) -> None:
    _bare_manifest(root)
    (root / "hooks").mkdir()
    (root / "hooks/hooks.json").write_text(json.dumps({"modules": ["./register.tsx"]}))


def _output_style(root: Path) -> None:
    _bare_manifest(root)
    (root / "output-styles").mkdir()
    (root / "output-styles/terse.md").write_text("---\nname: terse\ndescription: Short answers\n---\nBe brief.\n")


def _settings(root: Path) -> None:
    _bare_manifest(root)
    (root / "settings.json").write_text(json.dumps({"agent": "reviewer"}))


def _root_skill(root: Path) -> None:
    _bare_manifest(root)
    (root / "SKILL.md").write_text("---\nname: demo\ndescription: Use when testing.\n---\nBody\n")


def _extensions_key(root: Path) -> None:
    data = {"$schema": AGENT_V1, "name": "demo", "version": "1", "extensions": {"com.example": {"agents": "./x"}}}
    _bare_manifest(root, "plugin.json", data)


def _dependencies_key(root: Path) -> None:
    _bare_manifest(root, data={"name": "demo", "dependencies": ["other-plugin"]})


def _hermes_native(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text("name: demo\nversion: 0.1.0\nprovides_hooks:\n  - pre_llm_call\n")
    (root / "__init__.py").write_text("def register(ctx):\n    pass\n")


def _marketplace_entry(root: Path) -> None:
    _bare_manifest(root)
    (root / ".claude-plugin/marketplace.json").write_text(json.dumps({"name": "m", "plugins": []}))


def _linked_skill_folder(root: Path) -> None:
    _bare_manifest(root)
    shared = root.parent / "shared" / "demo"
    shared.mkdir(parents=True)
    (shared / "SKILL.md").write_text("---\nname: demo\ndescription: Use when testing.\n---\nBody\n")
    (root / "skills").mkdir()
    (root / "skills/demo").symlink_to(shared, target_is_directory=True)


def _second_manifest_unreadable(root: Path) -> None:
    _bare_manifest(root, ".codex-plugin/plugin.json")
    (root / ".claude-plugin").mkdir()
    (root / ".claude-plugin/plugin.json").write_text("{not json")


@pytest.mark.parametrize(
    "build",
    [
        _codex_app,
        _app_file_only,
        _hook_modules,
        _output_style,
        _settings,
        _root_skill,
        _extensions_key,
        _dependencies_key,
        _hermes_native,
        _marketplace_entry,
        _linked_skill_folder,
        _second_manifest_unreadable,
    ],
)
def test_adds_nothing_note_stays_silent_when_the_plugin_ships_something_this_check_does_not_model(
    tmp_path: Path, build
):
    root = tmp_path / "p"
    build(root)
    rows = _component_rows(root)
    assert any(not any(f["effect"] == "not_loaded" for f in findings) for findings in rows.values())
    assert not any(f["id"].endswith("NO-COMPONENTS") for findings in rows.values() for f in findings)


def test_adds_nothing_note_fires_for_a_manifest_with_only_documentation_beside_it(tmp_path: Path):
    root = _bare_manifest(
        tmp_path / "p", data={"name": "demo", "version": "0.1.0", "description": "d", "author": {"name": "a"}}
    )
    for name in ("README.md", "LICENSE", "Licence.txt", "NOTICE", "CHANGELOG.rst", ".gitignore"):
        (root / name).write_text("text\n")
    (root / "skills").mkdir()
    (root / ".git").mkdir()
    (root / ".git/HEAD").write_text("ref: refs/heads/main\n")
    loading = {h: f for h, f in _component_rows(root).items() if not any(x["effect"] == "not_loaded" for x in f)}
    assert {"claude-code", "copilot-cli", "openclaw"} <= set(loading)
    for harness, findings in loading.items():
        note = next(f for f in findings if f["id"].endswith("-PLUGIN-NO-COMPONENTS"))
        assert note["effect"] == "advisory", harness
        assert "on its own the plugin adds nothing" in note["message"]
        # The row's status says whether the harness installs the bundle; the note only speaks about content.
        assert "installs" not in note["message"]
        # The fix says what this check leaves unread; it does not say what a harness does with a marketplace entry.
        assert "not read by this check" in note["fix"]


@pytest.mark.parametrize(
    "name", ["readme_loader.py", "notice.sh", "license-check.js", "changelog.json", "license-check"]
)
def test_only_plain_documentation_names_are_set_aside(tmp_path: Path, name: str):
    root = _bare_manifest(tmp_path / "p")
    (root / name).write_text("text\n")
    assert plugin_facts(root)["other_files"] is True
    assert not any(f["id"].endswith("NO-COMPONENTS") for findings in _component_rows(root).values() for f in findings)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("linked", [False, True])
def test_named_pipe_mcp_json_is_skipped_without_blocking(tmp_path: Path, linked: bool):
    root = _bare_manifest(tmp_path / "p")
    fifo = tmp_path / "pipe" if linked else root / ".mcp.json"
    os.mkfifo(fifo)
    if linked:
        (root / ".mcp.json").symlink_to(fifo)
    out: dict = {}
    worker = threading.Thread(target=lambda: out.update(plugin_facts(root)), daemon=True)
    worker.start()
    worker.join(5)
    if worker.is_alive():  # still blocked in open(); unblock it so the thread can end
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
        pytest.fail("plugin_facts blocked on a named-pipe .mcp.json")
    assert out["mcp_flat"] == 0 and out["components"]["mcp"] == 0
    assert out["other_files"] is True  # something is there, so the folder is not called empty


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs permission bits that bind the current user"
)
@pytest.mark.parametrize("mode", [0o444, 0o000], ids=["listable_not_searchable", "not_listable"])
def test_adds_nothing_note_stays_silent_about_a_subfolder_it_cannot_read(tmp_path: Path, mode: int):
    root = _bare_manifest(tmp_path / "p")
    (root / "data").mkdir()
    (root / "data/hook.sh").write_text("echo hi\n")
    (root / "data").chmod(mode)
    try:
        rows = _component_rows(root)
    finally:
        (root / "data").chmod(0o755)
    assert not any(f["effect"] == "not_loaded" for f in rows["claude-code"])
    assert not any(f["id"].endswith("NO-COMPONENTS") for findings in rows.values() for f in findings)


@pytest.mark.skipif(
    not hasattr(os, "pathconf") or not {os.open, os.unlink} <= os.supports_dir_fd,
    reason="needs a path length limit and directory descriptors",
)
def test_adds_nothing_note_stays_silent_about_a_file_whose_path_is_too_long_to_examine(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    deep = root / "data"
    while len(str(deep)) < os.pathconf(root, "PC_PATH_MAX") - 150:
        deep = deep / ("d" * 40)
    deep.mkdir(parents=True)
    name = "x" * 200 + ".bin"  # the folder's own path fits, the file's does not
    folder = os.open(deep, os.O_RDONLY)
    try:
        os.close(os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=folder))
        rows = _component_rows(root)
    finally:
        os.unlink(name, dir_fd=folder)
        os.close(folder)
    assert not any(f["effect"] == "not_loaded" for f in rows["claude-code"])
    assert not any(f["id"].endswith("NO-COMPONENTS") for findings in rows.values() for f in findings)


@pytest.mark.parametrize(
    "content",
    [b"[]", b"5", b'{"db": {"command": "node"}', b"\xff\xfe{}", b"[" * 200_000 + b"]" * 200_000],
    ids=["array", "number", "truncated", "not-utf-8", "nested-too-deep"],
)
def test_flat_mcp_count_survives_a_file_it_cannot_use(tmp_path: Path, content: bytes):
    root = _bare_manifest(tmp_path / "p")
    (root / ".mcp.json").write_bytes(content)
    assert plugin_facts(root)["mcp_flat"] == 0


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), reason="needs file permissions")
def test_flat_mcp_count_survives_a_file_it_cannot_open(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    (root / ".mcp.json").write_text(json.dumps({"db": {"command": "node"}}))
    (root / ".mcp.json").chmod(0)
    try:
        assert plugin_facts(root)["mcp_flat"] == 0
    finally:
        (root / ".mcp.json").chmod(0o644)


@pytest.mark.parametrize("manifest", ["name: demo\n", "name: demo\nprovides_hooks: [pre_llm_call]\n", "name: [\n"])
def test_plugin_yaml_alone_does_not_claim_known_empty_contents(tmp_path: Path, manifest: str):
    bare = _manifest(tmp_path / "bare", "plugin.yaml", manifest)
    (bare / "README.md").write_text("text\n")
    assert "HM-PLUGIN-NO-COMPONENTS" not in _status(bare)["hermes"][1]


def test_native_hermes_files_do_not_trigger_known_empty_note(tmp_path: Path):
    native = tmp_path / "native"
    _hermes_native(native)
    assert _status(native)["hermes"] == ("loads", [])


def test_finder_file_inside_the_manifest_folder_does_not_hide_an_empty_plugin(tmp_path: Path):
    root = _bare_manifest(tmp_path / "p")
    (root / ".claude-plugin/.DS_Store").write_bytes(b"\x00")
    assert _status(root)["claude-code"] == ("loads", ["CC-PLUGIN-NO-COMPONENTS"])


def test_profile_without_skill_rules_still_names_its_plugin_findings(tmp_path: Path):
    profile = _profile_copy("codex")
    profile["rules"] = []
    flat = _bare_manifest(tmp_path / "flat")
    (flat / ".mcp.json").write_text(json.dumps({"db": {"command": "node"}}))
    ids = [f["id"] for f in evaluate_plugin(profile, plugin_facts(flat)).findings]
    assert "CX-PLUGIN-MCP-FLAT" in ids
    del profile["rules"], profile["plugin"]["rules"]
    ids = [f["id"] for f in evaluate_plugin(profile, plugin_facts(_bare_manifest(tmp_path / "bare"))).findings]
    assert ids == ["codex-PLUGIN-NO-COMPONENTS"]
