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
from skillevaluator.constants import PLUGIN_CONFIG_MAX_BYTES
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
    assert set(block) == {f"{root} (plugin)"}
    rows = {row["harness"]: row for row in block[f"{root} (plugin)"]}
    assert set(rows) == set(harnesses.split(","))
    assert rows["openclaw"]["status"] == "degraded"
    assert [finding["id"] for finding in rows["openclaw"]["findings"]] == ["OW-PLUGIN-NATIVE-UNCHECKED"]


def test_harness_check_reports_schema_warnings_for_real_skills(tmp_path: Path):
    root = _plugin(tmp_path / "demo", ".claude-plugin/plugin.json")
    (root / "skills/demo/SKILL.md").write_text("# Missing frontmatter\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", "openclaw"])

    assert result.exit_code == 0, result.output
    assert "Tier 1 schema also fails for demo:" in result.output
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
    row = next(rows for key, rows in block.items() if key.endswith("(plugin)"))[0]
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


def test_harness_check_reports_a_profile_it_cannot_read_as_a_usage_error(tmp_path: Path):
    root = _plugin(tmp_path / "p", ".claude-plugin/plugin.json", components=("skills", "mcp"))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    source = Path(evaluate_plugin.__code__.co_filename).parent / "profiles" / "claude-code.yaml"
    text = source.read_text(encoding="utf-8").replace("mcp: deferred", "mcp: not_an_outcome")
    (profiles / "claude-code.yaml").write_text(text, encoding="utf-8")
    args = ["harness-check", str(root), "--harness", "claude-code", "--harness-profiles", str(profiles)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2 and "unknown plugin component outcome" in result.output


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
    rows = json.loads(report.read_text(encoding="utf-8"))["harness_compatibility"][f"{root} (plugin)"]
    rows_by_harness = {row["harness"]: row for row in rows}
    assert set(rows_by_harness) == set(harnesses.split(","))
    openclaw = rows_by_harness["openclaw"]
    assert openclaw["status"] == "degraded"
    assert [finding["id"] for finding in openclaw["findings"]] == ["OW-PLUGIN-NATIVE-UNCHECKED"]
    assert "package.json#openclaw.extensions" in openclaw["findings"][0]["message"]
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
    rows = json.loads(report_path.read_text(encoding="utf-8"))["harness_compatibility"][f"{root.resolve()} (plugin)"]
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
        rows = json.loads(report.read_text())["harness_compatibility"][f"{root} (plugin)"]
        assert {row["harness"]: row["status"] for row in rows} == {"claude-code": "loads", "openclaw": "loads"}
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
