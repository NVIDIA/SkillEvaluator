# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The report-only quality score of a plugin's own parts, rule by rule."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.plugin_inventory import plugin_inventory_for_root
from skillevaluator.plugin_quality_config import PLUGIN_RULE_SECTIONS, load_plugin_quality_config_with_provenance
from skillevaluator.quality_config import QualityConfigError, load_quality_config_with_provenance
from skillevaluator.reporting.console_ui import summarize_tier1
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.reporting.plugin_evidence import build_plugin_evidence
from skillevaluator.reporting.plugin_static import project_plugin_static
from skillevaluator.reporting.plugin_static_render import render_plugin_static_reports
from skillevaluator.tier1.commands import run_validation
from skillevaluator.tier1.plugin_public import run_public_plugin_validation
from skillevaluator.validators.plugin_quality_score import HOOK_RULES, PluginQualityScorer
from skillevaluator.validators.private_plugin_schema import validate_inventory_schema
from skillevaluator.validators.quality_score import QualityScoreValidator

CLAUDE = ".claude-plugin/plugin.json"
MANIFEST = {
    "name": "demo-tools",
    "version": "1.0.0",
    "description": "Formats source files after each edit.",
    "author": {"name": "Demo Author"},
}
SCRIPT = "${CLAUDE_PLUGIN_ROOT}/scripts/fmt.sh"
AGENT = "---\nname: reviewer\ndescription: Reviews formatting changes.\ntools: Read\n---\nReview.\n"
SKILL = (
    "---\nname: demo\ndescription: Use when checking project workflows.\nlicense: MIT\n"
    "metadata:\n  author: Demo Author\n---\n# Demo\n\n## Instructions\n\nRead the project and explain its workflow.\n"
)


def hooks(event: str = "PostToolUse", command: str = SCRIPT, **group: Any) -> dict:
    handler = {"type": "command", "command": command, "timeout": 30}
    return {"hooks": {event: [{"matcher": "Write|Edit", **group, "hooks": [handler]}]}}


# A plugin that no rule fires on. Each test changes one part of it.
CLEAN: dict[str, Any] = {
    CLAUDE: MANIFEST,
    "README.md": "# Demo tools\n\n## Limitations\n\nNone known.\n",
    "commands/format.md": "---\ndescription: Format the changed files.\n---\nFormat them.\n",
    "agents/reviewer.md": AGENT,
    "hooks/hooks.json": hooks(),
    "scripts/fmt.sh": "#!/bin/sh\nexit 0\n",
}


def plugin(root: Path, **changes: Any) -> Path:
    """Write the clean plugin with some files replaced; ``None`` leaves a file out."""
    for rel, value in {**CLEAN, **changes}.items():
        if value is None:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
    return root


def score(root: Path, config: Path | None = None, **options: Any) -> dict:
    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    findings = validate_inventory_schema(inventory).findings
    return PluginQualityScorer(config_path=config).score(inventory, findings, **options)


def fired(block: dict) -> dict[str, tuple[str, float, str]]:
    """Rule id -> (dimension, deduction, severity) for every deduction in a score block."""
    return {
        issue["rule"]: (dimension, issue["deduction"], issue["severity"])
        for dimension, entry in block["dimensions"].items()
        for issue in entry["issues"]
    }


def without(key: str) -> dict:
    return {field: value for field, value in MANIFEST.items() if field != key}


def without_timeout() -> dict:
    return {"hooks": {"PostToolUse": [{"matcher": "Write", "hooks": [{"type": "command", "command": SCRIPT}]}]}}


def test_clean_plugin_scores_100_with_the_skill_weights(tmp_path):
    block = score(plugin(tmp_path))
    assert (block["overall_score"], block["grade"], block["error_rules"], fired(block)) == (100.0, "A", [], {})
    assert {name: entry["weight"] for name, entry in block["dimensions"].items()} == {
        "correctness": 0.35,
        "discoverability": 0.25,
        "reliability": 0.25,
        "efficiency": 0.15,
    }
    assert block["scope"] == "plugin" and block["manifest"] == CLAUDE and block["plugin_name"] == "demo-tools"
    assert block["gating"] == "report_only" and block["min_score"] == 70 and block["meets_min_score"] is True
    assert block["config"]["source"] == "packaged" and block["config"]["digest"].startswith("sha256:")


@pytest.mark.parametrize("prefix", ["", "bash ", "bash -- "])
def test_rooted_hook_accepts_a_project_relative_data_argument(tmp_path, prefix):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command=f'{prefix}"{SCRIPT}" ./src')})

    assert "hook_without_plugin_root" not in fired(score(root))


@pytest.mark.parametrize(
    ("interpreter", "script"),
    [
        ("python3 -W ignore", "./scripts/fmt.py"),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/python3"', "./scripts/fmt.py"),
        ("python3", "+hooks/fmt.py"),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/python3" --', "+formatter.py"),
    ],
)
def test_hook_still_detects_a_relative_interpreter_script(tmp_path, interpreter, script):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command=f"{interpreter} {script}")})

    assert "hook_without_plugin_root" in fired(score(root))


def test_schema_and_score_report_a_plus_prefixed_interpreter_script(tmp_path):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command="python3 +hooks/fmt.py")})
    result = run_public_plugin_validation(root, checks="schema,quality")[0]

    assert "hook_without_plugin_root" in fired(result.metadata["plugin_quality"])
    outside = [finding for finding in result.findings if finding.check_name == "plugin_hook_outside_root"]
    assert len(outside) == 1 and "+hooks/fmt.py" in outside[0].message


@pytest.mark.parametrize(
    ("launcher", "script", "deducts"),
    [
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh', "./scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh', "scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" -i sh', "./scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" env -i sh', "./scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh -eu', "./scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh -o errexit --', "scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" python3 -W ignore', "./scripts/fmt.py", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" python3 -BWignore', "./scripts/fmt.py", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" python3', "+hooks/fmt.py", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" python3 --', "+formatter.py", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh +e', "./scripts/fmt.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh --', "+formatter.sh", True),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh', f'"{SCRIPT}"', False),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/busybox" sh -e', f'"{SCRIPT}"', False),
        ('"${CLAUDE_PLUGIN_ROOT}/bin/env" -i sh', f'"{SCRIPT}"', False),
    ],
)
def test_rooted_launcher_uses_the_script_operand_to_score_relative_paths(tmp_path, launcher, script, deducts):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command=f"{launcher} {script} ./src")})

    assert ("hook_without_plugin_root" in fired(score(root))) is deducts


@pytest.mark.parametrize(
    "command",
    [
        '"${CLAUDE_PLUGIN_ROOT}/bin/busybox" cat ./src',
        '"${CLAUDE_PLUGIN_ROOT}/bin/busybox" --install -s ./bin',
        '"${CLAUDE_PLUGIN_ROOT}/bin/env" -i cat ./src',
        '"${CLAUDE_PLUGIN_ROOT}/bin/env" -C "${CLAUDE_PLUGIN_ROOT}" sh ./scripts/fmt.sh',
        '"${CLAUDE_PLUGIN_ROOT}/bin/env" --chdir="${CLAUDE_PLUGIN_ROOT}" sh ./scripts/fmt.sh',
        '"${CLAUDE_PLUGIN_ROOT}/bin/busybox" env -iC"${CLAUDE_PLUGIN_ROOT}" sh ./scripts/fmt.sh',
    ],
)
def test_rooted_launcher_does_not_deduct_for_data_or_a_changed_working_directory(tmp_path, command):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command=command)})

    assert "hook_without_plugin_root" not in fired(score(root))


def test_bare_hook_file_counts_only_its_setup_error(tmp_path):
    bare_hooks = {
        **hooks(event="SessionStart", matcher="startup", command="echo " + "plugin guidance " * 20)["hooks"],
        "PostToolUse": [{"hooks": [{"type": "command", "command": "./scripts/fmt.sh"}]}],
    }
    root = plugin(tmp_path / "plugin", **{"hooks/hooks.json": bare_hooks})
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("efficiency:\n  context_cost_high:\n    max_tokens: 20\n", encoding="utf-8")

    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    assert any(
        row["type"] == "hook" and row["always_on_tokens"] > 20 for row in inventory.context_cost()["by_component"]
    )
    assert set(fired(score(root, config))) == {"hooks_file_unwrapped"}

    config.write_text(
        config.read_text(encoding="utf-8") + "correctness:\n  hooks_file_unwrapped:\n    points: 0\n", encoding="utf-8"
    )
    assert fired(score(root, config)) == {}


MODULES = {"modules": ["./register.js"]}


@pytest.mark.parametrize(
    ("hooks_file", "expected"),
    [
        # A mod's hooks file names its hooks module. Settings hooks under "hooks" are optional there.
        (MODULES, set()),
        ({**MODULES, **hooks()}, set()),
        ({**MODULES, **hooks(command="scripts/fmt.sh")}, {"hook_without_plugin_root"}),
        # The module list is not an event: nothing in it is scored as a hook handler.
        ({"modules": [{"hooks": [{"type": "command", "command": "scripts/fmt.sh"}]}]}, set()),
        # Event lists at the top level are still not loaded, with or without a module list.
        ({**MODULES, **hooks()["hooks"]}, {"hooks_file_unwrapped"}),
        ({**MODULES, **hooks(command="scripts/fmt.sh")["hooks"]}, {"hooks_file_unwrapped"}),
        # Only the key "modules" is exempt: any other top-level list still counts.
        ({**MODULES, "other": []}, {"hooks_file_unwrapped"}),
        ({"Modules": ["./register.js"]}, {"hooks_file_unwrapped"}),
    ],
)
def test_mod_hooks_file_with_a_module_list_needs_no_hooks_key(tmp_path, hooks_file, expected):
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks_file, "hooks/register.js": "export default () => {};\n"})
    assert set(fired(score(root))) == expected


def test_module_list_beside_a_bare_event_map_is_left_out_of_the_context_estimate(tmp_path):
    guidance = hooks(event="SessionStart", matcher="startup", command="echo " + "plugin guidance " * 20)["hooks"]
    root = plugin(tmp_path / "plugin", **{"hooks/hooks.json": {**MODULES, **guidance}})
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("efficiency:\n  context_cost_high:\n    max_tokens: 20\n", encoding="utf-8")
    assert set(fired(score(root, config))) == {"hooks_file_unwrapped"}


@pytest.mark.parametrize(("points", "expected"), [(28.6, (90.0, "A", True)), (28.8, (89.9, "B", False))])
def test_plugin_score_grade_and_threshold_use_the_displayed_precision(tmp_path, points, expected):
    root = plugin(tmp_path / "plugin", **{CLAUDE: without("author")})
    config = tmp_path / "plugin-quality.yaml"
    config.write_text(f"correctness:\n  author_missing:\n    points: {points}\n", encoding="utf-8")
    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    findings = validate_inventory_schema(inventory).findings

    block = PluginQualityScorer(min_score=90, config_path=config).score(inventory, findings)

    assert (block["overall_score"], block["grade"], block["meets_min_score"]) == expected


@pytest.mark.parametrize("with_hook", [False, True])
def test_plugin_context_budget_excludes_bundled_skill(tmp_path, with_hook):
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("efficiency:\n  context_cost_high:\n    max_tokens: 5\n", encoding="utf-8")
    minimal = {"commands/format.md": None, "agents/reviewer.md": None}
    unbundled = plugin(tmp_path / "unbundled", **minimal)
    skill = SKILL
    if with_hook:
        skill = skill.replace(
            "\n---\n# Demo",
            "\nhooks:\n  UserPromptSubmit:\n    - hooks:\n        - type: command\n"
            "          command: echo Formatting guidance for source files\n---\n# Demo",
        )
    bundled = plugin(tmp_path / "bundled", **minimal, **{"skills/demo/SKILL.md": skill})

    inventory = plugin_inventory_for_root(bundled)
    assert inventory is not None
    package_context = inventory.context_cost()
    assert package_context["always_on_tokens"] > 5
    if with_hook:
        assert any(row["type"] == "hook" and row["always_on_tokens"] > 5 for row in package_context["by_component"])
    assert score(bundled, config) == score(unbundled, config)


@pytest.mark.parametrize(
    ("changes", "check_name"),
    [
        ({CLAUDE: None, ".claude-plugin/Plugin.json": MANIFEST}, "manifest_case_variant"),
        ({CLAUDE: None, ".Claude-Plugin/plugin.json": MANIFEST}, "manifest_case_variant"),
        ({CLAUDE: {**MANIFEST, "commands": ["commands/format.md"]}}, "plugin_component_path_style"),
        # A component path the client rejects for another reason than its './' prefix.
        (
            {CLAUDE: {**MANIFEST, "commands": ["${CLAUDE_PLUGIN_ROOT}/commands/format.md"]}},
            "plugin_component_path_invalid",
        ),
        ({CLAUDE: {**MANIFEST, "agents": "./scripts/fmt.sh"}}, "plugin_component_path_invalid"),
    ],
)
def test_structural_plugin_manifest_failure_gets_a_manifest_invalid_deduction(tmp_path, changes, check_name):
    root = plugin(tmp_path, **changes)
    results = run_public_plugin_validation(root, checks="schema,quality")

    assert not results[0].passed
    assert any(finding.check_name == check_name for finding in results[0].findings)
    block = results[0].metadata["plugin_quality"]
    assert fired(block)["manifest_invalid"] == ("correctness", 15, "error")
    assert block["error_rules"] == ["manifest_invalid"]


# One change to the clean plugin per rule: (changed files, rule, dimension, points, severity).
RULE_CASES = [
    ({CLAUDE: {**MANIFEST, "name": "demo tools"}}, "manifest_invalid", "correctness", 15, "error"),
    ({CLAUDE: {**MANIFEST, "commands": ["./gone.md"]}}, "component_path_missing", "correctness", 15, "error"),
    ({CLAUDE: {**MANIFEST, "agents": ["../out.md"]}}, "component_path_outside_root", "correctness", 15, "warning"),
    ({CLAUDE: {**MANIFEST, "name": "Demo_Tools"}}, "name_format", "correctness", 15, "warning"),
    ({CLAUDE: {**MANIFEST, "name": "claude-tools"}}, "name_reserved", "correctness", 15, "warning"),
    ({CLAUDE: without("author")}, "author_missing", "correctness", 5, "info"),
    ({CLAUDE: without("version")}, "version_missing", "correctness", 5, "info"),
    ({"hooks/hooks.json": hooks()["hooks"]}, "hooks_file_unwrapped", "correctness", 15, "error"),
    ({"hooks/hooks.json": hooks(command="scripts/fmt.sh")}, "hook_without_plugin_root", "correctness", 10, "warning"),
    ({CLAUDE: {**MANIFEST, "description": "Too short."}}, "description_short", "discoverability", 20, "warning"),
    ({CLAUDE: {**MANIFEST, "description": "Formats files. " * 14}}, "description_long", "discoverability", 5, "info"),
    (
        {CLAUDE: {**MANIFEST, "description": "Does various formatting tasks."}},
        "description_vague",
        "discoverability",
        15,
        "warning",
    ),
    (
        {CLAUDE: {**MANIFEST, "description": "Formats files so you can ship."}},
        "description_person",
        "discoverability",
        15,
        "warning",
    ),
    ({"agents/reviewer.md": "Review.\n"}, "component_description_missing", "discoverability", 10, "warning"),
    ({"README.md": None}, "readme_missing", "discoverability", 10, "warning"),
    ({"hooks/hooks.json": without_timeout()}, "hook_timeout_missing", "reliability", 5, "info"),
    ({"README.md": "# Demo tools\n"}, "readme_limitations_missing", "reliability", 5, "info"),
    (
        {"agents/reviewer.md": AGENT.replace("changes.", "changes. " * 3000)},
        "context_cost_high",
        "efficiency",
        15,
        "warning",
    ),
    ({"hooks/hooks.json": hooks("PreToolUse", matcher="*")}, "hook_matcher_broad", "efficiency", 10, "warning"),
]


@pytest.mark.parametrize(("changes", "rule", "dimension", "points", "severity"), RULE_CASES)
def test_each_rule_deducts_its_points_once_from_its_dimension(tmp_path, changes, rule, dimension, points, severity):
    block = score(plugin(tmp_path, **changes))
    assert fired(block) == {rule: (dimension, points, severity)}
    assert block["dimensions"][dimension]["score"] == 100 - points
    weight = block["dimensions"][dimension]["weight"]
    assert block["overall_score"] == round(100 - points * weight, 1)
    assert block["error_rules"] == ([rule] if severity == "error" else [])


def test_person_rule_ignores_a_quoted_user_request(tmp_path):
    manifest = {**MANIFEST, "description": 'Formats files when the user says "format my code".'}
    assert fired(score(plugin(tmp_path, **{CLAUDE: manifest}))) == {}


def test_person_rule_still_checks_a_single_quoted_user_request(tmp_path):
    manifest = {**MANIFEST, "description": "Formats files when the user says 'format my code'."}
    assert set(fired(score(plugin(tmp_path, **{CLAUDE: manifest})))) == {"description_person"}


def test_every_configured_rule_has_a_rule_test():
    assert {case[1] for case in RULE_CASES} == {rule for rules in PLUGIN_RULE_SECTIONS.values() for rule in rules}


def test_missing_description_counts_as_too_short_and_component_points_are_capped(tmp_path):
    bare = "Do the work.\n"
    block = score(
        plugin(
            tmp_path,
            **{
                CLAUDE: without("description"),
                "agents/reviewer.md": bare,
                "commands/format.md": bare,
                "commands/lint.md": bare,
                "commands/test.md": bare,
            },
        )
    )
    assert fired(block) == {
        "description_short": ("discoverability", 20, "warning"),
        "component_description_missing": ("discoverability", 30, "warning"),
    }
    messages = [issue["message"] for issue in block["dimensions"]["discoverability"]["issues"]]
    assert messages[0].endswith(": missing")
    assert messages[1].endswith(": agent 'reviewer', command 'format', command 'lint' (+1 more)")


def test_marketplace_entry_supplies_author_version_and_description(tmp_path):
    market = tmp_path / "market"
    entry = {
        "name": "demo-tools",
        "source": "./plugins/demo-tools",
        **{k: MANIFEST[k] for k in MANIFEST if k != "name"},
    }
    (market / ".claude-plugin").mkdir(parents=True)
    (market / ".claude-plugin/marketplace.json").write_text(
        json.dumps({"name": "market", "plugins": [entry]}), encoding="utf-8"
    )
    root = plugin(market / "plugins/demo-tools", **{CLAUDE: {"name": "demo-tools"}})
    assert fired(score(root, repo_root=market)) == {}
    (market / ".claude-plugin/marketplace.json").unlink()
    assert set(fired(score(root, repo_root=market))) == {"author_missing", "version_missing", "description_short"}


@pytest.mark.parametrize(
    ("group", "event", "broad"),
    [
        ({"matcher": ""}, "PostToolUse", True),
        ({"matcher": ".*"}, "PreToolUse", True),
        ({"matcher": None}, "PreToolUse", True),
        ({"matcher": "Bash"}, "PreToolUse", False),
        ({"matcher": "*"}, "SessionStart", False),
    ],
)
def test_broad_matcher_means_a_tool_event_without_a_matcher(tmp_path, group, event, broad):
    block = score(plugin(tmp_path, **{"hooks/hooks.json": hooks(event, **group)}))
    assert ("hook_matcher_broad" in fired(block)) is broad


def test_hook_rules_skip_narrowed_handlers_inline_hooks_and_frontmatter_hooks(tmp_path):
    narrowed = hooks("PreToolUse", matcher="*")
    narrowed["hooks"]["PreToolUse"][0]["hooks"][0]["if"] = "Bash(git *)"
    skill_hooks = "---\nname: demo\ndescription: Demo.\nhooks:\n  PreToolUse:\n    - hooks:\n        - type: command\n          command: scripts/check.sh\n---\nBody.\n"
    root = plugin(
        tmp_path,
        **{
            # An inline event map needs no wrapper, and a hooks file without handlers is not an event map.
            CLAUDE: {**MANIFEST, "hooks": [hooks()["hooks"], "./hooks/later.json"]},
            "hooks/later.json": {"description": "No handlers yet."},
            "hooks/hooks.json": narrowed,
            "skills/demo/SKILL.md": skill_hooks,
        },
    )
    assert fired(score(root)) == {}


def test_schema_check_still_reports_a_relative_argument_that_the_score_leaves_out(tmp_path):
    """Only the score leaves out the arguments of a rooted script; the hook analysis reads every './' word."""
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks(command=f'bash "{SCRIPT}" ./src')})
    results = run_public_plugin_validation(root, checks="schema,quality")
    assert fired(results[0].metadata["plugin_quality"]) == {}
    outside = [finding for finding in results[0].findings if finding.check_name == "plugin_hook_outside_root"]
    assert len(outside) == 1 and "./src" in outside[0].message


def test_unwrapped_hooks_file_named_by_the_manifest_is_left_out_and_inline_hooks_still_count(tmp_path):
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("efficiency:\n  context_cost_high:\n    max_tokens: 5\n", encoding="utf-8")
    handler = {"type": "command", "command": "echo Formatting guidance for source files", "timeout": 5}
    events = {"PreToolUse": [{"hooks": [handler]}], "UserPromptSubmit": [{"hooks": [handler]}]}
    minimal = {"commands/format.md": None, "agents/reviewer.md": None, "hooks/hooks.json": None}
    declared = {CLAUDE: {**MANIFEST, "hooks": "./config/hooks.json"}, "config/hooks.json": events}
    assert set(fired(score(plugin(tmp_path / "declared", **minimal, **declared), config))) == {"hooks_file_unwrapped"}
    # Inline manifest hooks need no wrapper: Claude Code loads them, so they still count.
    inline = plugin(tmp_path / "inline", **minimal, **{CLAUDE: {**MANIFEST, "hooks": events}})
    assert set(fired(score(inline, config))) == {"hook_matcher_broad", "context_cost_high"}


def test_whole_points_that_leave_exactly_the_minimum_meet_it(tmp_path):
    """8 correctness and 48 efficiency points leave 90; summed as floats the total is 89.99999999999999."""
    command_hooks = hooks("PreToolUse", command="scripts/fmt.sh", matcher="*")
    root = plugin(tmp_path / "plugin", **{"hooks/hooks.json": command_hooks})
    config = tmp_path / "plugin-quality.yaml"
    config.write_text(
        "correctness:\n  hook_without_plugin_root:\n    points: 8\n"
        "efficiency:\n  hook_matcher_broad:\n    points: 48\n",
        encoding="utf-8",
    )
    results = run_public_plugin_validation(root, checks="schema,quality", min_score=90, plugin_quality_config=config)
    block = results[0].metadata["plugin_quality"]
    assert (block["overall_score"], block["grade"], block["meets_min_score"]) == (90.0, "A", True)
    assert results[0].passed and not results[0].gate_failures


@pytest.mark.parametrize(
    "manifest", [".codex-plugin/plugin.json", ".cursor-plugin/plugin.json", "openclaw.plugin.json"]
)
def test_hook_rules_are_not_applicable_to_other_clients(tmp_path, manifest):
    data = {**MANIFEST, "id": "demo-tools"} if manifest.startswith("openclaw") else MANIFEST
    bad_hooks = {"PreToolUse": [{"hooks": [{"type": "command", "command": "scripts/fmt.sh"}]}]}
    block = score(plugin(tmp_path, **{CLAUDE: None, manifest: data, "hooks/hooks.json": bad_hooks}))
    assert set(HOOK_RULES) <= set(block["not_applicable"])
    assert not set(HOOK_RULES) & set(fired(block))
    assert ("author_missing" in block["not_applicable"]) is manifest.startswith("openclaw")
    assert block["manifest"] == manifest


def test_score_is_deterministic_and_needs_no_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The plugin quality score tried to open a network connection")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    root = plugin(tmp_path, **{"hooks/hooks.json": hooks("PreToolUse", command="scripts/fmt.sh", matcher=None)})
    first, second = score(root), score(root)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert str(tmp_path) not in json.dumps(first)


def test_custom_config_overlays_the_packaged_rules(tmp_path):
    root = plugin(tmp_path / "plugin", **{"README.md": None, CLAUDE: {**MANIFEST, "name": "acme-tools"}})
    config = tmp_path / "plugin-quality.yaml"
    config.write_text(
        "discoverability:\n  readme_missing:\n    points: 0\n"
        "correctness:\n  name_reserved:\n    points: 7\n    terms: [acme]\n",
        encoding="utf-8",
    )
    block = score(root, config)
    assert fired(block) == {"name_reserved": ("correctness", 7, "warning")}
    assert block["config"]["source"] == "custom" and block["config"]["file"] == "plugin-quality.yaml"
    packaged, provenance = load_plugin_quality_config_with_provenance()
    custom, custom_provenance = load_plugin_quality_config_with_provenance(config)
    assert custom["correctness"]["name_reserved"]["message"] == packaged["correctness"]["name_reserved"]["message"]
    assert custom["efficiency"] == packaged["efficiency"]
    assert custom_provenance["digest"] != provenance["digest"] == score(root)["config"]["digest"]
    # The skill config and the plugin config are separate files with separate digests.
    assert provenance["digest"] != load_quality_config_with_provenance()[1]["digest"]


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("security: {}\n", "unknown key(s) in top level: security"),
        ("correctness:\n  name_length:\n    points: 1\n", "unknown key(s) in correctness: name_length"),
        (
            "efficiency:\n  hook_matcher_broad:\n    point: 1\n",
            "unknown key(s) in efficiency.hook_matcher_broad: point",
        ),
        ("reliability:\n  hook_timeout_missing:\n    points: -1\n", "points must be a non-negative number"),
        ("discoverability:\n  description_short:\n    min_chars: 0\n", "min_chars must be a positive integer"),
        ("- correctness\n", "top level must be a mapping"),
    ],
)
def test_invalid_config_is_a_usage_error(tmp_path, text, problem):
    config = tmp_path / "plugin-quality.yaml"
    config.write_text(text, encoding="utf-8")
    with pytest.raises(QualityConfigError, match=re.escape(problem)):
        load_plugin_quality_config_with_provenance(config)
    result = CliRunner().invoke(
        cli, ["validate", str(plugin(tmp_path / "plugin")), "--plugin-quality-config", str(config)]
    )
    assert result.exit_code == 2
    assert "Invalid value for '--plugin-quality-config'" in result.output and problem in result.output


@pytest.mark.parametrize(
    ("skills", "extra"),
    [((".",), []), (("first", "second"), []), (("first", "second"), ["--workers", "2"])],
    ids=["skill", "catalog", "parallel-catalog"],
)
def test_validate_refuses_the_option_for_a_skill_or_a_catalog(tmp_path, skills, extra):
    """The file holds the rules for a plugin's own parts, and no skill run reads it, so it is refused up front."""
    target, reports = tmp_path / "target", tmp_path / "reports"
    for name in skills:
        (target / name).mkdir(parents=True)
        text = SKILL.replace("name: demo", f"name: {(target / name).resolve().name}")
        (target / name / "SKILL.md").write_text(text, encoding="utf-8")
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("discoverability:\n  readme_missing:\n    points: 0\n", encoding="utf-8")
    command = ["validate", str(target), "--tiers", "1", "--no-llm", "--checks", "quality", "-r", "json"]

    result = CliRunner().invoke(cli, [*command, "-o", str(reports), "--plugin-quality-config", str(config), *extra])

    output = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", result.output).split())
    assert result.exit_code == 2, result.output
    assert "--plugin-quality-config requires a plugin target (--type plugin)" in output
    assert "takes --quality-config" in output
    assert not reports.exists()
    # The library entry point refuses the file as well instead of dropping it.
    with pytest.raises(ValueError, match="plugin quality config requires a plugin target"):
        run_validation(target / skills[0], checks="quality", plugin_quality_config=config)


def low_scoring_plugin(root: Path) -> Path:
    """A plugin that Tier 1 passes, with a failing grade and an error rule in its own score."""
    bare = "Do the work.\n"
    return plugin(
        root,
        **{
            CLAUDE: {"name": "claude-demo"},
            "README.md": None,
            "hooks/hooks.json": {"PreToolUse": [{"hooks": [{"type": "command", "command": "exit 0"}]}]},
            "agents/reviewer.md": AGENT.replace("changes.", "changes. " * 3000),
            "commands/format.md": bare,
            "commands/lint.md": bare,
            "commands/test.md": bare,
            "skills/demo/SKILL.md": SKILL,
        },
    )


def test_score_is_report_only_and_separate_from_bundled_skill_scores(tmp_path):
    root = low_scoring_plugin(tmp_path)
    results = run_public_plugin_validation(root, checks="schema,quality", min_score=60)
    schema_only = run_public_plugin_validation(root, checks="schema")
    block = results[0].metadata["plugin_quality"]
    assert block["grade"] in {"D", "F"} and block["error_rules"] == ["hooks_file_unwrapped"]
    assert block["min_score"] == 60 and block["meets_min_score"] is (block["overall_score"] >= 60)
    # Nothing but the score block differs from a run without the quality check.
    assert all(result.passed and not result.gate_failures for result in results)
    assert not any("plugin_quality" in result.metadata for result in schema_only)
    assert [(f.check_name, f.severity) for f in results[0].findings] == [
        (f.check_name, f.severity) for f in schema_only[0].findings
    ]
    assert not any("quality" in finding.check_name for finding in results[0].findings)

    # The bundled skill keeps the score, and the issue shape, of a standalone skill run.
    skill = next(result.metadata["quality_scores"] for result in results if result.metadata.get("quality_scores"))
    standalone = QualityScoreValidator(min_score=60).validate(root / "skills/demo").metadata["quality_scores"]
    assert skill == standalone
    skill_issues = [issue for entry in skill["dimensions"].values() for issue in entry["issues"]]
    assert skill_issues and all(
        set(issue) == {"severity", "message", "suggestion", "deduction"} for issue in skill_issues
    )

    report = json.loads(render_plugin_static_reports(results, reporters=[JSONReporter()])["json"])
    assert report["overall_passed"] is True
    assert report["plugin_quality"] == block
    assert set(block) == {
        "scope",
        "plugin_name",
        "manifest",
        "manifest_type",
        "overall_score",
        "grade",
        "error_rules",
        "dimensions",
        "not_applicable",
        "gating",
        "min_score",
        "meets_min_score",
        "config",
    }
    assert [entry["skill_name"] for entry in report["quality_summary"]] == ["demo"]
    schema_only_report = render_plugin_static_reports(schema_only, reporters=[JSONReporter()])["json"]
    assert "plugin_quality" not in json.loads(schema_only_report)


def test_score_is_shown_in_the_static_plugin_section_and_the_tier1_panel(tmp_path):
    results = run_public_plugin_validation(low_scoring_plugin(tmp_path), checks="schema,quality")
    block = results[0].metadata["plugin_quality"]
    payload = project_plugin_static(results).payload()
    section = next(section for section in payload["sections"] if section["key"] == "quality_score")
    assert section["title"] == "Plugin quality score (report-only)"
    assert section["notes"][0].startswith(f"Score {block['overall_score']}/100, grade {block['grade']}; correctness ")
    assert "Bundled skills keep their own quality score" in section["notes"][1]
    assert {row[1] for row in section["rows"]} == set(fired(block))
    assert payload["status"] == "passed"
    assert build_plugin_evidence(static=payload)["static"] is not None

    _passed, rows = summarize_tier1(results)
    row = next(row for row in rows if row.label == "plugin")
    assert "".join(text for text, _style in row.segments) == (
        f"{block['grade']}  {block['overall_score']:.1f} / 100  plugin's own parts, report-only"
    )


def test_validate_exits_zero_for_a_low_scoring_plugin_and_reports_the_score(tmp_path):
    root, reports = low_scoring_plugin(tmp_path / "plugin"), tmp_path / "reports"
    config = tmp_path / "plugin-quality.yaml"
    config.write_text("correctness:\n  hooks_file_unwrapped:\n    points: 100\n", encoding="utf-8")
    command = ["validate", str(root), "--tiers", "1", "--checks", "schema,quality", "-r", "json,markdown"]
    result = CliRunner().invoke(cli, [*command, "-o", str(reports), "--plugin-quality-config", str(config)])
    assert result.exit_code == 0, result.output
    report = json.loads(next(reports.glob("*.json")).read_text(encoding="utf-8"))
    assert report["overall_passed"] is True
    quality = report["plugin_quality"]
    assert quality["grade"] == "F" and quality["meets_min_score"] is False and quality["gating"] == "report_only"
    assert quality["dimensions"]["correctness"]["score"] == 0.0 and quality["config"]["source"] == "custom"
    assert "Plugin quality score (report-only)" in json.dumps(report["plugin_static"])
    assert "### Plugin quality score (report-only)" in next(reports.glob("*.md")).read_text(encoding="utf-8")
