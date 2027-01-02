# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public plugin HarnessCheck paths, prerequisites and report integration."""

import json
import os
from io import StringIO
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator.cli import cli
from skillevaluator.harness.evaluation import evaluate_target
from skillevaluator.harness.overlay import load_profiles
from skillevaluator.harness.report import harness_block, harness_note, run_harness_check
from skillevaluator.models.result import Severity
from skillevaluator.tier1.commands import DEFAULT_CHECKS, emit_reports, run_validation
from skillevaluator.validators.harness import HarnessValidator
from skillevaluator.validators.policy import ValidationPolicy


def _skill(root: Path, name: str = "demo", *, fields: str = "", body: str = "Instructions.\n") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Use when testing {name}.\n{fields}---\n{body}", encoding="utf-8"
    )
    return root


def _plugin(root: Path, manifest: str = ".claude-plugin/plugin.json", *, skills: bool = True) -> Path:
    source = root / manifest
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"name": root.name, "version": "1.0.0"}), encoding="utf-8")
    if skills:
        _skill(root / "skills" / "demo")
    return root


def _plugin_rows(block):
    return [row for rows in block.values() for row in rows if row["artifact_type"] == "plugin"]


def test_harness_note_does_not_claim_loading_for_unassessed_plugin():
    block = {
        "plugin.json": [
            {"artifact_type": "plugin", "harness": "hermes", "status": "degraded", "coverage": "unassessed"}
        ]
    }
    assert harness_note(block) == "plugin needs further assessment in hermes"


def test_harness_note_separates_assessed_degradation_and_conditional_delivery():
    block = {
        "plugin.json": [
            {"artifact_type": "plugin", "harness": "hermes", "status": "degraded", "coverage": "partial"},
            {"artifact_type": "plugin", "harness": "opencode", "status": "not_loaded", "coverage": "partial"},
        ],
        "child": [
            {
                "artifact_type": "skill",
                "harness": "codex",
                "status": "degraded",
                "coverage": "assessed",
                "delivery_status": "conditional",
            }
        ],
        "standalone": [
            {"artifact_type": "skill", "harness": "claude-code", "status": "degraded", "coverage": "assessed"}
        ],
    }
    assert harness_note(block) == (
        "plugin won't load in opencode · skill loads degraded in claude-code · "
        "2 artifacts need further assessment in codex, hermes"
    )


def test_harness_note_counts_manifest_and_default_layout_as_one_package(tmp_path: Path):
    plugin = _plugin(tmp_path / "example", ".codex-plugin/plugin.json", skills=False)
    manifest = plugin / ".codex-plugin/plugin.json"
    manifest.write_text(json.dumps({"name": "example", "skills": "./alternate"}))
    child = _skill(plugin / "alternate" / "demo")
    loose = _skill(tmp_path / "loose", "loose")

    block = evaluate_target(tmp_path, load_profiles("claude-code,pi"))
    assert block[str(plugin)][0]["status"] == "not_loaded"
    assert block[str(manifest)][0]["status"] == "not_loaded"
    assert block[str(child)][0]["delivery_status"] == "blocked"
    assert all(row["status"] == "loads" for row in block[str(loose)])
    assert harness_note(block) == "2 artifacts won't load in claude-code, pi"


@pytest.mark.parametrize("as_manifest", [False, True])
def test_standalone_validator_and_tier1_have_identical_plugin_records(tmp_path: Path, as_manifest: bool):
    root = _plugin(tmp_path / "example")
    target = root / ".claude-plugin/plugin.json" if as_manifest else root
    block = run_harness_check(target, "all", None, console=Console(file=StringIO()))
    results = run_validation(target, content_type="plugin", checks="harness")

    assert {result.validator_name for result in results} == {
        "Plugin Schema & Component Checks",
        "Harness Compatibility",
    }
    assert block == harness_block(results) == harness_block([HarnessValidator().validate(target)])
    assert len(_plugin_rows(block)) == len(load_profiles())
    assert all(Path(source).exists() and "(plugin)" not in source for source in block)
    assert all(Path(row["source_path"]).is_file() for rows in block.values() for row in rows)
    harness_result = next(result for result in results if result.validator_name == "Harness Compatibility")
    assert all(finding.category == "HARNESS" for finding in harness_result.findings)


def test_parent_rejection_is_separate_from_child_content_status(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    rows = HarnessValidator("hermes").validate(root).metadata["harness_compatibility"]
    parent = _plugin_rows(rows)[0]
    child = rows[str(root / "skills/demo")][0]

    assert parent["status"] == "not_loaded"
    assert child["status"] == "not_loaded"
    assert child["skill_content_status"] == "loads"
    assert child["parent_plugin"] == str(root)
    assert child["requires_plugin_load"] is True
    assert any(finding["id"] == "HARNESS-PLUGIN-PREREQUISITE" for finding in child["findings"])


def test_plugin_counts_deduplicate_target_specific_manifest_sources(tmp_path: Path):
    root = _plugin(tmp_path / "portable", "plugin.json")
    manifest = root / "plugin.json"
    manifest.write_text(
        json.dumps({"name": "portable", "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"}),
        encoding="utf-8",
    )
    result = HarnessValidator("claude-code,codex").validate(root)
    block = result.metadata["harness_compatibility"]
    # Claude uses the default layout, while Codex selects the portable
    # manifest. Keep both source identities, but count their package once.
    assert block[str(root)][0]["harness"] == "claude-code"
    assert block[str(manifest)][0]["harness"] == "codex"
    assert len(block) == 3
    detail = next(item for item in result.success_details if item.check_name == "harness_profile_evaluation")
    assert detail.metadata["plugins_evaluated"] == 1
    assert detail.metadata["skills_evaluated"] == 1
    assert detail.metadata["artifacts_evaluated"] == 2
    assert detail.metadata["evaluations_performed"] == 4
    assert detail.message == "Completed 4 harness profile evaluation(s) across 2 artifact(s)."


def test_effective_component_selection_differs_by_harness(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    _skill(root / "custom" / "declared", "declared")
    (root / ".claude-plugin/plugin.json").write_text(
        json.dumps({"name": "example", "skills": "./custom"}), encoding="utf-8"
    )
    block = evaluate_target(root, load_profiles("claude-code,codex"))

    # Claude supplements the default skills folder; Codex's accepted declaration replaces it.
    assert {row["harness"] for row in block[str(root / "skills/demo")]} == {"claude-code"}
    assert {row["harness"] for row in block[str(root / "custom/declared")]} == {"claude-code", "codex"}
    assert block[str(root / "custom/declared")][1]["catalog"]["size"] == 1


def test_same_named_skills_in_separate_plugins_do_not_share_catalog(tmp_path: Path):
    first = _plugin(tmp_path / "a")
    second = _plugin(tmp_path / "b")
    block = evaluate_target(tmp_path, load_profiles("claude-code"))

    assert len(_plugin_rows(block)) == 2
    for root in (first, second):
        child = block[str(root / "skills/demo")][0]
        assert child["catalog"]["size"] == 1
        assert not any(finding["id"] == "CC-PRECEDENCE" for finding in child["findings"])


def test_plugin_only_target_still_runs_default_harness_check(tmp_path: Path):
    root = _plugin(tmp_path / "empty", skills=False)
    other_checks = ",".join(check for check in DEFAULT_CHECKS if check not in {"schema", "harness"})
    results = run_validation(root, content_type="plugin", skip=other_checks)
    evaluated = [result for result in results if not result.metadata.get("skipped")]

    assert {"Plugin Schema & Component Checks", "Harness Compatibility"} <= {
        result.validator_name for result in evaluated
    }
    assert len(_plugin_rows(harness_block(evaluated))) == len(load_profiles())
    assert "plugin" in harness_note(harness_block(evaluated))


def test_skip_harness_remains_recorded_for_plugin(tmp_path: Path):
    results = run_validation(_plugin(tmp_path / "example"), content_type="plugin", checks="harness", skip="harness")
    result = next(result for result in results if result.validator_name == "Harness Compatibility")
    assert result.metadata["skipped_by_user"] is True
    assert not harness_block(results)


@pytest.mark.parametrize("target_kind", ["codex-directory", "codex-manifest", "collection"])
def test_public_harness_only_route_keeps_plugin_context(tmp_path: Path, target_kind: str):
    root = _plugin(tmp_path / "inputs" / "example", ".codex-plugin/plugin.json")
    target = root
    if target_kind == "codex-manifest":
        target = root / ".codex-plugin/plugin.json"
    elif target_kind == "collection":
        _plugin(root.parent / "second", skills=False)
        target = root.parent
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(target),
            "--tiers",
            "1",
            "--checks",
            "harness",
            "--harness",
            "codex",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(next(output.glob("*.json")).read_text())
    assert len(_plugin_rows(report["harness_compatibility"])) == (2 if target_kind == "collection" else 1)
    assert len(report["results"]) == (1 if target_kind == "collection" else 2)


def test_standalone_does_not_run_skill_schema_on_plugin_records(tmp_path: Path):
    root = _plugin(tmp_path / "empty", skills=False)
    result = CliRunner().invoke(cli, ["harness-check", str(root), "--harness", "claude-code"])
    assert result.exit_code == 0, result.output
    assert "Plugin compatibility" in result.output
    assert "Tier 1 schema also fails" not in result.output


def test_plugin_child_configuration_is_forwarded_without_installed_root_checks(tmp_path: Path):
    root = _plugin(tmp_path / ".agents/skills/example")
    _skill(root / "skills/demo", fields="allowed-tools: Read\n")
    result = HarnessValidator("claude-code", config={"headless": True}).validate(root)
    child = result.metadata["harness_compatibility"][str(root / "skills/demo")][0]
    ids = {finding["id"] for finding in child["findings"]}
    assert "CC-ALLOWED-TOOLS-HEADLESS" in ids
    assert "CC-ROOT" not in ids
    assert "CC-GROUPING" not in ids


def test_bundled_claude_skill_skips_installed_only_dollar_substitution(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    bundled = _skill(root / "skills/demo", body="Costs $4.00.\n")
    standalone = _skill(tmp_path / "standalone", body="Costs $4.00.\n")
    plugin_result = HarnessValidator("claude-code").validate(root)
    skill_result = HarnessValidator("claude-code").validate(standalone)
    child = plugin_result.metadata["harness_compatibility"][str(bundled)][0]

    assert child["skill_content_status"] == "loads"
    assert "CC-DOLLAR-N" not in {finding["id"] for finding in child["findings"]}
    assert "CC-DOLLAR-N" in {finding.check_name for finding in skill_result.findings}


def test_plugin_child_resource_links_are_unassessed_without_external_reads(tmp_path: Path, monkeypatch):
    from skillevaluator.harness import evaluation

    root = _plugin(tmp_path / "example")
    resource = tmp_path / "outside.txt"
    resource.write_text("must not be read", encoding="utf-8")
    original_facts = evaluation.plugin_facts

    def change_after_discovery(path, **kwargs):
        facts = original_facts(path, **kwargs)
        (root / "skills/demo/resource.txt").symlink_to(resource)
        return facts

    # A component admitted by discovery must still be refused if a resource
    # changes to a link before the snapshot is made.
    monkeypatch.setattr(evaluation, "plugin_facts", change_after_discovery)
    result = HarnessValidator("claude-code").validate(root)
    child = result.metadata["harness_compatibility"][str(root / "skills/demo")][0]

    assert child["skill_content_status"] == "unassessed"
    assert child["coverage"] == "unassessed"
    assert child["status"] != "loads"
    assert any(finding["id"] == "HARNESS-COVERAGE" for finding in child["findings"])


def test_cli_plugin_alias_does_not_bypass_safe_admission(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    output = tmp_path / "harness.json"
    result = CliRunner().invoke(cli, ["harness-check", str(alias), "--harness", "claude-code", "--json", str(output)])
    assert result.exit_code == 0, result.output
    block = json.loads(output.read_text())["harness_compatibility"]
    assert block == harness_block([HarnessValidator("claude-code").validate(alias)])
    assert all(row["status"] != "loads" for row in _plugin_rows(block))


@pytest.mark.parametrize("parent", ["missing", "a-file"])
def test_harness_check_reports_an_unwritable_json_path(tmp_path: Path, parent: str):
    skill = _skill(tmp_path / "demo")
    (tmp_path / "a-file").write_text("", encoding="utf-8")
    output = tmp_path / parent / "harness.json"
    result = CliRunner().invoke(cli, ["harness-check", str(skill), "--harness", "codex", "--json", str(output)])

    assert result.exit_code == 1
    # The report is still printed before the error.
    assert "1 of 1 load" in result.output.partition("Error: ")[0]
    assert "Error: Cannot write harness compatibility JSON to " in result.output
    assert str(output) in result.output
    assert "Traceback" not in result.output
    assert not output.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows file names cannot contain a newline")
def test_harness_check_escapes_line_breaks_in_json_path_error(tmp_path: Path):
    skill = _skill(tmp_path / "demo")
    output = tmp_path / "missing\ndir" / "harness.json"
    result = CliRunner().invoke(cli, ["harness-check", str(skill), "--harness", "codex", "--json", str(output)])

    assert result.exit_code == 1
    assert "missing\\ndir" in result.output
    assert "missing\ndir" not in result.output


def test_validate_plugin_alias_preserves_lexical_harness_target(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(alias),
            "--tiers",
            "1",
            "--checks",
            "harness",
            "--harness",
            "claude-code",
            "--no-dedup",
            "-r",
            "json",
            "-o",
            str(output),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "No supported manifest could be safely located" in result.output
    block = json.loads(next(output.glob("*.json")).read_text())["harness_compatibility"]
    assert block == harness_block([HarnessValidator("claude-code").validate(alias)])


def test_parent_component_limitations_keep_child_delivery_conditional(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    block = evaluate_target(
        root, [{"harness": "claude-code", "rules": [], "plugin": {"components": {"skills": "not_observed"}}}]
    )
    child = block[str(root / "skills/demo")][0]
    assert child["skill_content_status"] == "loads"
    assert child["parent_plugin_status"] == "degraded"
    assert child["delivery_status"] == "conditional"
    assert child["status"] == "degraded"


def test_profile_without_plugin_rules_cannot_claim_child_delivery(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    block = evaluate_target(root, [{"harness": "claude-code", "rules": []}])
    assert _plugin_rows(block)[0]["coverage"] == "unassessed"
    child = block[str(root / "skills/demo")][0]
    assert child["skill_content_status"] == "loads"
    assert child["parent_plugin_coverage"] == "unassessed"
    assert child["status"] == "degraded"


def test_custom_profiles_and_empty_profile_directory(tmp_path: Path):
    root = _plugin(tmp_path / "example", skills=False)
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    for command in ("harness-check", "validate"):
        args = [command, str(root), "--harness-profiles", str(profiles)]
        if command == "validate":
            args += ["--tiers", "1", "--checks", "harness", "-r", "cli"]
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 2
        assert "No harness profiles" in result.output
    (profiles / "example.yaml").write_text(
        "harness: example\nverified: {version: '1', date: '2026-11-21'}\nrules: []\n"
        "plugin:\n  rules:\n    - {id: EX-PLUGIN, when: always, effect: not_loaded, message: Custom refusal}\n",
        encoding="utf-8",
    )
    result = HarnessValidator("example", profiles).validate(root)
    assert {finding.check_name for finding in result.findings} == {"EX-PLUGIN", "PLUGIN-TARGET-UNASSESSED"}


def test_harness_check_with_version_reports_empty_profile_directory(tmp_path: Path):
    skill = _skill(tmp_path / "demo")
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    result = CliRunner().invoke(
        cli,
        ["harness-check", str(skill), "--harness-profiles", str(profiles), "--harness-version", "codex=1.0"],
    )

    assert result.exit_code == 2
    assert (
        f"Error: Invalid value for --harness-profiles: No harness profiles (*.yaml) found in {profiles}"
        in result.output
    )
    assert "choose from" not in result.output


def test_reports_keep_actual_plugin_locations_and_honor_policy(tmp_path: Path):
    root = _plugin(tmp_path / "example", skills=False)
    results = run_validation(root, content_type="plugin", checks="harness", harness="hermes")
    assert results[0].passed
    policy = ValidationPolicy(severity_overrides={"HARNESS.*": Severity.HIGH})
    output = tmp_path / "reports"
    output.mkdir()
    assert not emit_reports(
        results,
        report_formats=("json", "html", "sarif"),
        output_dir=output,
        basename="compatibility",
        target_path=str(root),
        scan_root=root,
        policy=policy,
        announce_paths=False,
    )
    sarif = json.loads((output / "compatibility.sarif.json").read_text())
    findings = sarif["runs"][0]["results"]
    assert findings
    assert all(item["level"] == "error" for item in findings)
    assert all(item["properties"]["metadata"]["artifact_type"] == "plugin" for item in findings)
    assert all(
        item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"].endswith("plugin.json") for item in findings
    )
    html = (output / "compatibility.html").read_text()
    assert "HM-PLUGIN-FORMAT" in html
    assert "Hermes installs Agent Plugins v1" in html


@pytest.mark.parametrize("harnesses", ["codex", "claude-code,codex"])
def test_snapshot_reads_only_components_selected_for_each_harness(tmp_path: Path, harnesses: str):
    root = _plugin(tmp_path / "example")
    good = _skill(root / "custom/good", "good")
    (root / ".claude-plugin/plugin.json").write_text(
        json.dumps({"name": "example", "skills": "./custom"}), encoding="utf-8"
    )
    outside = tmp_path / "outside.txt"
    outside.write_text("not a selected resource", encoding="utf-8")
    (root / "skills/demo/reference.txt").symlink_to(outside)

    block = evaluate_target(root, load_profiles(harnesses))
    codex = next(row for row in block[str(good)] if row["harness"] == "codex")
    assert codex["skill_content_status"] == "loads"
    assert codex["coverage"] == "assessed"


def test_child_rejection_remains_blocked_when_parent_delivery_is_conditional(tmp_path: Path):
    root = _plugin(tmp_path / "example")
    block = evaluate_target(
        root,
        [
            {
                "harness": "claude-code",
                "rules": [{"id": "CHILD-REJECT", "when": "always", "effect": "not_loaded", "message": "Rejected"}],
                "plugin": {"components": {"skills": "not_observed"}},
            }
        ],
    )
    child = block[str(root / "skills/demo")][0]
    assert child["parent_plugin_status"] == "degraded"
    assert child["skill_content_status"] == "not_loaded"
    assert child["delivery_status"] == "blocked"


@pytest.mark.parametrize("continue_on_failure", [False, True])
def test_public_plugin_harness_obeys_fail_fast(tmp_path: Path, continue_on_failure: bool):
    root = _plugin(tmp_path / "example")
    (root / ".claude-plugin/plugin.json").write_text("{invalid", encoding="utf-8")
    progress = []
    results = run_validation(
        root,
        content_type="plugin",
        checks="harness",
        harness="claude-code",
        fail_fast=True,
        continue_on_failure=continue_on_failure,
        on_check=progress.append,
    )
    assert bool(harness_block(results)) is continue_on_failure
    assert ("harness" in progress) is continue_on_failure
    assert not results[0].passed


def test_public_plugin_forwards_custom_harness_profiles(tmp_path: Path):
    root = _plugin(tmp_path / "example", skills=False)
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "claude-code.yaml").write_text(
        "harness: claude-code\nrules: []\nplugin:\n  rules:\n"
        "    - {id: CUSTOM-REFUSAL, when: always, effect: not_loaded, message: Custom refusal}\n",
        encoding="utf-8",
    )
    results = run_validation(
        root, content_type="plugin", checks="harness", harness="claude-code", harness_profiles=profiles
    )
    assert any(finding.check_name == "CUSTOM-REFUSAL" for result in results for finding in result.findings)
    assert {row["harness"] for rows in harness_block(results).values() for row in rows} == {"claude-code"}


@pytest.mark.parametrize("target_kind", ["native", "collection"])
@pytest.mark.parametrize("selection", ["harness", "schema,harness", "default", "skipped-extra"])
def test_tier1_selection_preserves_plugin_scope(tmp_path: Path, target_kind: str, selection: str):
    root = _plugin(
        tmp_path / "inputs/example", "plugin.yaml" if target_kind == "native" else ".claude-plugin/plugin.json"
    )
    target = root if target_kind == "native" else root.parent
    output = tmp_path / "reports"
    options = ["--checks", selection]
    if selection == "default":
        options = ["--skip", ",".join(check for check in DEFAULT_CHECKS if check not in {"schema", "harness"})]
    elif selection == "skipped-extra":
        options = ["--checks", "harness,version", "--skip", "version"]
    result = CliRunner().invoke(
        cli,
        ["validate", str(target), "--tiers", "1", "--harness", "hermes", "-r", "json", "-o", str(output), *options],
    )

    assert result.exit_code == (1 if selection in {"schema,harness", "default"} else 0), result.output
    reports = list(output.glob("*.json"))
    assert len(reports) == 1, result.output
    report = json.loads(reports[0].read_text())
    block = report["harness_compatibility"]
    if selection in {"schema,harness", "default"}:
        schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
        assert schema["passed"] is False
        assert any(finding["check_name"] == "body_heading" for finding in schema["findings"])
    assert block == HarnessValidator("hermes").validate(target.resolve()).metadata["harness_compatibility"]
    assert _plugin_rows(block)
    if target_kind == "collection":
        child = block[str(root.resolve() / "skills/demo")][0]
        assert child["parent_plugin_status"] == child["status"] == "not_loaded"
        assert child["skill_content_status"] == "loads"


@pytest.mark.parametrize("target_kind", ["native", "collection"])
@pytest.mark.parametrize("tiers", ["1,2", "1,3"])
def test_mixed_tiers_refuse_orphaned_plugin_skill_catalog(tmp_path: Path, target_kind: str, tiers: str):
    root = _plugin(
        tmp_path / "inputs/example", "plugin.yaml" if target_kind == "native" else ".claude-plugin/plugin.json"
    )
    target = root if target_kind == "native" else root.parent
    result = CliRunner().invoke(
        cli, ["validate", str(target), "--tiers", tiers, "--checks", "schema,harness", "-r", "cli"]
    )
    assert result.exit_code == 1
    assert "cannot preserve the parent plugin context" in result.output
    assert "--tiers 1" in result.output


@pytest.mark.parametrize("selection", ["skip-harness", "without-harness", "plain-skills"])
def test_plugin_scope_guard_preserves_other_catalog_routes(tmp_path: Path, monkeypatch, selection: str):
    from importlib import import_module

    cli_module = import_module("skillevaluator.cli")
    root = _plugin(tmp_path / "inputs/example")
    target = root.parent
    options = ["--checks", "schema,harness"]
    if selection == "skip-harness":
        options += ["--skip", "harness"]
    elif selection == "without-harness":
        options = ["--checks", "schema"]
    else:
        (root / ".claude-plugin/plugin.json").unlink()
    calls = []
    monkeypatch.setattr(cli_module, "_validate_catalog", lambda *_args, **kwargs: calls.append(kwargs))
    result = CliRunner().invoke(
        cli, ["validate", str(target), "--tiers", "1,2", "-r", "cli", "-o", str(tmp_path / "reports"), *options]
    )
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0]["skill_dirs"] == [root.resolve() / "skills/demo"]


def test_refused_collection_discovery_does_not_fan_out_loose_skills(tmp_path: Path):
    root = _plugin(tmp_path / "inputs/example")
    (root.parent / "unsafe").symlink_to(root, target_is_directory=True)
    result = CliRunner().invoke(
        cli, ["validate", str(root.parent), "--tiers", "1,2", "--checks", "schema,harness", "-r", "cli"]
    )
    assert result.exit_code == 1
    assert "Target discovery is incomplete" in result.output


@pytest.mark.parametrize("checks", ["harness", "schema,harness"])
def test_refused_static_collection_retains_unassessed_report(tmp_path: Path, checks: str):
    root = _plugin(tmp_path / "inputs/example")
    (root.parent / "unsafe").symlink_to(root, target_is_directory=True)
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        ["validate", str(root.parent), "--tiers", "1", "--checks", checks, "-r", "json", "-o", str(output)],
    )
    assert result.exit_code in (0, 1), result.output
    report = json.loads(next(output.glob("*.json")).read_text())
    rows = [row for rows in report["harness_compatibility"].values() for row in rows]
    assert rows and all(row["artifact_type"] == "collection" and row["coverage"] == "unassessed" for row in rows)


def test_static_plugin_collection_still_validates_malformed_member_schema(tmp_path: Path):
    root = _plugin(tmp_path / "inputs/example")
    (root / "skills/demo/SKILL.md").write_text("---\nname: [invalid\n---\n# Example\n")
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        ["validate", str(root.parent), "--tiers", "1", "--checks", "schema,harness", "-r", "json", "-o", str(output)],
    )
    assert result.exit_code == 1, result.output
    report = json.loads(next(output.glob("*.json")).read_text())
    schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
    assert schema["passed"] is False
    finding = next(finding for finding in schema["findings"] if finding["check_name"] == "yaml_syntax")
    assert finding["file_path"].endswith("skills/demo/SKILL.md")
    assert finding["metadata"]["artifact_path"] == str(root.resolve() / "skills/demo/SKILL.md")


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.yml"])
def test_native_manifest_file_keeps_package_checks(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "example", manifest)
    (root / "skills/demo/SKILL.md").write_text("---\nname: [invalid\n---\n# Example\n")
    reports = []
    for name, target in (("directory", root), ("manifest", root / manifest)):
        output = tmp_path / name
        result = CliRunner().invoke(
            cli,
            [
                "validate",
                str(target),
                "--tiers",
                "1",
                "--checks",
                "schema,quality,version,harness",
                "--harness",
                "hermes",
                "-r",
                "json",
                "-o",
                str(output),
            ],
        )
        assert result.exit_code == 1, result.output
        report = json.loads(next(output.glob("*.json")).read_text())
        schema = next(row for row in report["results"] if row["validator"] == "Schema & Repository Governance")
        assert schema["passed"] is False
        assert any(finding["check_name"] == "yaml_syntax" for finding in schema["findings"])
        assert not any(row.get("skipped") for row in report["results"])
        reports.append(report)
    assert reports[0]["harness_compatibility"] == reports[1]["harness_compatibility"]
    assert [(row["validator"], row["passed"]) for row in reports[0]["results"]] == [
        (row["validator"], row["passed"]) for row in reports[1]["results"]
    ]


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.yml"])
@pytest.mark.parametrize("tiers", ["1,2", "1,3"])
def test_native_manifest_file_obeys_mixed_tier_guard(tmp_path: Path, manifest: str, tiers: str):
    root = _plugin(tmp_path / "example", manifest)
    result = CliRunner().invoke(
        cli, ["validate", str(root / manifest), "--tiers", tiers, "--checks", "schema,harness", "-r", "cli"]
    )
    assert result.exit_code == 1
    assert "cannot preserve the parent plugin context" in result.output


@pytest.mark.parametrize("manifest", ["plugin.yaml", "plugin.yml"])
def test_native_manifest_and_directory_share_implicit_tier_defaults(tmp_path: Path, manifest: str):
    root = _plugin(tmp_path / "example", manifest)
    for target in (root, root / manifest):
        result = CliRunner().invoke(cli, ["validate", str(target), "--no-dedup", "--checks", "harness", "-r", "cli"])
        assert result.exit_code == 1, result.output
        assert "cannot preserve the parent plugin context" in result.output


def test_native_manifest_beside_public_manifest_uses_public_package_checks(tmp_path: Path):
    root = _plugin(tmp_path / "example", skills=False)
    (root / "plugin.yaml").write_text("name: example\n")
    output = tmp_path / "reports"
    result = CliRunner().invoke(
        cli,
        ["validate", str(root / "plugin.yaml"), "--tiers", "1", "--checks", "harness", "-r", "json", "-o", str(output)],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(next(output.glob("*.json")).read_text())
    schema = next(row for row in report["results"] if row["validator"] == "Plugin Schema & Component Checks")
    assert schema["passed"] is True
    assert report["harness_compatibility"] == HarnessValidator().validate(root).metadata["harness_compatibility"]
