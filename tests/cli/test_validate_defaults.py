# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary validation path prepares and runs all three skill tiers."""

import json

import pytest
from click.testing import CliRunner

from skillevaluator import cli as cli_module
from skillevaluator.models.result import ValidationResult


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], ["dataset", "tier1", "tier2", "tier3"]),
        (["--full"], ["dataset", "tier1", "tier2", "tier3"]),
        (["--tier3"], ["dataset", "tier1", "tier2", "tier3"]),
        (["--autopilot"], ["dataset", "tier1", "tier2", "tier3"]),
        (["--tiers", "1,3"], ["dataset", "tier1", "tier3"]),
        (["--tiers", "1,2"], ["tier1", "tier2"]),
        (["--full", "--tiers", "1"], ["tier1"]),
        (["--no-tier2"], ["dataset", "tier1", "tier3"]),
        (["--no-tier3"], ["tier1", "tier2"]),
        (["--no-agent-eval"], ["tier1", "tier2"]),
        (["--full", "--no-tier3"], ["tier1", "tier2"]),
        (["--autopilot", "--no-tier3"], ["tier1", "tier2"]),
        (["--no-autopilot"], ["tier1", "tier2", "tier3"]),
        (["--full", "--no-autopilot"], ["tier1", "tier2", "tier3"]),
        (["--no-tier3", "--tiers", "1,3"], ["dataset", "tier1", "tier3"]),
    ],
)
def test_skill_validate_selects_tiers_and_prepares_dataset(monkeypatch, tmp_path, flags, expected):
    # Autopilot writes evals/, which the publication source digest covers, so
    # the dataset is prepared before any tier records its publication target.
    skill = tmp_path / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: Test skill\n---\n")
    calls = []

    def run(name, path, **kwargs):
        assert path == skill
        calls.append(name)
        result = ValidationResult(validator_name="AGENT_EVAL" if name == "tier3" else name)
        result.add_success(name, "ok")
        return result

    monkeypatch.setattr(cli_module, "run_validation", lambda path, **kw: [run("tier1", path, **kw)])
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda path: [run("tier2", path)])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda path, **_kw: run("dataset", path) and None)
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", lambda path, **kw: run("tier3", path, **kw))
    result = CliRunner().invoke(cli_module.cli, ["validate", str(skill), *flags, "-o", str(tmp_path / "reports")])
    assert result.exit_code == 0, result.output
    assert calls == expected


@pytest.mark.parametrize("tiers", ["2", "3", "2,3"])
def test_validate_tiers_without_tier1_is_rejected_before_any_tier_runs(monkeypatch, tmp_path, tiers):
    skill = tmp_path / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: sample\ndescription: Test skill\n---\n")
    calls = []

    def record(name):
        def run(*_args, **_kwargs):
            calls.append(name)
            return []

        return run

    monkeypatch.setattr(cli_module, "run_validation", record("tier1"))
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", record("tier2"))
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", record("dataset"))
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", record("tier3"))
    result = CliRunner().invoke(
        cli_module.cli, ["validate", str(skill), "--tiers", tiers, "-o", str(tmp_path / "reports")]
    )
    assert result.exit_code == 1
    assert "Tier 1 always runs" in result.output
    assert calls == []
    assert not (tmp_path / "reports").exists()
    assert not (skill / "evals").exists()


def test_default_autopilot_receives_skill_directory_for_file_input(monkeypatch, tmp_path):
    from skillevaluator.tier3 import evals_spec

    skill = tmp_path / "file-input"
    skill.mkdir()
    marker = skill / "SKILL.md"
    marker.write_text("---\nname: file-input\ndescription: Test skill\n---\n")
    calls = []
    # Every tier receives the skill directory, not the SKILL.md argument.
    monkeypatch.setattr(cli_module, "run_validation", lambda path, **_kw: calls.append(path) or [])
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda path: calls.append(path) or [])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda path, **_kw: calls.append(path))

    def evaluate(path, **kwargs):
        calls.append(path)
        result = ValidationResult(validator_name="AGENT_EVAL")
        result.metadata["agent_eval"] = {"agents": {}}
        return result

    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", evaluate)

    def validate_source(path):
        assert path == skill
        return "native_harbor", []

    monkeypatch.setattr(evals_spec, "validate_tier3_source", validate_source)
    result = CliRunner().invoke(
        cli_module.cli, ["validate", str(marker), "-r", "json", "-o", str(tmp_path / "reports")]
    )
    assert result.exit_code == 0, result.output
    assert calls == [skill, skill, skill, skill]
    report = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert report["tier3_applicability"]["source_kind"] == "native_harbor"


@pytest.mark.parametrize("content_type", ["rules", "workflows", "plugin"])
def test_non_skill_default_does_not_generate_or_run_skill_evals(monkeypatch, tmp_path, content_type):
    monkeypatch.setattr(cli_module, "run_validation", lambda *_a, **_kw: [])
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        cli_module, "_ensure_autopilot_dataset", lambda *_a, **_kw: pytest.fail("unexpected generation")
    )
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", lambda *_a, **_kw: pytest.fail("unexpected evaluation"))
    # Report output must stay outside the publication target.
    content = tmp_path / "content"
    content.mkdir()
    result = CliRunner().invoke(
        cli_module.cli, ["validate", str(content), "--type", content_type, "-o", str(tmp_path / "reports")]
    )
    assert result.exit_code == 0, result.output


def test_validate_bundle_manifest_runs_static_and_dedup_checks_and_reports_inventory(monkeypatch, tmp_path):
    from skillevaluator import provider_config
    from skillevaluator.tier2 import commands

    root = tmp_path / "bundle"
    manifest = root / ".codex-plugin" / "plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name":"sample-bundle","description":"A sample bundle."}', encoding="utf-8")
    seen = []

    def dedup(path, **options):
        seen.append((path, options))
        result = ValidationResult(validator_name="Bundle overlap")
        result.add_success("dedup", "Compared bundled content")
        return [result]

    monkeypatch.setattr(provider_config, "resolve_embedding_provider", lambda: None)
    monkeypatch.setattr(commands, "run_dedup_scan", dedup)
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", lambda *_a, **_kw: pytest.fail("unexpected evaluation"))
    output_dir = tmp_path / "reports"
    result = CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(manifest),
            "--tiers",
            "1,2",
            "--checks",
            "schema",
            "--plugin-context-max-chunks",
            "9",
            "-r",
            "json,html",
            "-o",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen == [(manifest, {"content_type": "plugin", "max_chunks": 9, "max_scalar_comparisons": None})]
    document = json.loads(next(output_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert document["plugin_static"]["name"] == "sample-bundle"
    assert "sample-bundle" in next(output_dir.glob("*.html")).read_text(encoding="utf-8")


def test_quiet_bundle_check_progress_includes_optional_checks(monkeypatch, tmp_path):
    from skillevaluator.validators.claude_plugin_validate import ClaudePluginValidateParity
    from skillevaluator.validators.endpoint_resolution import EndpointChecker

    manifest = tmp_path / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir()
    manifest.write_text('{"name": "sample-bundle"}', encoding="utf-8")
    monkeypatch.setattr(EndpointChecker, "check", lambda _self, _targets: ({}, []))
    monkeypatch.setattr(
        ClaudePluginValidateParity,
        "validate",
        lambda _self, _root, **_kwargs: ValidationResult("Claude Plugin Validate"),
    )

    result = CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(tmp_path),
            "--tiers",
            "1",
            "--checks",
            "schema",
            "--resolve-endpoints",
            "--claude-validate",
            "-r",
            "cli",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Tier 1/checks: running - endpoint-resolution" in result.output
    assert "Tier 1/checks: running - claude-validate" in result.output


def test_default_tier3_runs_after_tier1_failure(monkeypatch, tmp_path):
    skill = tmp_path / "failing-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: failing-skill\ndescription: Test skill\n---\n")
    failed = ValidationResult(validator_name="SCHEMA")
    failed.add_error("metadata.author missing")
    calls = []
    monkeypatch.setattr(cli_module, "run_validation", lambda *_a, **_kw: [failed])
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda *_a, **_kw: [])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda *_a, **_kw: calls.append("dataset"))

    def evaluate(*args, **kwargs):
        calls.append("tier3")
        return ValidationResult(validator_name="AGENT_EVAL")

    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", evaluate)
    result = CliRunner().invoke(cli_module.cli, ["validate", str(skill), "-o", str(tmp_path / "reports")])
    assert result.exit_code == 1
    assert calls == ["dataset", "tier3"]
    assert list((tmp_path / "reports").glob("*.json"))


@pytest.mark.parametrize(
    ("lowered", "validators", "tier2"),
    [
        ([], ["Schema & Repository Governance"], False),
        (["SCHEMA.name_consistency"], ["Schema & Repository Governance", "PII Scan"], False),
        (["SCHEMA.name_consistency", "PII.ssn"], ["Schema & Repository Governance", "PII Scan"], True),
    ],
)
def test_fail_fast_stops_only_on_a_check_that_still_fails_under_the_policy(
    monkeypatch, tmp_path, lowered, validators, tier2
):
    skill = tmp_path / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: renamed\ndescription: Test skill\n---\n# Sample\n\nSSN 219-09-9999\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"severity_overrides": dict.fromkeys(lowered, "low")}))
    calls = []
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda path, **_kw: calls.append(path) or [])
    out = tmp_path / "reports"
    args = ["--tiers", "1,2", "--checks", "schema,pii", "--fail-fast", "--no-llm", "--policy", str(policy)]
    result = CliRunner().invoke(cli_module.cli, ["validate", str(skill), *args, "-r", "json", "-o", str(out)])
    report = json.loads(next(out.glob("*.json")).read_text())
    # A lowered finding neither ends Tier 1 nor skips Tier 2; a check that still fails does both.
    assert [entry["validator"] for entry in report["results"]] == validators
    assert bool(calls) is tier2
    assert result.exit_code == (0 if tier2 else 1), result.output
