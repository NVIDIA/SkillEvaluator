# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary validation path prepares and runs all three skill tiers."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner
from tests.test_docs_guides import _fenced_block

from skillevaluator import cli as cli_module
from skillevaluator.models.result import ValidationResult

REQUIRED_TIER_RECIPE = "Check the requested tier and report result statuses"
REQUIRED_TIER_FILTER = (
    'length > 0 and all(.[]; .gating.tiers[$tier] != null and all(.results[]; .status != "incomplete"'
    " and (.skipped != true or .optional_skip == true)))"
)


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


@pytest.mark.parametrize("flags", [[], ["--block-on-dedup"]])
def test_keyless_tier2_skip_passes_the_gate_and_is_recorded(monkeypatch, tmp_path, flags):
    # docs/ci-integration.mdx, "Require that a tier ran": an unconfigured
    # embedding provider skips Tier 2 without failing the run, even with
    # --block-on-dedup, and the report is where the skip shows.
    from skillevaluator import provider_config

    def unconfigured():
        raise provider_config.ProviderConfigurationError("No provider is configured.")

    monkeypatch.setattr(provider_config, "resolve_embedding_provider", unconfigured)
    skill = Path(__file__).parent.parent / "fixtures" / "skills" / "simple"

    def run(tiers, output_dir):
        args = ["validate", str(skill), "--checks", "schema", *flags, "-r", "json", "--tiers", tiers]
        result = CliRunner().invoke(cli_module.cli, [*args, "-o", str(output_dir)])
        assert result.exit_code == 0, result.output
        return json.loads(next(output_dir.glob("*.json")).read_text(encoding="utf-8"))

    # A run that never asked for Tier 2 has no gating entry for it, which is what
    # the recipe's `.gating.tiers[$tier] != null` relies on to fail that report.
    assert "2" not in run("1", tmp_path / "tier1-only")["gating"]["tiers"]
    report = run("1,2", tmp_path / "reports")
    assert report["overall_status"] == "passed"
    assert (report["total_skipped"], report["total_advisory_skipped"]) == (1, 0)
    [skipped] = [entry for entry in report["results"] if entry["skipped"]]
    assert skipped["status"] == "skipped"
    assert skipped["skip_reason"]
    # A skipped tier keeps its gating entry, so a key shows that a tier was requested, not that it ran.
    assert report["gating"]["tiers"]["2"]["blocking"] is True
    assert report["publication_status"] == "incomplete"

    # Pin the executable recipe instead of matching its surrounding explanation.
    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)
    assert f"jq -e -s --arg tier 2 '{REQUIRED_TIER_FILTER}'" in recipe
    docs = (Path(__file__).parents[2] / "docs" / "ci-integration.mdx").read_text(encoding="utf-8")
    assert "| `total_skipped` |" in docs


@pytest.mark.parametrize(
    ("flags", "exit_code", "status"), [([], 1, "incomplete"), (["--no-block-on-dedup"], 0, "passed")]
)
def test_rejected_embedding_key_is_incomplete_not_skipped(monkeypatch, tmp_path, flags, exit_code, status):
    # docs/ci-integration.mdx, "Require that a tier ran": a configured provider
    # that rejects the key makes Tier 2 incomplete, which gates only while
    # dedup gates, and `total_skipped` stays 0, so the jq check also reads `status`.
    from skillevaluator.deduplication.intra_skill import intra_skill_validator
    from skillevaluator.embedding.client import SimilarityConfigError

    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_API_KEY", "test-not-a-key")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")

    class RejectingClient:
        def __init__(self, *args, **kwargs):
            pass

        def embed(self, _texts):
            raise SimilarityConfigError("Embedding request failed (HTTP 401).")

    monkeypatch.setattr(intra_skill_validator, "EmbeddingClient", RejectingClient)
    skill = Path(__file__).parent.parent / "fixtures" / "skills" / "simple"
    output_dir = tmp_path / "reports"
    result = CliRunner().invoke(
        cli_module.cli,
        ["validate", str(skill), "--tiers", "1,2", "--checks", "schema", *flags, "-r", "json", "-o", str(output_dir)],
    )

    assert result.exit_code == exit_code, result.output
    report = json.loads(next(output_dir.glob("*.json")).read_text(encoding="utf-8"))
    assert report["overall_status"] == status
    assert report["total_skipped"] == 0
    [tier2] = [entry for entry in report["results"] if entry["status"] == "incomplete"]
    assert tier2["skipped"] is False
    # An incomplete Tier 2 keeps its gating entry too, as the page says.
    assert "2" in report["gating"]["tiers"]
    assert REQUIRED_TIER_FILTER in _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)


def test_required_tier_recipe_checks_real_bundle_reports(monkeypatch, tmp_path):
    from tests.tier2.test_public_plugin_dispatch import make_plugin

    from skillevaluator.deduplication.intra_skill import intra_skill_validator

    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("jq is needed to execute the documented CI recipe")

    bundle = make_plugin(tmp_path / "bundle")
    member = bundle / "skills" / "demo-member" / "SKILL.md"
    fixture = Path(__file__).parent.parent / "fixtures" / "skills" / "simple" / "SKILL.md"
    member.write_text(
        fixture.read_text(encoding="utf-8").replace("name: simple", "name: demo-member"), encoding="utf-8"
    )

    class DistinctEmbedding:
        def __init__(self, **_kwargs):
            pass

        def embed(self, texts):
            return [[float(i == j) for j in range(len(texts))] for i in range(len(texts))]

    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_API_KEY", "test-not-a-key")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(intra_skill_validator, "EmbeddingClient", DistinctEmbedding)
    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)
    # Use the documented command and substitute the actual bundle report path for its collection glob.
    argv = shlex.split(recipe.replace("\\\n", ""))
    assert argv[0] == "jq"

    common_args = ["validate", str(bundle), "--checks", "schema,quality", "-r", "json"]
    for label, options, expected in [
        ("completed", ["--tiers", "1,2"], 0),
        ("tier-not-requested", ["--tiers", "1"], 1),
        ("check-explicitly-skipped", ["--tiers", "1,2", "--skip", "quality"], 1),
    ]:
        output = tmp_path / label
        result = CliRunner().invoke(cli_module.cli, [*common_args, *options, "-o", str(output)])
        assert result.exit_code == 0, result.output
        [report] = output.glob("skillevaluator-output-*.json")
        document = json.loads(report.read_text(encoding="utf-8"))
        if label == "completed":
            assert len([entry for entry in document["results"] if entry.get("optional_skip")]) == 2
            assert not any(entry["status"] == "incomplete" for entry in document["results"])
        gate = subprocess.run([jq, *argv[1:-1], str(report)], capture_output=True, text=True, check=False)
        assert gate.returncode == expected, (label, gate.stdout, gate.stderr)
