# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordinary validation path prepares and runs all three skill tiers."""

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner
from tests.test_docs_guides import _fenced_block, _page_text

from skillevaluator import cli as cli_module
from skillevaluator.models.result import ValidationResult

REQUIRED_TIER_RECIPE = "Fail unless the tier is in every report and no result was skipped or incomplete"
# The recipe's collection glob leaves out the files that `-r sarif` and `-r badge` write beside a report.
RECIPE_GLOB_NAME = "skillevaluator-output-!(*.badge|*.sarif).json"
REQUIRED_TIER_FILTER = (
    "length > 0 and all(.[]; .gating.tiers[$tier] != null and all(.results[];"
    ' .status != "incomplete" and (.skipped != true or .optional_skip == true)))'
)
FIXTURE_SKILL = Path(__file__).parent.parent / "fixtures" / "skills" / "simple"
# What `validate` finds in a skill's evals/evals.json: nothing it can use, or one case.
TASK_SOURCES = {
    "empty-evals": "",
    "evals": json.dumps(
        {
            "skill_name": "simple",
            "evals": [{"id": "simple-001", "prompt": "Summarize my notes.", "expected_output": "Action items."}],
        }
    ),
}
CATALOG_SKIP = (True, "No local catalog supplied")
SKIPPED_BY_FLAG = (None, "skipped with --skip")
TIER3_CANNOT_START = "Docker Compose v2 is required for Tier 3 Docker mode"


def _recipe_passes(report: dict, tier: str) -> bool:
    """The page's ``jq`` filter, clause by clause, for one report."""
    return (report.get("gating", {}).get("tiers", {}).get(tier) is not None) and all(
        result["status"] != "incomplete" and (result.get("skipped") is not True or result.get("optional_skip") is True)
        for result in report["results"]
    )


def _jq_exit_code(report_path: Path, tier: str) -> int | None:
    """Exit status of the page's own ``jq`` command on one saved report; None when jq is not installed."""
    jq = shutil.which("jq")
    if jq is None:
        return None
    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE).replace("\\\n", " ")
    command = shlex.split(" ".join(line for line in recipe.splitlines() if not line.startswith("shopt ")))
    # Keep the page's flags and filter; swap in this tier and this report for its collection glob.
    assert command[:2] == ["jq", "-e"] and command[-1].endswith(RECIPE_GLOB_NAME), command
    command[command.index("--arg") + 2] = tier
    run = subprocess.run([jq, *command[1:-1], str(report_path)], capture_output=True, text=True, check=False)
    return run.returncode


def _recipe_passes_report(report_path: Path, tier: str) -> bool:
    """The recipe on one saved report: the transcription decides, and the page's own jq must agree."""
    passes = _recipe_passes(json.loads(report_path.read_text(encoding="utf-8")), tier)
    assert _jq_exit_code(report_path, tier) in (None, 0 if passes else 1), report_path
    return passes


def _target(kind: str, root: Path) -> Path:
    """A skill, a skill with a Tier 3 task source, or a bundle that holds the same skill."""
    if kind == "skill":
        return FIXTURE_SKILL
    if kind in TASK_SOURCES:
        shutil.copytree(FIXTURE_SKILL, root / "skills" / "simple")
        (root / "skills" / "simple" / "evals").mkdir()
        (root / "skills" / "simple" / "evals" / "evals.json").write_text(TASK_SOURCES[kind], encoding="utf-8")
        return root / "skills" / "simple"
    manifest = {
        "name": "demo-bundle",
        "version": "1.0.0",
        "description": "A demo bundle that explains project workflows.",
    }
    manifest |= {"author": {"name": "Demo Author", "email": "dev@example.com"}, "license": "Apache-2.0"}
    (root / "bundle" / ".claude-plugin").mkdir(parents=True)
    (root / "bundle" / ".claude-plugin" / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copytree(FIXTURE_SKILL, root / "bundle" / "skills" / "simple")
    return root / "bundle"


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


_SCHEMA, _PII, _UNICODE = "Schema & Repository Governance", "PII Scan", "Unicode Smuggling Detection"
_PASSED_ON = {"SCHEMA.name_consistency": "low", "PII.ssn": "low"}


@pytest.mark.parametrize(
    ("name", "overrides", "validators", "tier2"),
    [
        ("renamed", {}, [_SCHEMA], False),
        ("renamed", {"SCHEMA.name_consistency": "low"}, [_SCHEMA, _PII], False),
        ("renamed", _PASSED_ON, [_SCHEMA, _PII, _UNICODE], True),
        # Schema passes before the policy; the raised advisory stops the run as a failing finding does.
        ("sample", {"PII.ssn": "low", "SCHEMA.folder_hierarchy": "high"}, [_SCHEMA], False),
    ],
)
def test_fail_fast_stops_only_on_a_check_that_still_fails_under_the_policy(
    monkeypatch, tmp_path, name, overrides, validators, tier2
):
    skill = tmp_path / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test skill\n---\n# Sample\n\nSSN 219-09-9999\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"severity_overrides": overrides}))
    calls = []
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda path, **_kw: calls.append(path) or [])
    out = tmp_path / "reports"
    args = ["--tiers", "1,2", "--checks", "schema,pii,unicode", "--fail-fast", "--no-llm", "--policy", str(policy)]
    result = CliRunner().invoke(cli_module.cli, ["validate", str(skill), *args, "-r", "json", "-o", str(out)])
    report = json.loads(next(out.glob("*.json")).read_text())
    # A lowered finding neither ends Tier 1 nor skips Tier 2; a check that still fails does both.
    assert [entry["validator"] for entry in report["results"]] == validators
    assert bool(calls) is tier2
    assert result.exit_code == (0 if tier2 else 1), result.output


@pytest.mark.skipif(sys.platform == "win32", reason="the page's recipe is a bash command")
def test_recipe_collects_only_full_reports_beside_sarif_and_badge_files(tmp_path):
    # docs/ci-integration.mdx, "Require that a tier ran": `-r sarif` and `-r badge` write files next to the report
    # that match `skillevaluator-output-*.json` and carry no `gating` field.
    bash, jq = shutil.which("bash"), shutil.which("jq")
    if bash is None or jq is None:
        pytest.skip("the recipe needs bash and jq")
    reports = tmp_path / "reports"
    args = ["validate", str(_target("skill", tmp_path)), "--checks", "schema", "--tiers", "1", "-r", "json,sarif,badge"]
    result = CliRunner().invoke(cli_module.cli, [*args, "-o", str(reports)])
    assert result.exit_code == 0, result.output
    names = sorted(path.name for path in reports.glob("skillevaluator-output-*.json"))
    assert len(names) == 3
    assert sum(name.endswith((".badge.json", ".sarif.json")) for name in names) == 2

    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)
    assert recipe.splitlines()[0] == "shopt -s extglob"
    # The page's own command, with its collection glob pointed at this directory and the tier this run requested.
    script = recipe.replace("--arg tier 2", "--arg tier 1").replace("reports/*/", f"{shlex.quote(str(reports))}/")

    def run(text: str) -> int:
        return subprocess.run([bash, "-c", text], stdin=subprocess.DEVNULL, capture_output=True, check=False).returncode

    assert run(script) == 0
    assert run(script.replace("!(*.badge|*.sarif)", "*")) == 1


@pytest.mark.parametrize("target", ["skill", "bundle"])
@pytest.mark.parametrize("flags", [[], ["--block-on-dedup"]])
def test_keyless_tier2_skip_passes_the_gate_and_is_recorded(monkeypatch, tmp_path, flags, target):
    # docs/ci-integration.mdx, "Require that a tier ran": an unconfigured
    # embedding provider skips Tier 2 without failing the run, even with
    # --block-on-dedup, and the report is where the skip shows.
    from skillevaluator import provider_config

    def unconfigured():
        raise provider_config.ProviderConfigurationError("No provider is configured.")

    monkeypatch.setattr(provider_config, "resolve_embedding_provider", unconfigured)
    skill = _target(target, tmp_path)

    def run(tiers, output_dir):
        args = ["validate", str(skill), "--checks", "schema", *flags, "-r", "json", "--tiers", tiers]
        result = CliRunner().invoke(cli_module.cli, [*args, "-o", str(output_dir)])
        assert result.exit_code == 0, result.output
        return next(output_dir.glob("*.json"))

    # A run that never asked for Tier 2 has no gating entry for it, which is what
    # the recipe's `.gating.tiers[$tier] != null` relies on to fail that report.
    tier1_only = run("1", tmp_path / "tier1-only")
    assert "2" not in json.loads(tier1_only.read_text(encoding="utf-8"))["gating"]["tiers"]
    assert not _recipe_passes_report(tier1_only, "2")
    report_path = run("1,2", tmp_path / "reports")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "passed"
    assert (report["total_skipped"], report["total_advisory_skipped"]) == (1, 0)
    [skipped] = [entry for entry in report["results"] if entry["skipped"]]
    assert skipped["status"] == "skipped"
    assert skipped["skip_reason"]
    # A skipped tier keeps its gating entry, so a key shows that a tier was requested, not that it ran.
    assert report["gating"]["tiers"]["2"]["blocking"] is True
    assert report["publication_status"] == "incomplete"
    assert not _recipe_passes_report(report_path, "2")

    # The filter must sit in the recipe block: the page's prose also names `total_skipped`.
    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)
    assert f"jq -e -s --arg tier 2 '{REQUIRED_TIER_FILTER}'" in recipe
    docs = (Path(__file__).parents[2] / "docs" / "ci-integration.mdx").read_text(encoding="utf-8")
    assert "| `total_skipped` |" in docs


@pytest.mark.parametrize(
    ("target", "tiers", "rejects", "flags", "exit_code", "status", "skips", "incomplete"),
    [
        ("skill", "1,2", True, [], 1, "incomplete", [], 1),
        ("skill", "1,2", True, ["--no-block-on-dedup"], 0, "passed", [], 1),
        ("skill", "1,2", False, [], 0, "passed", [], 0),
        ("bundle", "1,2", False, [], 0, "passed", [CATALOG_SKIP] * 2, 0),
        ("bundle", "1,2", True, [], 0, "passed", [CATALOG_SKIP] * 2, 1),
        ("bundle", "1,2", True, ["--block-on-dedup"], 0, "passed", [CATALOG_SKIP] * 2, 1),
        # A check left out with --skip is a skipped result, which the check fails; a bundle's catalog skips stay allowed.
        ("skill", "1,2", False, ["--skip", "quality"], 0, "passed", [SKIPPED_BY_FLAG], 0),
        ("bundle", "1,2", False, ["--skip", "quality"], 0, "passed", [SKIPPED_BY_FLAG, *[CATALOG_SKIP] * 2], 0),
        # Tier 3 with a task source `validate` cannot use: neither skipped nor incomplete, so the
        # check passes it, and only --block-on-agent-eval fails the run.
        ("empty-evals", "1,3", False, [], 0, "passed", [], 0),
        ("empty-evals", "1,3", False, ["--block-on-agent-eval"], 1, "failed", [], 0),
        # A Tier 3 that cannot start is a skipped result, which the check fails; the blocking run fails instead.
        ("evals", "1,3", False, [], 0, "passed", [(None, f"Tier 3 live evaluation skipped: {TIER3_CANNOT_START}")], 0),
        ("evals", "1,3", False, ["--block-on-agent-eval"], 1, "failed", [], 0),
    ],
)
def test_configured_embedding_provider_outcomes_for_the_required_tier_check(
    monkeypatch, tmp_path, target, tiers, rejects, flags, exit_code, status, skips, incomplete
):
    # docs/ci-integration.mdx, "Require that a tier ran". A provider that rejects
    # the key makes Tier 2 incomplete, which gates a skill while dedup gates and
    # never gates a bundle, and leaves `total_skipped` alone, so the jq check reads
    # `status` too. A bundle whose Tier 2 ran in full still reports the two catalog
    # comparisons as skipped, so the check must let those through and nothing else.
    # The check cannot show that Tier 3 executed: an unusable task source records
    # no skip, and only a Tier 3 that could not start is skipped.
    from skillevaluator.deduplication.intra_skill import intra_skill_validator
    from skillevaluator.embedding.client import SimilarityConfigError
    from skillevaluator.evaluation import EvaluationService

    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_API_KEY", "test-not-a-key")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1")

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def embed(self, texts):
            if rejects:
                raise SimilarityConfigError("Embedding request failed (HTTP 401).")
            # One distinct unit vector per text, so no two chunks cluster as repeats.
            return [[1.0 if column == row % 64 else 0.0 for column in range(64)] for row in range(len(texts))]

    def cannot_start(self, *args, **kwargs):
        raise RuntimeError(TIER3_CANNOT_START)

    monkeypatch.setattr(intra_skill_validator, "EmbeddingClient", FakeClient)
    monkeypatch.setattr(EvaluationService, "evaluate", cannot_start)
    output_dir = tmp_path / "reports"
    result = CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(_target(target, tmp_path)),
            "--tiers",
            tiers,
            "--checks",
            "schema,quality" if "--skip" in flags else "schema",
            *flags,
            "-r",
            "json",
            "-o",
            str(output_dir),
        ],
    )

    assert result.exit_code == exit_code, result.output
    report_path = next(output_dir.glob("*.json"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == status
    assert report["total_skipped"] == len(skips)
    unfinished = [entry for entry in report["results"] if entry["status"] == "incomplete"]
    assert len(unfinished) == incomplete
    assert all(entry["skipped"] is False for entry in unfinished)
    # A requested tier keeps its gating entry, finished or not, as the page says.
    assert tiers[-1] in report["gating"]["tiers"]
    # A Tier 2 that ran skips only a bundle's two catalog comparisons; a Tier 3 that could not start is skipped.
    assert [
        (entry.get("optional_skip"), entry["skip_reason"]) for entry in report["results"] if entry["skipped"]
    ] == skips
    assert _recipe_passes_report(report_path, tiers[-1]) is (
        not incomplete and all(optional is True for optional, _ in skips)
    )
    recipe = _fenced_block("ci-integration", REQUIRED_TIER_RECIPE)
    assert REQUIRED_TIER_FILTER in recipe
    if target == "empty-evals":
        # The report names why no trial ran, and the page names the same code.
        section = _page_text("ci-integration").split("## Require that a tier ran", 1)[1].split("\n## ", 1)[0]
        assert report["tier3_applicability"]["reason_code"] == "eval_dataset_required"
        assert "`eval_dataset_required`" in section


@pytest.mark.parametrize("failure_mode", ["no_openai", "import_error"])
def test_missing_tier2_extra_skip_names_valid_install_extra(monkeypatch, tmp_path, failure_mode):
    import importlib.util

    real_find_spec = importlib.util.find_spec
    spec_result = None if failure_mode == "no_openai" else object()
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: spec_result if name == "openai" else real_find_spec(name, *a, **kw),
    )
    if failure_mode == "import_error":
        monkeypatch.setitem(sys.modules, "skillevaluator.tier2.commands", None)

    [result] = cli_module._run_dedup_or_skip(_target("skill", tmp_path))
    assert result.metadata["skipped"] is True
    assert len(result.warnings) == 1
    assert "install skillevaluator[tier2] the same way you installed SkillEvaluator" in result.warnings[0]
    assert "pip install" not in result.warnings[0]
    assert "EXTRAS=tier2" not in result.warnings[0]
    assert "--no-dedup" in result.warnings[0]
