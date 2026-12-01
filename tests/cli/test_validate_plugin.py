# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 dispatch tests for the plugin content type (run_validation)."""

import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.constants import CONTENT_TYPE_PLUGIN
from skillevaluator.models.result import ValidationResult
from skillevaluator.reporting.console_ui import final_check_ticker_row
from skillevaluator.tier1.commands import enabled_check_lineup, run_validation
from skillevaluator.validators.policy import ValidationPolicy

_VALID_MANIFEST = """
name: my-bundle
author:
  email: dev@example.com
skills:
  refs:
    - "github::example-org/example-repo::skills::build-infra"
"""


def _make_plugin(tmp_path: Path) -> Path:
    (tmp_path / "agent_plugin.yaml").write_text(_VALID_MANIFEST)
    return tmp_path


def test_run_validation_plugin_reports_bounded_manifest_inventory(tmp_path: Path):
    results = run_validation(_make_plugin(tmp_path), checks="schema", content_type=CONTENT_TYPE_PLUGIN)
    schema = results[0]
    assert schema.validator_name == "Plugin Schema & Component Checks"
    assert schema.metadata["plugin"]["name"] == "my-bundle"
    assert schema.metadata["plugin"]["component_inventory"]["components"]
    assert all(r.passed for r in results)


def test_run_validation_reports_mandatory_schema_progress_for_narrowed_plugin_checks(tmp_path: Path):
    checks = "unicode"
    started = []
    run_validation(_make_plugin(tmp_path), checks=checks, content_type=CONTENT_TYPE_PLUGIN, on_check=started.append)

    assert started == ["schema", "unicode"]
    assert enabled_check_lineup(checks, content_type=CONTENT_TYPE_PLUGIN) == started
    assert enabled_check_lineup(checks) == ["unicode"]


def test_optional_plugin_checks_report_progress_and_outcomes(tmp_path, monkeypatch):
    from skillevaluator.tier1 import plugin_checks

    def fake_endpoint_check(_self, _targets):
        return {"incomplete": True}, []

    def fake_parity_check(_self, *_args, **_kwargs):
        return ValidationResult(validator_name="Claude Plugin Validate Parity")

    monkeypatch.setattr(plugin_checks.EndpointChecker, "check", fake_endpoint_check)
    monkeypatch.setattr(plugin_checks.ClaudePluginValidateParity, "validate", fake_parity_check)
    started = []
    results = run_validation(
        _make_plugin(tmp_path),
        checks="schema",
        content_type=CONTENT_TYPE_PLUGIN,
        policy=ValidationPolicy(resolve_endpoints=True),
        claude_validate=True,
        on_check=started.append,
    )

    assert started == ["schema", "endpoint-resolution", "claude-validate"]
    lineup = enabled_check_lineup(
        "schema", content_type=CONTENT_TYPE_PLUGIN, resolve_endpoints=True, claude_validate=True
    )
    assert lineup == started
    row = final_check_ticker_row(lineup, results)
    assert "".join(text for text, _style in row.segments) == "✓ schema · ✗ endpoint-resolution · ✓ claude-validate"


def test_run_validation_does_not_run_skill_checks_for_references(tmp_path: Path):
    results = run_validation(
        _make_plugin(tmp_path),
        checks="schema,quality,lint",
        content_type=CONTENT_TYPE_PLUGIN,
    )
    names = [r.validator_name or "" for r in results]
    assert any("Plugin Schema" in n for n in names)
    assert not any("Quality" in n for n in names)
    assert not any("Lint" in n or "Script" in n for n in names)


def test_run_validation_runs_quality_and_lint_for_bundled_skills(tmp_path: Path):
    manifest = tmp_path / ".claude-plugin/plugin.json"
    manifest.parent.mkdir()
    manifest.write_text('{"name": "my-bundle"}', encoding="utf-8")
    member = tmp_path / "skills/demo/SKILL.md"
    member.parent.mkdir(parents=True)
    member.write_text(
        "---\nname: demo\ndescription: Use when checking project workflows.\n---\n"
        "# Demo\n\n## Instructions\n\nRead the project and explain its workflow.\n",
        encoding="utf-8",
    )

    results = run_validation(manifest, checks="quality,lint", content_type=CONTENT_TYPE_PLUGIN)

    performed = {
        result.metadata["plugin_check"] for result in results if result.metadata.get("plugin_member") == "skills/demo"
    }
    assert performed == {"quality", "lint"}


def test_run_validation_plugin_does_not_require_catalog_path(tmp_path: Path):
    """Plugin validation must succeed without any catalog (no dedup dependency)."""
    results = run_validation(_make_plugin(tmp_path), checks="schema", content_type=CONTENT_TYPE_PLUGIN)
    assert results
    assert all(r.passed for r in results)


def _runtime_bundle(tmp_path):
    from tier3.test_public_plugin_workflow import _plugin

    root = _plugin(tmp_path / "bundle")
    (root / "skills/a/SKILL.md").write_text(
        "---\nname: a\ndescription: Use when testing.\n---\n# Test\n\n## Instructions\n\nUse the skill.\n",
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize("selected_manifest", [False, True])
def test_validate_bundle_keeps_the_returned_run_and_combines_evidence(tmp_path, monkeypatch, selected_manifest):
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.evaluation import EvaluationService
    from skillevaluator.tier3.plugin_execution import active_runtime
    from tier3.test_public_plugin_workflow import _scored_run

    root = _runtime_bundle(tmp_path)
    results_dir = tmp_path / "runs"
    actual = _scored_run(results_dir / "bundle" / "20261110_010001")
    other = _scored_run(results_dir / "bundle" / "20261110_010002")
    (actual.parent / "latest").symlink_to(other.name)
    manifest = root / ".codex-plugin/plugin.json"
    manifest.parent.mkdir()
    manifest.write_text('{"name": "alternate"}', encoding="utf-8")
    target = manifest if selected_manifest else root
    output = tmp_path / "reports"
    policy = tmp_path / "policy.yml"
    policy.write_text("mcp:\n  allowed_private_hosts: [mcp.example.test]\n", encoding="utf-8")
    evaluate_bundle = EvaluationService.evaluate_plugin

    def check_bundle_options(self, options, *, plugin_options, progress_reporter=None):
        assert options.skill_path == target
        assert plugin_options.policy.mcp_allowed_private_hosts == ("mcp.example.test",)
        assert plugin_options.allowed_private_hosts == ("mcp.example.test",)
        assert plugin_options.repo_root == tmp_path
        assert plugin_options.plugin_load == "wrapper"
        assert plugin_options.lift_mode == "effectiveness"
        assert plugin_options.probe_mcp is False
        return evaluate_bundle(self, options, plugin_options=plugin_options, progress_reporter=progress_reporter)

    def evaluate(self, options, *, progress_reporter=None):
        if active_runtime() is None:
            return {"execution_status": "failed", "error": "Unprepared source"}
        assert (options.skill_path / "SKILL.md").is_file()
        assert (options.skill_path / "evals/evals.json").is_file()
        assert options.agents == "opencode"
        assert options.model == "fixture-model"
        assert options.agent_model == ("opencode=fixture-agent-model",)
        assert options.n_attempts == options.max_cases == 1
        return {
            "execution_status": "succeeded",
            "run_id": actual.name,
            "run_dir": str(actual),
            "agents": {"opencode": {"with_skill": {}}},
        }

    monkeypatch.setattr(EvaluationService, "evaluate", evaluate)
    monkeypatch.setattr(EvaluationService, "evaluate_plugin", check_bundle_options)
    outcome = CliRunner().invoke(
        cli,
        [
            "validate",
            str(target),
            "--checks",
            "schema",
            "--tiers",
            "1,3",
            "--agents",
            "opencode",
            "--model",
            "fixture-model",
            "--agent-model",
            "opencode=fixture-agent-model",
            "--n-attempts",
            "1",
            "--max-cases",
            "1",
            "--policy",
            str(policy),
            "--repo-root",
            str(tmp_path),
            "--plugin-load",
            "wrapper",
            "--lift-mode",
            "effectiveness",
            "--no-probe-mcp",
            "--results-dir",
            str(results_dir),
            "-r",
            "cli,json,html",
            "-o",
            str(output),
        ],
    )

    assert outcome.exit_code == 0, outcome.output
    report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
    assert report["tier3"]["run_id"] == actual.name
    assert report["plugin_static"]["name"] == ("alternate" if selected_manifest else "demo")
    assert report["plugin_runtime"]["source"]["manifest"] == (
        ".codex-plugin/plugin.json" if selected_manifest else ".claude-plugin/plugin.json"
    )
    assert "Plugin static evidence" in outcome.output
    assert "Plugin runtime evidence" in outcome.output
    assert "lift over baseline +0.00" in outcome.output
    html = next(output.glob("*.html")).read_text(encoding="utf-8")
    assert "Plugin static evidence" in html and "Plugin runtime evidence" in html
    assert "# Plugin Benchmark:" in (output / "BENCHMARK.md").read_text(encoding="utf-8")


def test_validate_full_on_bundle_does_not_create_a_skill_dataset(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from skillevaluator import cli as cli_module
    from skillevaluator.evaluation import EvaluationService

    root = _runtime_bundle(tmp_path)
    (root / "skills/a/evals/evals.json").unlink()
    calls = []

    def generate(path, **_kwargs):
        calls.append(path)

    def evaluate(*_args, **_kwargs):
        pytest.fail("A bundle without a dataset reached the evaluation engine.")

    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", generate)
    monkeypatch.setattr(EvaluationService, "evaluate", evaluate)
    outcome = CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(root),
            "--checks",
            "schema",
            "--full",
            "--tiers",
            "1,3",
            "--agents",
            "opencode",
            "-r",
            "cli",
            "-o",
            str(tmp_path / "reports"),
        ],
    )

    assert outcome.exit_code == 0, outcome.output
    assert not calls
    assert not (root / "evals").exists()
    assert "preparing bundle evaluation" in outcome.output
    assert "with bundle skipped" in outcome.output


@pytest.mark.parametrize(
    "extra,expected",
    [
        (("--tiers", "1", "--plugin-load", "auto"), "require a bundle target with Tier 3 enabled"),
        (("--tiers", "1,3", "--probe-mcp-env", "BUNDLE_TEST_TOKEN"), "requires --probe-mcp"),
        (("--tiers", "1,3", "--autopilot"), "add a bundle or member dataset"),
        (("--tiers", "1,3", "--copy-repo"), "Configure workspace settings in evals/config.yml"),
        (("--tiers", "1,3", "--lift-mode", "both", "--skip-baseline"), "--skip-baseline"),
    ],
)
def test_validate_refuses_unusable_bundle_runtime_options(tmp_path, extra, expected):
    from click.testing import CliRunner

    from skillevaluator.cli import cli

    root = _runtime_bundle(tmp_path)
    output = tmp_path / "reports"
    outcome = CliRunner().invoke(cli, ["validate", str(root), "-o", str(output), *extra])

    assert outcome.exit_code == 2
    assert expected in outcome.output.replace("\n", " ")
    assert not output.exists()


@pytest.mark.parametrize("block", [False, True])
def test_authored_bundle_lift_conflict_keeps_static_report(tmp_path, block):
    from click.testing import CliRunner

    from skillevaluator.cli import cli

    root = _runtime_bundle(tmp_path)
    config = root / "evals/config.yml"
    config.parent.mkdir()
    config.write_text("schema_version: 1\nplugin:\n  lift_mode: both\n", encoding="utf-8")
    output = tmp_path / "reports"
    outcome = CliRunner().invoke(
        cli,
        [
            "validate",
            str(root),
            "--checks",
            "schema",
            "--tiers",
            "1,3",
            "--skip-baseline",
            "-r",
            "json",
            "-o",
            str(output),
            *(("--block-on-agent-eval",) if block else ()),
        ],
    )

    assert outcome.exit_code == int(block), outcome.output
    report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
    assert report["plugin_static"]["name"] == "demo"
    assert report["tier3"]["execution_status"] == "skipped"
    assert "--skip-baseline cannot be combined with lift mode 'both'" in report["tier3"]["execution_errors"][0]
    assert (output / "BENCHMARK.md").is_file()


@pytest.mark.parametrize(
    ("block", "has_run_dir", "engine_status", "expected_status"),
    [
        (False, True, "failed", "failed"),
        (True, True, "failed", "failed"),
        (False, False, "failed", "failed"),
        (False, True, "succeeded", "incomplete"),
        (True, True, "succeeded", "incomplete"),
    ],
)
def test_validate_keeps_unscored_bundle_evidence_without_using_latest(
    tmp_path, monkeypatch, block, has_run_dir, engine_status, expected_status
):
    from click.testing import CliRunner

    from skillevaluator.cli import cli
    from skillevaluator.evaluation import EvaluationService
    from tier3.test_public_plugin_workflow import _scored_run

    root = _runtime_bundle(tmp_path)
    (root / ".claude-plugin/plugin.json").unlink()
    (root / "agent_plugin.yaml").write_text(
        json.dumps(
            {
                "name": "demo",
                "description": "Fixture.",
                "version": "1.0.0",
                "author": {"email": "dev@example.com"},
                "rules": {"refs": ["github::other/lib::rules::style.md"]},
            }
        ),
        encoding="utf-8",
    )
    results_dir = tmp_path / "runs"
    actual = results_dir / "bundle" / "20261110_010001"
    actual.mkdir(parents=True)
    other = _scored_run(actual.parent / "20261110_010002")
    (actual.parent / "latest").symlink_to(other.name)
    output = tmp_path / "reports"

    def evaluate(self, options, *, progress_reporter=None):
        return {
            "execution_status": engine_status,
            "run_id": actual.name,
            **({"error": "No scored trials."} if engine_status == "failed" else {}),
            **({"run_dir": str(actual)} if has_run_dir else {}),
        }

    monkeypatch.setattr(EvaluationService, "evaluate", evaluate)
    outcome = CliRunner().invoke(
        cli,
        [
            "validate",
            str(root),
            "--checks",
            "schema",
            "--tiers",
            "1,3",
            "--agents",
            "opencode",
            "--results-dir",
            str(results_dir),
            "-r",
            "json",
            "-o",
            str(output),
            *(("--block-on-agent-eval",) if block else ()),
        ],
    )
    assert outcome.exit_code == int(block), outcome.output
    report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
    assert report["plugin_runtime"]["run_id"] == (actual.name if has_run_dir else "unknown")
    assert report["tier3"]["execution_status"] == expected_status
    assert report["tier3"]["summary"]["execution_status"] == expected_status
    assert report["tier3"]["summary"]["overall_score"] is None
    assert "plugin-components" in report["incomplete_scans"]
    assert ("canonical-score-summary" in report["incomplete_scans"]) == (expected_status == "incomplete")


def test_tier1_bundle_html_groups_bundle_and_member_checks_by_scope(tmp_path):
    root = tmp_path / "checkout-name"
    manifest = root / ".claude-plugin/plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name": "manifest-bundle"}', encoding="utf-8")
    member = root / "skills" / "member" / "SKILL.md"
    member.parent.mkdir(parents=True)
    member.write_text(
        "---\nname: member\ndescription: Use when checking a fixture.\n---\n"
        "# Member\n\n## Instructions\n\nRead the project.\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"

    outcome = CliRunner().invoke(
        cli, ["validate", str(manifest), "--tiers", "1", "--checks", "schema", "-r", "html", "-o", str(reports)]
    )

    assert outcome.exit_code == 0, outcome.output
    [report] = reports.glob("*.html")
    html = report.read_text(encoding="utf-8")
    assert 'id="report-title">manifest-bundle</h1>' in html
    assert "Plugins:" not in html.split('class="agent-hero"', 1)[1].split("</section>", 1)[0]
    assert ">Bundle checks<" in html or re.search(r">\s*Bundle checks\s*<", html)
    assert 'data-skill-name="skills/member"' in html
    assert 'data-skill-name="plugin_schema"' not in html


def _embedded_report(html):
    match = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert match is not None
    return json.loads(match[1])


def _write_claude_manifest(root, payload):
    manifest = root / ".claude-plugin/plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    return manifest


def test_bundle_routes_authors_and_quality_to_exact_member_paths(tmp_path):
    root = tmp_path / "bundle"
    manifest = _write_claude_manifest(root, {"name": "bundle", "skills": ["./first/shared", "./second/shared"]})
    for prefix, author in (("first", "Example One <one@example.test>"), ("second", "Example Two <two@example.test>")):
        member = root / prefix / "shared" / "SKILL.md"
        member.parent.mkdir(parents=True)
        member.write_text(
            "---\nname: shared\ndescription: Use when checking an example project.\n"
            f"metadata:\n  author: {author}\n---\n"
            "# Example project\n\n## Instructions\n\nCheck the input.\n\n## Examples\n\nRead the file.\n",
            encoding="utf-8",
        )
    reports = tmp_path / "reports"

    outcome = CliRunner().invoke(
        cli,
        ["validate", str(manifest), "--tiers", "1", "--checks", "schema,quality", "-r", "html", "-o", str(reports)],
    )

    assert outcome.exit_code == 0, outcome.output
    [report] = reports.glob("*.html")
    html = report.read_text(encoding="utf-8")
    data = _embedded_report(html)
    assert set(re.findall(r'data-quality-skill-name="([^"]+)"', html)) == {"first/shared", "second/shared"}
    assert {item["author"]: [scope["name"] for scope in item["items"]] for item in data["contributors"]} == {
        "Example One <one@example.test>": ["first/shared"],
        "Example Two <two@example.test>": ["second/shared"],
    }


def test_bundle_scope_label_does_not_hide_a_member_with_that_path(tmp_path):
    root = tmp_path / "bundle"
    manifest = _write_claude_manifest(root, {"name": "bundle", "skills": "./Bundle checks"})
    member = root / "Bundle checks" / "SKILL.md"
    member.parent.mkdir()
    member.write_text(
        "---\nname: example-member\ndescription: Use when checking a fixture.\n---\n# Member\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports"

    outcome = CliRunner().invoke(
        cli, ["validate", str(manifest), "--tiers", "1", "--checks", "unicode", "-r", "html", "-o", str(reports)]
    )

    assert outcome.exit_code == 0, outcome.output
    [report] = reports.glob("*.html")
    html = report.read_text(encoding="utf-8")
    data = _embedded_report(html)
    assert "Plugin Schema & Component Checks" in data["bundle_checks"]["validators"]
    assert "Bundle checks" in data["skills"]
    assert "Plugin Schema & Component Checks" not in data["skills"]["Bundle checks"]["validators"]


def test_bundle_title_sanitizes_directional_controls_in_rejected_manifest(tmp_path):
    root = tmp_path / "bundle"
    name = "demo-" + chr(0x202E) + "abc"
    manifest = _write_claude_manifest(root, {"name": name})
    reports = tmp_path / "reports"

    outcome = CliRunner().invoke(
        cli, ["validate", str(manifest), "--tiers", "1", "--checks", "schema", "-r", "html", "-o", str(reports)]
    )

    assert outcome.exit_code == 1, outcome.output
    [report] = reports.glob("*.html")
    html = report.read_text(encoding="utf-8")
    title = re.search(r'id="report-title">(.*?)</h1>', html)
    assert title is not None
    assert chr(0x202E) not in title[1]
    assert "demo-" in title[1] or title[1] == "bundle"
