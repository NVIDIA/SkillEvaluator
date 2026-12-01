# SPDX-License-Identifier: Apache-2.0
"""A run's own report and benchmark card show the runtime evidence the run retained."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_private_runtime_projection import api, sample

from skillevaluator.evaluation.tier3_report import agent_eval_result_from_directory, render_agent_eval_html_report
from skillevaluator.publication_identity import publication_target_name
from skillevaluator.reporting import BenchmarkReporter
from skillevaluator.reporting import plugin_reports as plugin_reports_module
from skillevaluator.reporting.base import UnsafeReportPathError
from skillevaluator.reporting.plugin_runtime_io import (
    RUNTIME_REPORT_FILENAME,
    load_plugin_runtime_report,
    save_plugin_runtime_report,
)
from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS


def _skill(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text("---\nname: demo\ndescription: Demo.\n---\nBody.\n", encoding="utf-8")
    return root


def _completed_run(run_dir: Path, *, retained_evidence: bool) -> Path:
    for arm in ("with-skill", "without-skill"):
        summary = run_dir / "opencode" / arm / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(
            json.dumps(
                {
                    "scores": dict.fromkeys(DEFAULT_METRICS, 0.8),
                    "metrics": list(DEFAULT_METRICS),
                    "num_trials": 1,
                    "execution_status": "succeeded",
                    "execution_errors": [],
                    "expected_attempts": 1,
                    "scored_attempts": 1,
                }
            ),
            encoding="utf-8",
        )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_dir.name, "agents": {}}), encoding="utf-8")
    if retained_evidence:
        save_plugin_runtime_report(
            api().project_plugin_runtime(
                {**sample(), "run_dir": str(run_dir)}, provenance={"plugin": "fixture", "complete": True}
            ),
            run_dir,
        )
    return run_dir


def test_a_run_with_retained_runtime_evidence_reports_it_in_both_documents(tmp_path):
    bundle = _skill(tmp_path / "bundle")
    run_dir = _completed_run(tmp_path / "results" / "bundle" / "20261110_010001", retained_evidence=True)

    report = render_agent_eval_html_report(bundle, run_dir, include_benchmark=True, use_llm_judge=False)

    assert report == run_dir / "report.html"
    html = report.read_text(encoding="utf-8")
    assert "Component loading" in html
    card = (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")
    assert "### Component loading" in card
    assert "# Plugin Benchmark: bundle" in card and "# Skill Benchmark:" not in card
    # Every row of the saved snapshot's coverage section reaches the card the run wrote.
    saved = load_plugin_runtime_report(run_dir).payload()
    coverage = next(section for section in saved["sections"] if section["key"] == "coverage")
    assert coverage["rows"]
    assert "### Activation coverage" in card
    for row in coverage["rows"]:
        assert str(row[2]) in card


def test_a_skill_run_keeps_its_documents_unchanged(tmp_path, monkeypatch):
    skill = _skill(tmp_path / "skill")
    run_dir = _completed_run(tmp_path / "results" / "skill" / "20261110_010001", retained_evidence=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("A skill run must not be composed with runtime evidence")

    monkeypatch.setattr(plugin_reports_module, "render_plugin_report", forbidden)
    render_agent_eval_html_report(skill, run_dir, include_benchmark=True, use_llm_judge=False)

    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Component loading" not in html
    result = agent_eval_result_from_directory(skill, run_dir, env_mode=None, engine_result=None, use_llm_judge=False)
    expected = tmp_path / "expected-card.md"
    BenchmarkReporter(skill_name=publication_target_name(skill) or skill.name, report_scope="tier3").save(
        [result], expected
    )
    assert (run_dir / "tier3-benchmark.md").read_bytes() == expected.read_bytes()
    assert "# Skill Benchmark: skill" in expected.read_text(encoding="utf-8")


def test_unreadable_retained_evidence_falls_back_to_the_plain_documents(tmp_path):
    bundle = _skill(tmp_path / "bundle")
    run_dir = _completed_run(tmp_path / "results" / "bundle" / "20261110_010001", retained_evidence=False)
    (run_dir / RUNTIME_REPORT_FILENAME).write_text("not json", encoding="utf-8")

    render_agent_eval_html_report(bundle, run_dir, include_benchmark=True, use_llm_judge=False)

    assert "Component loading" not in (run_dir / "report.html").read_text(encoding="utf-8")
    assert "# Skill Benchmark: bundle" in (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")


def test_runtime_snapshot_cannot_relabel_a_different_scored_run(tmp_path):
    skill = _skill(tmp_path / "skill")
    donor = _completed_run(tmp_path / "results" / "bundle" / "20261110_010001", retained_evidence=True)
    recipient = _completed_run(tmp_path / "results" / "skill" / "20261110_010007", retained_evidence=False)
    (recipient / RUNTIME_REPORT_FILENAME).write_bytes((donor / RUNTIME_REPORT_FILENAME).read_bytes())

    report = render_agent_eval_html_report(skill, recipient, include_benchmark=True, use_llm_judge=False)

    html = report.read_text(encoding="utf-8")
    assert ">Skill evaluation<" in html
    assert ">Skill Lift<" in html
    assert "Component loading" not in html
    assert "<li>Saved plugin runtime evidence is unavailable</li>" in html
    assert "# Skill Benchmark: skill" in (recipient / "tier3-benchmark.md").read_text(encoding="utf-8")
    # Standalone snapshot replay still accepts an explicitly selected, relocated artifact.
    assert load_plugin_runtime_report(recipient).payload()["run_id"] == donor.name


def test_rendering_through_latest_keeps_bundle_arm_and_lift_wording(tmp_path):
    bundle = _skill(tmp_path / "bundle")
    run_dir = _completed_run(tmp_path / "results" / "bundle" / "20261110_010001", retained_evidence=True)
    latest = run_dir.with_name("latest")
    try:
        latest.symlink_to(run_dir.name, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    report = render_agent_eval_html_report(bundle, latest, use_llm_judge=False)

    assert report == run_dir / "report.html"
    html = report.read_text(encoding="utf-8")
    assert ">Plugin evaluation<" in html
    assert ">Lift over baseline<" in html
    assert ">Skill Lift<" not in html


def test_a_rejected_card_destination_leaves_no_half_written_pair(tmp_path):
    bundle = _skill(tmp_path / "bundle")
    run_dir = _completed_run(tmp_path / "results" / "bundle" / "20261110_010001", retained_evidence=True)
    outside = tmp_path / "outside.md"
    outside.write_text("untouched\n", encoding="utf-8")
    try:
        (run_dir / "tier3-benchmark.md").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(UnsafeReportPathError, match="destination is a symlink"):
        render_agent_eval_html_report(bundle, run_dir, include_benchmark=True, use_llm_judge=False)

    assert not (run_dir / "report.html").exists()
    assert outside.read_text(encoding="utf-8") == "untouched\n"
