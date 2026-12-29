# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Completed-agent display never changes whole-run publication evidence."""

from __future__ import annotations

import copy
import io

import pytest
from rich.console import Console

from skillevaluator.evaluation.tier3_report import build_agent_eval_payload
from skillevaluator.models import ValidationResult
from skillevaluator.reporting import BenchmarkReporter, HTMLReporter
from skillevaluator.reporting.base import UnsafeReportPathError, assess_publication
from skillevaluator.reporting.cli import CLIReporter
from skillevaluator.reporting.tier3_scope import completed_agent_result
from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS


def result_with_completed_peer(*, baseline=0.4, peer_failed=True):
    conditions = {
        arm: {"execution_status": "succeeded", "execution_errors": [], "expected_attempts": 1, "scored_attempts": 1}
        for arm in ("with_skill", "without_skill")
    }
    agents = {
        "opencode": {
            "with_skill": dict.fromkeys(DEFAULT_METRICS, 0.8),
            "without_skill": dict.fromkeys(DEFAULT_METRICS, baseline),
            "execution_status": "succeeded",
            "execution_errors": [],
            "expected_attempts": 2,
            "scored_attempts": 2,
            "conditions": conditions,
            "num_trials": 1,
            "num_trials_baseline": 1,
        }
    }
    if peer_failed:
        agents["codex"] = {
            "execution_status": "failed",
            "execution_errors": ["Agent setup failed"],
            "with_skill": {},
            "without_skill": {},
        }
    payload = build_agent_eval_payload(
        "demo",
        agents,
        dataset=[{"id": "case-a"}],
        attempt_policy={"max_attempts": 1, "stop_on_pass": False, "pass_threshold": 0.5},
        use_llm_judge=False,
    )
    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = payload
    if peer_failed:
        result.add_error("Agent setup failed")
    return result


@pytest.mark.parametrize("baseline,lift", [(0.4, "+0.4000"), (0.9, "-0.1000"), (0.8, "+0.0000")])
def test_scoped_reports_show_completed_agent_and_signed_lift(baseline, lift):
    result = result_with_completed_peer(baseline=baseline)
    original = copy.deepcopy(result)
    assessment = assess_publication([result])
    benchmark = BenchmarkReporter(report_scope="tier3").render(result)
    html = HTMLReporter(report_scope="tier3").render(result)
    assert "score **0.8000** (80.00%)" in benchmark
    assert lift in benchmark
    assert "Needs attention" in benchmark
    assert "Publication: **NOT ASSESSED**" in benchmark
    assert "Publication blocked" not in benchmark
    assert "Completed-agent result" in html
    assert ">0.80</div>" in html
    assert 'data-publication-status="not-assessed"' in html
    assert "Agent setup failed" in html
    assert result == original
    assert assess_publication([result]) == assessment
    assert assessment.status != "pass"


@pytest.mark.parametrize(
    "threshold,score_text,percent_text",
    [(0.5, "0.50", "50%"), (0.625, "0.625", "62.5%"), (0.554, "0.554", "55.4%"), (0.0, "0.00", "0%")],
)
def test_reports_preserve_attempt_pass_threshold(threshold, score_text, percent_text):
    result = result_with_completed_peer(peer_failed=False)
    payload = result.metadata["agent_eval"]
    payload["attempt_policy"].update(max_attempts=2, stop_on_pass=True, pass_threshold=threshold)
    payload["verdict_policy"]["attempt_pass_threshold"] = threshold
    payload["trials"] = [{"agent": "opencode", "trial_id": "case-a__1", "overall": threshold}]
    case = {
        "passed": True,
        "attempts_used": 1,
        "best_score": threshold,
        "attempts": [{"attempt": 1, "score": threshold, "passed": True}],
    }
    payload["pass_at_k"]["with_skill"] = {"k": 2, "rate": 1.0, "cases": {"case-a": case}}
    payload["agents"]["opencode"]["pass_at_k"] = payload["pass_at_k"]

    html = HTMLReporter(report_scope="tier3").render(result)
    benchmark = BenchmarkReporter(report_scope="tier3").render(result)
    for report in (html, benchmark):
        assert f"attempt passes at Overall ≥ {score_text} when" in report
    assert f"{score_text} counts as passed for Pass@2" in html
    assert f"pass threshold &ge; {score_text}," in html
    assert f"The {percent_text} attempt pass threshold" in benchmark
    table = html.split('id="t3-attempts-table"', 1)[1].split("</table>", 1)[0]
    assert f"A1: {score_text} PASS" in table
    assert f">{score_text}</span>" in table


@pytest.mark.parametrize("threshold,best", [(0.5, 0.4999), (0.625, 0.6249)])
def test_attempt_details_preserve_scores_just_below_the_threshold(threshold, best):
    result = result_with_completed_peer(peer_failed=False)
    payload = result.metadata["agent_eval"]
    payload["attempt_policy"].update(max_attempts=2, pass_threshold=threshold)
    payload["verdict_policy"]["attempt_pass_threshold"] = threshold
    payload["trials"] = [
        {"agent": "opencode", "trial_id": "case-a__1", "overall": 0.4321},
        {"agent": "opencode", "trial_id": "case-a__2", "overall": best},
    ]
    case = {
        "passed": False,
        "best_score": best,
        "attempts": [
            {"attempt": 1, "score": 0.4321, "passed": False},
            {"attempt": 2, "score": best, "passed": False},
        ],
    }
    payload["agents"]["opencode"]["pass_at_k"]["with_skill"] = {"k": 2, "rate": 0.0, "cases": {"case-a": case}}

    html = HTMLReporter(report_scope="tier3").render(result)
    table = html.split('id="t3-attempts-table"', 1)[1].split("</table>", 1)[0]
    assert "A1: 0.43 FAIL" in table
    assert f"A2: {best} FAIL" in table
    assert f">{best}</span>" in table


@pytest.mark.parametrize(
    "arm_threshold,policy_threshold,passing,failing",
    [(0.625, 0.5, 0.625, 0.6249), (None, 0.626, 0.626, 0.6259), (None, None, 0.5001, 0.4999)],
)
def test_case_tables_preserve_scores_near_the_pass_threshold(arm_threshold, policy_threshold, passing, failing):
    result = result_with_completed_peer(peer_failed=False)
    payload = result.metadata["agent_eval"]
    payload["attempt_policy"]["pass_threshold"] = policy_threshold
    arm = {
        "k": 1,
        "rate": 0.5,
        "cases": {
            "case-a": {"passed": True, "attempts_used": 1, "best_score": passing},
            "case-b": {"passed": False, "attempts_used": 1, "best_score": failing},
        },
    }
    if arm_threshold is not None:
        arm["pass_threshold"] = arm_threshold
    payload["pass_at_k"]["with_skill"] = arm
    payload["agents"]["opencode"]["pass_at_k"] = payload["pass_at_k"]

    output = io.StringIO()
    CLIReporter._print_agent_eval_tables(payload, Console(file=output, width=220, color_system=None))
    for case_id, score, verdict in (("case-a", passing, "PASS"), ("case-b", failing, "FAIL")):
        row = next(line for line in output.getvalue().splitlines() if case_id in line)
        assert [cell.strip() for cell in row.split("│")[2:4]] == [str(score), verdict]

    benchmark = BenchmarkReporter(report_scope="tier3").render(result)
    assert f"| case-b | {failing} |" in benchmark


@pytest.mark.parametrize("peer_failed,quality_failed", [(True, True), (False, False)])
def test_benchmark_headline_matches_completed_agent_row(peer_failed, quality_failed):
    result = result_with_completed_peer(peer_failed=peer_failed)
    payload = result.metadata["agent_eval"]
    if quality_failed:
        payload["agents"]["opencode"]["required_checks"] = {
            "with_skill": {"passed": 0, "scored": 1, "wrong_answer": 1, "security": 0}
        }
    assert payload["verdict"] == ("neutral" if peer_failed else "pass")
    completed = completed_agent_result(payload)
    assert completed["verdict"] == ("fail" if quality_failed else "pass")
    benchmark = BenchmarkReporter(report_scope="tier3").render(result)
    assert benchmark.startswith(f"> **Tier 3 completed-agent result: {completed['verdict'].upper()}**")
    assert f"| Tier 3 | Live agent evaluation | **{completed['verdict'].upper()}** |" in benchmark
    if quality_failed:
        assert completed["reason"] in benchmark.splitlines()[0]
        assert "Needs attention" in benchmark


@pytest.mark.parametrize("run_verdict", ["neutral", "pass", "fail", None])
def test_benchmark_headline_without_completed_agent_names_missing_evidence(run_verdict):
    result = result_with_completed_peer()
    payload = result.metadata["agent_eval"]
    payload["agents"]["opencode"]["scored_attempts"] = 0
    payload["verdict"] = run_verdict
    assert completed_agent_result(payload) is None
    benchmark = BenchmarkReporter(report_scope="tier3").render(result)
    assert benchmark.startswith("> **Tier 3: No complete agent result**")
    assert "Tier 3 completed-agent result:" not in benchmark


def test_default_report_keeps_publication_gate_and_format():
    result = result_with_completed_peer()
    benchmark = BenchmarkReporter().render(result)
    html = HTMLReporter().render(result)
    assert "Overall verdict: FAIL" in benchmark
    assert 'data-publication-status="fail"' in html
    assert "## Results at a Glance" in benchmark
    assert "## Tier Status" in benchmark


@pytest.mark.parametrize("execution_status", ["succeeded", "failed"])
def test_quality_failure_does_not_invent_execution_failure(execution_status):
    result = result_with_completed_peer(peer_failed=False)
    payload = result.metadata["agent_eval"]
    payload["verdict"] = payload["summary"]["verdict"] = "fail"
    payload["execution_status"] = payload["summary"]["execution_status"] = execution_status
    payload["verdict_reason"] = "1 of 2 cases failed: 1 goal not met"

    display = HTMLReporter._tier3_report_data([result])
    html = HTMLReporter(report_scope="tier3").render(result)

    assert display["verdict"] == "fail"
    assert display["execution_status"] == display["summary"]["execution_status"] == execution_status
    assert completed_agent_result(display)["needs_attention"] == (execution_status == "failed")
    assert ("Other execution failures need attention" in html) == (execution_status == "failed")


@pytest.mark.parametrize("corruption", ["bool", "nan", "missing", "errors", "coverage", "conditions"])
def test_no_completed_summary_for_invalid_agent_evidence(corruption):
    result = result_with_completed_peer()
    payload = result.metadata["agent_eval"]
    agent = payload["agents"]["opencode"]
    assert completed_agent_result(payload)
    if corruption == "bool":
        agent["with_skill"] = True
    elif corruption == "nan":
        agent["with_skill"] = float("nan")
    elif corruption == "missing":
        agent["with_skill"] = None
    elif corruption == "errors":
        agent["execution_errors"] = ["failed"]
    elif corruption == "coverage":
        agent["scored_attempts"] = 1
    elif corruption == "conditions":
        agent["conditions"]["with_skill"]["execution_status"] = "failed"
    assert completed_agent_result(payload) is None


def test_incompatible_basis_has_no_invented_lift():
    result = result_with_completed_peer()
    payload = result.metadata["agent_eval"]
    payload["agents"]["opencode"]["metrics_without_skill"] = ["accuracy"]
    summary = completed_agent_result(payload)
    assert summary["score"] == 0.8
    assert summary["lift"] is None


@pytest.mark.parametrize("reporter", [BenchmarkReporter, HTMLReporter])
def test_scope_cannot_hide_other_tier_results(reporter):
    with pytest.raises(ValueError, match="cannot hide"):
        reporter(report_scope="tier3").render_all([ValidationResult(validator_name="MANIFEST")])
    with pytest.raises(ValueError, match="report_scope"):
        reporter(report_scope="anything")


def test_scope_does_not_accept_partial_dataset_coverage():
    result = result_with_completed_peer()
    payload = result.metadata["agent_eval"]
    payload["dataset_summary"]["total_tasks"] = 32
    assert completed_agent_result(payload) is None


def test_standard_report_pair_and_unsafe_companion_destination(tmp_path):
    import json

    from skillevaluator.evaluation.tier3_report import render_agent_eval_html_report

    skill = tmp_path / "demo"
    skill.mkdir()
    run = tmp_path / "run"
    for arm in ("with-skill", "without-skill"):
        directory = run / "opencode" / arm
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(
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
            )
        )
    report = render_agent_eval_html_report(skill, run, include_benchmark=True, use_llm_judge=False)
    assert report.is_file()
    benchmark = run / "tier3-benchmark.md"
    assert "Publication: **NOT ASSESSED**" in benchmark.read_text()
    assert "## Results at a Glance" in benchmark.read_text()
    benchmark.unlink()
    private = tmp_path / "untouched.md"
    private.write_text("preserve this file")
    benchmark.symlink_to(private)
    with pytest.raises(UnsafeReportPathError, match=r"(?i)symlink|unsafe|regular"):
        render_agent_eval_html_report(skill, run, include_benchmark=True, use_llm_judge=False)
    assert private.read_text() == "preserve this file"
    assert benchmark.is_symlink()
    assert not report.exists()


def test_without_baseline_preserves_score_without_inventing_comparison():
    result = result_with_completed_peer(peer_failed=False)
    payload = result.metadata["agent_eval"]
    agent = payload["agents"]["opencode"]
    del agent["conditions"]["without_skill"]
    agent["expected_attempts"] = agent["scored_attempts"] = 1
    summary = completed_agent_result(payload)
    assert summary["score"] == 0.8
    assert summary["baseline"] is None
    assert summary["lift"] is None
