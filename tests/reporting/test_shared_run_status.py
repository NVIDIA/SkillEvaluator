# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import copy
import json
import re

import pytest

from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.reporting.run_status import Status, resolve_run_status


def failure_and_missing():
    result = ValidationResult(validator_name="Security")
    result.add_finding(
        Finding(
            category="SECURITY",
            severity=Severity.HIGH,
            check_name="blocked",
            message="Unsafe declaration",
            file_path="manifest.json",
        )
    )
    result.mark_scan_incomplete("scanner")
    return result


def test_real_failure_outranks_missing_evidence_in_same_result():
    result = failure_and_missing()
    status = resolve_run_status([result])
    assert status.headline == Status.FAILED
    assert status.of(result) == Status.FAILED
    assert status.missing == ("scanner",)


def test_failure_outranks_missing_evidence_in_another_result():
    missing = ValidationResult(validator_name="Missing")
    missing.mark_scan_incomplete("missing-tool")
    failed = ValidationResult(validator_name="Failed")
    failed.add_error("failed check")
    assert resolve_run_status([missing, failed]).headline == Status.FAILED
    assert resolve_run_status([failed, missing]).headline == Status.FAILED


def test_advisory_missing_evidence_does_not_change_exit_gate():
    missing = ValidationResult(validator_name="Advisory")
    missing.mark_scan_incomplete("optional-tool")
    missing.metadata["gating"] = {"tier": 2, "blocking": False}
    status = resolve_run_status([missing])
    assert status.headline == Status.PASSED
    assert status.of(missing) == Status.INCOMPLETE
    assert status.advisory
    assert status.publication == Status.INCOMPLETE


def test_clean_skip_is_distinct_from_pass():
    skipped = ValidationResult(validator_name="Skipped", metadata={"skipped": True})
    status = resolve_run_status([skipped])
    assert status.of(skipped) == Status.SKIPPED
    assert status.tiers[1].status == Status.SKIPPED


def test_report_surfaces_share_failure_precedence():
    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.json_reporter import JSONReporter
    from skillevaluator.reporting.markdown import MarkdownReporter
    from skillevaluator.reporting.sarif_reporter import SARIFReporter

    result = failure_and_missing()
    data = json.loads(JSONReporter().render_all([result]))
    assert data["overall_status"] == "failed"
    assert data["results"][0]["status"] == "failed"
    terminal = re.sub(r"\x1b\[[0-9;]*m", "", CLIReporter().render_all([result]))
    assert "[FAIL]" in terminal
    assert "**Status:** ❌ FAILED" in MarkdownReporter().render_all([result])
    html = HTMLReporter().render_all([result])
    embedded = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert embedded is not None
    html_data = json.loads(embedded.group(1))
    assert html_data["summary"]["status"] == "failed"
    assert html_data["results"][0]["status"] == "failed"
    sarif = json.loads(SARIFReporter().render_all([result]))
    assert sarif["runs"][0]["properties"]["status"] == "failed"


_REFERENCES = {"skillspector_reference_summary": {"affected_artifacts": 2, "reference_occurrences": 3}}


@pytest.mark.parametrize(
    ("name", "metadata", "blocking", "details", "heading", "failed", "incomplete"),
    [
        (
            "AGENT_EVAL",
            {"agent_eval": {"verdict": "fail", "summary": {"verdict": "fail"}}},
            False,
            True,
            "### ❌ AGENT_EVAL",
            1,
            0,
        ),
        (
            "AGENT_EVAL",
            {"agent_eval": {"verdict": "inconclusive", "summary": {"verdict": "inconclusive"}}},
            False,
            True,
            "### ⚠️ INCOMPLETE AGENT_EVAL",
            0,
            1,
        ),
        (
            "AGENT_EVAL",
            {"agent_eval": {"verdict": "incomplete", "summary": {"verdict": "incomplete"}}},
            False,
            True,
            "### ⚠️ INCOMPLETE AGENT_EVAL",
            0,
            1,
        ),
        (
            "QUALITY",
            {"quality_scores": {"grade": "B"}, "confirmed_failure": True},
            False,
            True,
            "### ❌ B QUALITY",
            1,
            0,
        ),
        ("SECURITY", _REFERENCES, True, True, "### ❌ SECURITY", 1, 0),
        ("SECURITY", _REFERENCES, True, False, "### ❌ SECURITY", 1, 0),
    ],
    ids=[
        "tier3-fail",
        "tier3-inconclusive",
        "tier3-budget-incomplete",
        "graded-confirmed-failure",
        "blocking-finding",
        "blocking-no-details",
    ],
)
def test_markdown_and_terminal_reports_show_a_result_stored_as_passed_by_its_status(
    name, metadata, blocking, details, heading, failed, incomplete, monkeypatch
):
    from io import StringIO

    from rich.console import Console

    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.markdown import MarkdownReporter

    schema = ValidationResult(validator_name="SCHEMA")
    schema.add_success("schema", "Schema passed")
    # Stored as passed: a completed Tier 3 run whatever its verdict, a graded result with a confirmed failure,
    # and a result with a blocking finding.
    result = ValidationResult(validator_name=name)
    if details:
        result.add_success(name.lower(), f"{name} complete")
    result.metadata.update(metadata)
    if blocking:
        result.add_finding(failure_and_missing().findings[0])
        result.passed = True

    markdown = MarkdownReporter().render_all([schema, result])
    html = HTMLReporter().render_all([schema, result])
    embedded = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert embedded is not None
    assert json.loads(embedded.group(1))["summary"]["passed_count"] == 1
    assert "| ✅ Passed | 1 |" in markdown
    assert f"| ❌ Failed | {failed} |" in markdown
    assert f"| ⚠️ Incomplete | {incomplete} |" in markdown
    lines = markdown.splitlines()
    assert heading in lines
    # The body follows the status too: no [OK] mark, no "All checks passed", no non-blocking label, and no
    # error and warning counts stored while the result passed. A blocking finding is listed after a blank line.
    assert (f"- **{name.lower()}**: {name} complete" in lines) is details
    assert "- All checks passed" not in lines
    assert "Non-blocking findings" not in markdown
    assert not any(re.fullmatch(r"\*\*\d+ errors, \d+ warnings\*\*", line) for line in lines)
    table = "| Severity | Issue | Location |"
    assert (table in lines) is blocking
    assert not blocking or lines[lines.index(table) - 1] == ""
    referenced = any(line.startswith("- skillspector could not completely inspect 2 referenced") for line in lines)
    assert referenced is (metadata is _REFERENCES)

    # The terminal report too: its table row and its result block carry no pass mark, and the block keeps
    # the details without [OK] and the reference summary of a failed result.
    monkeypatch.setenv("COLUMNS", "200")
    terminal = [
        line.rstrip() for line in re.sub(r"\x1b\[[0-9;]*m", "", CLIReporter().render_all([schema, result])).splitlines()
    ]
    (row,) = [line for line in terminal if line.startswith(f"│ {name} ")]
    assert "checks passed" not in row and "│ OK " not in row
    (schema_row,) = [line for line in terminal if line.startswith("│ SCHEMA ")]
    assert "PASS" in schema_row and "1 checks passed" in schema_row
    assert "[PASS] Validation passed" not in terminal and not any("[OK]" in line for line in terminal)
    assert ("[FAIL] Validation failed" in terminal) is blocking
    assert (f"  {name.lower()}: {name} complete" in terminal) is (blocking and details)
    referenced = any(line.startswith("  skillspector could not completely inspect 2 referenced") for line in terminal)
    assert referenced is (metadata is _REFERENCES)

    # The interim summary printed before Tier 3 runs keeps the passing row, and a result that really failed
    # lists no details.
    console = Console(file=StringIO(), width=200)
    CLIReporter(console).print_summary([schema, result])
    summary = re.sub(r"\x1b\[[0-9;]*m", "", console.file.getvalue()).splitlines()
    (schema_row,) = [line for line in summary if line.startswith("│ SCHEMA ")]
    assert "PASS" in schema_row and "1 checks passed" in schema_row
    really_failed = copy.deepcopy(result)
    really_failed.passed = False
    terminal = re.sub(r"\x1b\[[0-9;]*m", "", CLIReporter().render_all([really_failed])).splitlines()
    assert "Details:" not in terminal and f"  {name.lower()}: {name} complete" not in terminal


@pytest.mark.parametrize(
    ("verdict", "mark"),
    [("pass", "✓ pass"), ("fail", "✗ fail"), ("inconclusive", "! incomplete"), ("incomplete", "! incomplete")],
)
def test_compact_view_closes_the_tier3_block_by_the_run_status(tmp_path, monkeypatch, verdict, mark):
    from click.testing import CliRunner

    import skillevaluator.cli as cli_module

    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: skill\ndescription: Use when testing.\n---\n# Skill\n", encoding="utf-8"
    )
    # A completed run is stored as passed whatever its verdict.
    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = {
        "execution_status": "succeeded",
        "verdict": verdict,
        "summary": {"verdict": verdict},
    }
    result.add_success("agent_eval", f"Tier 3 evaluation complete: verdict {verdict.upper()}")
    monkeypatch.setattr(cli_module, "run_validation", lambda _path, **_kwargs: [])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", lambda *_args, **_kwargs: result)
    monkeypatch.setenv("COLUMNS", "120")

    outcome = CliRunner().invoke(
        cli_module.cli, ["validate", str(skill), "--tiers", "1,3", "--no-autopilot", "-o", str(tmp_path / "out")]
    )

    # Tier 3 is advisory, so the run passes; the Tier 1 block passes and the Tier 3 block shows the run's status.
    assert outcome.exit_code == 0, outcome.output
    output = re.sub(r"\x1b\[[0-9;]*m", "", outcome.output)
    assert re.findall(r"(✓ pass|✗ fail|! incomplete) · ", output) == ["✓ pass", mark]


@pytest.mark.parametrize(
    ("verdict", "headline"),
    [
        ("fail", "Changes required: AGENT_EVAL failed in Tier 3"),
        ("neutral", "Changes required: AGENT_EVAL failed in Tier 3"),
        ("inconclusive", "Incomplete: AGENT_EVAL was incomplete in Tier 3"),
        ("incomplete", "Incomplete: AGENT_EVAL was incomplete in Tier 3"),
    ],
)
def test_verdict_panel_names_a_blocking_tier3_run_stored_as_passed(tmp_path, monkeypatch, verdict, headline):
    from click.testing import CliRunner

    import skillevaluator.cli as cli_module

    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: skill\ndescription: Use when testing.\n---\n# Skill\n", encoding="utf-8"
    )
    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = {
        "execution_status": "succeeded",
        "verdict": verdict,
        "summary": {"verdict": verdict},
    }
    result.add_success("agent_eval", f"Tier 3 evaluation complete: verdict {verdict.upper()}")
    monkeypatch.setattr(cli_module, "run_validation", lambda _path, **_kwargs: [])
    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli_module, "_run_agent_eval_or_skip", lambda *_args, **_kwargs: result)
    monkeypatch.setenv("COLUMNS", "120")

    args = ["validate", str(skill), "--tiers", "1,3", "--no-autopilot", "--block-on-agent-eval"]
    outcome = CliRunner().invoke(cli_module.cli, [*args, "-o", str(tmp_path / "out")])

    # The run is stored as passed, but Tier 3 blocks and fails the gate: the panel names it and says what to do.
    assert outcome.exit_code == 1, outcome.output
    output = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", outcome.output).split())
    assert f"{headline} · exit 1" in output
    assert "fix see what to fix above, then rerun" in output


@pytest.mark.parametrize(
    ("verdict", "heading", "mark"),
    [
        ("fail", "### ❌ AGENT_EVAL", ""),
        ("inconclusive", "### ⚠️ INCOMPLETE AGENT_EVAL", ""),
        ("incomplete", "### ⚠️ INCOMPLETE AGENT_EVAL", ""),
        ("pass", "### ✅ AGENT_EVAL", "[OK] "),
    ],
)
def test_markdown_and_terminal_mark_a_retained_tier3_message_by_its_status(verdict, heading, mark):
    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.json_reporter import JSONReporter
    from skillevaluator.reporting.markdown import MarkdownReporter
    from skillevaluator.reporting.retained import retained_results

    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = {"execution_status": "succeeded", "verdict": verdict}
    result.add_success("agent_eval", f"Tier 3 evaluation complete: verdict {verdict.upper()}")
    payload = json.loads(JSONReporter().render_all([result]))
    # A retained report that keeps the legacy messages and no success details.
    payload["results"][0]["success_details"] = []
    [retained] = retained_results(payload)
    assert retained.messages == [f"[OK] agent_eval: Tier 3 evaluation complete: verdict {verdict.upper()}"]

    lines = MarkdownReporter().render_all([retained]).splitlines()
    assert heading in lines
    assert f"- {mark}agent_eval: Tier 3 evaluation complete: verdict {verdict.upper()}" in lines

    # Where Tier 3 blocks, the terminal report prints the message of a failed or passed run, marked the same way.
    retained.metadata["gating"] = {"tier": 3, "blocking": True}
    terminal = [
        line.rstrip() for line in re.sub(r"\x1b\[[0-9;]*m", "", CLIReporter().render_all([retained])).splitlines()
    ]
    message = f"agent_eval: Tier 3 evaluation complete: verdict {verdict.upper()}"
    assert (f"  {mark}{message}" in terminal) is (verdict in ("fail", "pass"))
    assert verdict == "pass" or not any(f"[OK] {message}" in line for line in terminal)


@pytest.mark.parametrize("blocking", [False, True])
def test_a_budget_stopped_tier3_run_reads_incomplete_and_older_reports_still_load(blocking, monkeypatch):
    import xml.etree.ElementTree as ET

    from skillevaluator.evaluation.tier3_report import _validation_result_from_payload, build_agent_eval_payload
    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.json_reporter import JSONReporter
    from skillevaluator.reporting.junit_reporter import JUnitReporter
    from skillevaluator.reporting.retained import RetainedReportError, retained_results
    from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS
    from skillevaluator.tier3.harbor.run_budget import BudgetController

    budget = BudgetController(max_agent_tokens=10, planned=4)
    budget.admit(agent="agent", arm="with", case_id="case", attempt=1)
    budget.record_usage({"total_tokens": 20})
    budget.admit(agent="agent", arm="with", case_id="case", attempt=2)
    scores, baseline = dict.fromkeys(DEFAULT_METRICS, 1.0), dict.fromkeys(DEFAULT_METRICS, 0.5)
    condition = {"execution_status": "succeeded", "expected_attempts": 1, "scored_attempts": 1}
    agent = {
        "model": "test-model",
        "execution_status": "succeeded",
        "expected_attempts": 2,
        "scored_attempts": 2,
        "with_skill": scores,
        "without_skill": baseline,
        "rewards": [{**scores, "entry_id": "case", "trial_id": "case__attempt1"}],
        "rewards_baseline": [{**baseline, "entry_id": "case", "trial_id": "case__attempt1"}],
        "conditions": {"with_skill": dict(condition), "without_skill": dict(condition)},
    }
    payload = build_agent_eval_payload(
        "demo", {"agent": agent}, run_config={"budget": budget.metadata()}, use_llm_judge=False
    )
    result = _validation_result_from_payload(payload)
    result.metadata["gating"] = {"tier": 3, "blocking": blocking}
    assert (payload["execution_status"], payload["verdict"], result.passed) == ("succeeded", "incomplete", True)
    assert resolve_run_status([result]).of(result) == Status.INCOMPLETE
    # Wide enough that Rich keeps the budget reason on one line in any terminal.
    monkeypatch.setenv("COLUMNS", "200")
    cli = re.sub(r"\x1b\[[0-9;]*m", "", CLIReporter().render_all([result]))
    assert "planned attempts not run" in " ".join(cli.split())
    # JUnit skips the run, with the budget's reason, where Tier 3 is advisory, and fails it where Tier 3 blocks.
    junit = ET.fromstring(JUnitReporter().render_all([result]))
    outcomes = [child for case in junit.iter("testcase") for child in case if child.tag != "system-out"]
    assert [child.tag for child in outcomes] == ["failure" if blocking else "skipped"]
    assert blocking or "planned attempts not run" in outcomes[0].attrib["message"]

    report = json.loads(JSONReporter().render_all([result]))
    assert report["results"][0]["status"] == "incomplete"
    assert report["overall_status"] == ("incomplete" if blocking else "passed")
    assert retained_results(copy.deepcopy(report))
    # A report written before this change recorded the run as passed, and the
    # run as failed when Tier 3 blocks. It still loads, and reads incomplete.
    report["results"][0]["status"] = "passed"
    report["overall_status"] = "failed" if blocking else "passed"
    [retained] = retained_results(copy.deepcopy(report))
    assert resolve_run_status([retained]).of(retained) == Status.INCOMPLETE
    report["results"][0]["status"] = "failed"
    with pytest.raises(RetainedReportError, match="Result status contradicts evidence"):
        retained_results(report)
    # The allowance stays narrow: an inconclusive run recorded as passed is still rejected.
    inconclusive = copy.deepcopy(report)
    inconclusive["results"][0]["status"] = "passed"
    tier3 = inconclusive["results"][0]["tier3"]
    tier3["verdict"] = tier3["summary"]["verdict"] = "inconclusive"
    with pytest.raises(RetainedReportError, match="Result status contradicts evidence"):
        retained_results(inconclusive)
    if blocking:
        # So is an overall status edited to passed in an older report, or to failed in a new one.
        older = copy.deepcopy(report)
        older["results"][0]["status"] = older["overall_status"] = "passed"
        current = json.loads(JSONReporter().render_all([result]))
        current["overall_status"] = "failed"
        for edited in (older, current):
            with pytest.raises(RetainedReportError, match="Overall status contradicts retained results"):
                retained_results(edited)


def test_inconclusive_tier3_cannot_hide_a_confirmed_security_failure():
    result = failure_and_missing()
    result.validator_name = "AGENT_EVAL"
    result.metadata["agent_eval"] = {"verdict": "inconclusive", "summary": {"verdict": "inconclusive"}}
    status = resolve_run_status([result])
    assert status.of(result) == Status.FAILED
    assert status.headline == Status.FAILED
    assert status.missing == ("scanner",)


def test_confirmed_legacy_failure_survives_separate_missing_evidence():
    result = ValidationResult(validator_name="Code Integrity & Hygiene")
    result.add_error("Banned dependency found in one audited member")
    result.metadata["confirmed_failure"] = True
    result.mark_scan_incomplete("another-member")
    status = resolve_run_status([result])
    assert status.headline == Status.FAILED
    assert status.of(result) == Status.FAILED


def test_confirmed_failure_survives_a_folder_merge():
    """A folder keeps a member's confirmed failure; a member's gate failure alone stays missing evidence."""
    confirmed = ValidationResult(validator_name="Security Scan")
    confirmed.fail_gate("hooks/hooks.json: these hooks cannot pass this check")
    confirmed.metadata["confirmed_failure"] = True
    confirmed.mark_scan_incomplete("scanner")
    incomplete = ValidationResult(validator_name="Security Scan")
    incomplete.fail_gate("scanner reports incomplete analysis")
    incomplete.mark_scan_incomplete("scanner")

    for members, expected in (((confirmed, incomplete), Status.FAILED), ((incomplete,), Status.INCOMPLETE)):
        folder = ValidationResult(validator_name="Security Scan")
        for index, member in enumerate(members):
            folder.merge_with_prefix(member, f"skill-{index}")
        status = resolve_run_status([folder])
        assert status.of(folder) == expected
        assert status.headline == expected
        assert status.missing == ("scanner",)


def test_missing_scanner_process_error_alone_remains_incomplete():
    result = ValidationResult(validator_name="Scanner")
    result.add_error("The scanner produced no trustworthy report")
    result.mark_scan_incomplete("scanner")
    assert resolve_run_status([result]).headline == Status.INCOMPLETE


def test_resolved_results_are_classified_once(monkeypatch):
    from skillevaluator.reporting import run_status

    classified = []
    classify = run_status.result_status

    def track(result):
        classified.append(result)
        return classify(result)

    monkeypatch.setattr(run_status, "result_status", track)
    result = ValidationResult(validator_name="Static")
    status = resolve_run_status([result])
    assert status.of(result) == Status.PASSED
    assert status.of(result) == Status.PASSED
    assert classified == [result]


def test_unknown_results_are_classified_from_their_current_state():
    status = resolve_run_status([])
    result = ValidationResult(validator_name="Unknown")
    assert status.of(result) == Status.PASSED
    result.add_error("Failed after the run status was resolved")
    assert status.of(result) == Status.FAILED


def test_incomplete_results_scan_blocking_findings_once(monkeypatch):
    from skillevaluator.reporting import run_status

    scanned = []
    blocking_finding = run_status._blocking_finding

    def track(result):
        scanned.append(result)
        return blocking_finding(result)

    monkeypatch.setattr(run_status, "_blocking_finding", track)
    result = ValidationResult(validator_name="Scanner")
    result.mark_scan_incomplete("scanner")
    assert run_status.result_status(result) == Status.INCOMPLETE
    assert scanned == [result]


def test_gate_status_does_not_repeat_publication_payload_analysis(monkeypatch):
    from types import SimpleNamespace

    from skillevaluator.reporting import run_status

    calls = []

    def assess(*_args, **_kwargs):
        calls.append(True)
        return SimpleNamespace(status="incomplete")

    monkeypatch.setattr(run_status, "assess_publication", assess)
    status = resolve_run_status([ValidationResult(validator_name="Static")])
    assert status.headline == Status.PASSED
    assert calls == []
    assert status.publication == Status.INCOMPLETE
    assert status.publication == Status.INCOMPLETE
    assert calls == [True]


def test_cli_and_markdown_distinguish_explicit_na_from_missing_scores():
    from skillevaluator.reporting.cli import CLIReporter
    from skillevaluator.reporting.markdown import MarkdownReporter

    result = ValidationResult(validator_name="AGENT_EVAL")
    result.metadata["agent_eval"] = {
        "evaluators": {
            "accuracy": {
                "with_skill": None,
                "baseline": None,
                "lift": None,
                "with_skill_status": "not_applicable",
                "baseline_status": "missing",
            }
        }
    }
    terminal = CLIReporter().render(result)
    assert "N/A" in terminal and "NO SCORE" in terminal
    markdown = MarkdownReporter().render_all([result])
    assert "| Accuracy | N/A | NO SCORE | N/A |" in markdown
