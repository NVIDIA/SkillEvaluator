# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Incomplete scanner evidence is non-green in every report format."""

import json
import re
import xml.etree.ElementTree as ET

import pytest

from skillevaluator.models import ValidationResult
from skillevaluator.reporting import (
    BenchmarkReporter,
    CLIReporter,
    GitHubReporter,
    HTMLReporter,
    JSONReporter,
    JUnitReporter,
    MarkdownReporter,
)


def _plain(output: str) -> str:
    """Strip ANSI styling and table box-drawing, collapse wrapping whitespace."""
    output = re.sub(r"\x1b\[[0-9;]*m", "", output)
    output = re.sub(r"[─-╿]", " ", output)
    return " ".join(output.split())


def _assert_html_verdict_is_incomplete(output: str) -> None:
    """The primary result and the evidence summary say Incomplete, without a passing claim."""
    hero = output.split('<section class="agent-hero"', 1)[1].split("</section>", 1)[0]
    summary = output.split('<section class="exec-summary', 1)[1].split("</section>", 1)[0]

    assert 'hero-command-status verdict-chip warn">Incomplete</p>' in hero
    assert '<span class="verdict-chip warn">Incomplete</span>' in summary
    assert 'data-verdict="pass"' not in output
    assert "verdict-chip pass" not in output


def _incomplete_result() -> ValidationResult:
    result = ValidationResult(
        validator_name="Security Scan",
        validator_description="Detect security vulnerabilities",
    )
    result.mark_scan_incomplete("skillspector")
    result.add_warning("skillspector timed out after 300 seconds")
    return result


class TestIncompleteScanReporting:
    def test_incomplete_scan_is_a_non_green_result(self):
        result = _incomplete_result()

        assert result.passed is False
        assert result.status == "incomplete"

    def test_cli_uses_incomplete_status_and_never_pass(self):
        output = _plain(CLIReporter().render_all([_incomplete_result()]))

        assert "INCOMPLETE" in output
        assert "skillspector did not complete" in output
        assert "[PASS]" not in output

    def test_cli_report_shows_incomplete_warning(self):
        output = _plain(CLIReporter().render_all([_incomplete_result()]))

        assert "skillspector timed out after 300 seconds" in output

    def test_findings_do_not_hide_incomplete_status(self):
        result = _incomplete_result()
        result.add_error("Real finding elsewhere")
        output = _plain(CLIReporter().render_all([result]))

        assert "INCOMPLETE" in output
        assert "skillspector did not complete" in output

    def test_json_marks_overall_and_result_incomplete(self):
        payload = json.loads(JSONReporter(include_timestamp=False).render_all([_incomplete_result()]))

        assert payload["overall_passed"] is False
        assert payload["overall_status"] == "incomplete"
        assert payload["incomplete_scans"] == ["skillspector"]
        assert payload["results"][0]["passed"] is False
        assert payload["results"][0]["status"] == "incomplete"
        assert payload["results"][0]["incomplete_scans"] == ["skillspector"]

    def test_markdown_marks_incomplete_and_shows_diagnostic(self):
        output = MarkdownReporter(include_timestamp=False).render_all([_incomplete_result()])

        assert "**Status:** ⚠️ INCOMPLETE" in output
        assert "skillspector timed out after 300 seconds" in output
        assert "✅ PASSED" not in output

    def test_html_marks_incomplete_and_never_claims_a_pass(self):
        output = HTMLReporter(include_timestamp=False).render_all([_incomplete_result()])

        _assert_html_verdict_is_incomplete(output)
        assert "skillspector" in output

    def test_html_incomplete_check_among_passing_checks_is_incomplete(self):
        passing = []
        for name in ("License Compliance", "PII Scan"):
            result = ValidationResult(validator_name=name, validator_description="d")
            result.add_success(check_name=name, message="No issues")
            passing.append(result)

        output = HTMLReporter(include_timestamp=False, explicit_skill_name="demo").render_all(
            [passing[0], _incomplete_result(), passing[1]]
        )

        _assert_html_verdict_is_incomplete(output)

    def test_benchmark_blocks_publication_on_incomplete_evidence(self):
        output = BenchmarkReporter(include_timestamp=False).render_all([_incomplete_result()])

        assert "Overall verdict: INCOMPLETE" in output
        assert "skillspector" in output
        assert "incomplete" in output.lower()
        assert "suitable to proceed" not in output

    def test_clean_pass_is_not_flagged(self):
        result = ValidationResult(validator_name="Security Scan", validator_description="d")
        result.add_success(check_name="skillspector", message="No issues")
        output = _plain(CLIReporter().render_all([result]))
        assert "did not complete" not in output
        assert "INCOMPLETE" not in output

    def test_github_marks_incomplete_as_warning_not_clean(self):
        output = GitHubReporter().render_all([_incomplete_result()])
        warnings = [line for line in output.splitlines() if line.startswith("::warning")]
        assert warnings
        assert "did not complete" in warnings[0] or "timed out" in warnings[0]
        assert "1 incomplete" in output
        assert not any(line.startswith("::error") for line in output.splitlines())

    def test_junit_marks_incomplete_as_error_not_passed(self):
        root = ET.fromstring(JUnitReporter().render_all([_incomplete_result()]))
        cases = list(root.iter("testcase"))
        assert cases
        assert all(case.find("skipped") is None for case in cases)
        errors = [case.find("error") for case in cases if case.find("error") is not None]
        assert len(errors) == 1
        assert errors[0].attrib["type"] == "incomplete"
        assert errors[0].attrib["message"] == "skillspector timed out after 300 seconds"
        assert int(root.attrib["errors"]) == 1
        assert int(root.attrib["skipped"]) == 0


def test_status_handles_sanitized_finding_without_location():
    from skillevaluator.models import Finding, Severity
    from skillevaluator.reporting.run_status import result_status

    result = ValidationResult(validator_name="Security Scan")
    result.add_finding(Finding(category="X", severity=Severity.LOW, check_name="c", message="m", file_path=None))
    assert result_status(result).value == "passed"


def test_json_report_lists_every_unparsed_semgrep_file_and_round_trips() -> None:
    """The error text names at most 20 files; the saved JSON keeps the full list."""
    from skillevaluator.reporting.retained import retained_results

    paths = [f"scripts/f{i}.sh" for i in range(25)]
    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.metadata["semgrep_unparsed_files"] = paths
    result.mark_scan_incomplete("semgrep")
    result.add_error("Semgrep partial scan: 25 file(s) could not be fully parsed")

    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))

    assert payload["results"][0]["semgrep_unparsed_files"] == paths
    (restored,) = retained_results(payload)
    assert restored.metadata["semgrep_unparsed_files"] == paths


def test_json_report_lists_reported_incomplete_scans_and_round_trips() -> None:
    """A check names the incomplete scans whose gaps all come from the scanner's own report."""
    from skillevaluator.reporting.retained import retained_results

    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.mark_scan_incomplete("bandit", reported=True)
    result.mark_scan_incomplete("semgrep")
    result.add_error("Bandit scan error: syntax error while parsing")
    unreported = ValidationResult(validator_name="Secrets", validator_description="Secret scan")
    unreported.mark_scan_incomplete("gitleaks")
    unreported.add_error("Gitleaks error (exit code 1)")
    complete = ValidationResult(validator_name="Schema", validator_description="Schema checks")

    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result, unreported, complete]))

    check = payload["results"][0]
    assert (check["incomplete_scans"], check["reported_incomplete_scans"]) == (["bandit", "semgrep"], ["bandit"])
    # The field is left out when it would be empty, so other reports keep their shape.
    assert all("reported_incomplete_scans" not in other for other in payload["results"][1:])
    restored = retained_results(payload)
    assert [row.reported_incomplete_scans for row in restored] == [["bandit"], [], []]
    assert json.loads(JSONReporter(include_timestamp=False).render_all(restored))["results"] == payload["results"]


def test_retained_report_rejects_a_reported_scan_that_is_not_incomplete() -> None:
    from skillevaluator.reporting.retained import RetainedReportError, retained_results

    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.mark_scan_incomplete("bandit", reported=True)
    result.add_error("Bandit scan error: syntax error while parsing")
    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    payload["results"][0]["reported_incomplete_scans"] = ["bandit", "semgrep"]

    with pytest.raises(RetainedReportError, match="Reported scanner gaps must belong to incomplete scans"):
        retained_results(payload)


def test_json_report_omits_malformed_unparsed_semgrep_files() -> None:
    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.metadata["semgrep_unparsed_files"] = ["scripts/a.sh", 3, "", None]

    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))

    assert payload["results"][0]["semgrep_unparsed_files"] == ["scripts/a.sh"]
    result.metadata["semgrep_unparsed_files"] = "scripts/a.sh"
    rendered = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    assert "semgrep_unparsed_files" not in rendered["results"][0]


def test_json_report_counts_unparsed_semgrep_files_beyond_its_cap() -> None:
    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.metadata["semgrep_unparsed_files"] = [f"scripts/f{i}.sh" for i in range(1005)]

    row = json.loads(JSONReporter(include_timestamp=False).render_all([result]))["results"][0]

    assert len(row["semgrep_unparsed_files"]) == 1000
    assert row["semgrep_unparsed_files_omitted"] == 5
    result.metadata["semgrep_unparsed_files"] = result.metadata["semgrep_unparsed_files"][:1000]
    row = json.loads(JSONReporter(include_timestamp=False).render_all([result]))["results"][0]
    assert "semgrep_unparsed_files_omitted" not in row


def test_omitted_unparsed_semgrep_count_survives_a_retained_round_trip() -> None:
    from skillevaluator.reporting.retained import retained_results

    result = ValidationResult(validator_name="Code Risk Analysis", validator_description="Static code analysis")
    result.metadata["semgrep_unparsed_files"] = [f"scripts/f{i}.sh" for i in range(1005)]
    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    assert payload["results"][0]["semgrep_unparsed_files_omitted"] == 5

    (restored,) = retained_results(payload)
    again = json.loads(JSONReporter(include_timestamp=False).render_all([restored]))

    assert len(again["results"][0]["semgrep_unparsed_files"]) == 1000
    assert again["results"][0]["semgrep_unparsed_files_omitted"] == 5


def test_folder_merge_adds_up_omitted_unparsed_semgrep_counts() -> None:
    merged = ValidationResult()
    for prefix, count in (("a", 3), ("b", 4)):
        part = ValidationResult()
        part.metadata["semgrep_unparsed_files_omitted"] = count
        merged.merge_with_prefix(part, prefix)

    assert merged.metadata["semgrep_unparsed_files_omitted"] == 7
