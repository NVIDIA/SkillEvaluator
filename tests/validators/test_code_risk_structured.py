# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CodeRiskValidator structured findings output.

Validates that _report_bandit_issue and _report_semgrep_finding use
add_structured_finding to populate result.findings with Finding objects.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from skillevaluator.models import ValidationResult
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.reporting.retained import retained_results
from skillevaluator.utils.tool_runner import Severity, ToolResult, Tools
from skillevaluator.validators.code_risk import CodeRiskValidator
from skillevaluator.validators.policy import ValidationPolicy, apply_policy

# =============================================================================
# TEST DATA
# =============================================================================

BANDIT_OUTPUT = json.dumps(
    {
        "results": [
            {
                "issue_severity": "HIGH",
                "issue_confidence": "HIGH",
                "issue_cwe": {"id": 78},
                "issue_text": "subprocess call with shell=True identified, security issue.",
                "test_id": "B602",
                "test_name": "subprocess_popen_with_shell_equals_true",
                "filename": "/tmp/test/bad.py",
                "line_number": 6,
            },
            {
                "issue_severity": "LOW",
                "issue_confidence": "MEDIUM",
                "issue_cwe": {"id": 259},
                "issue_text": "Possible hardcoded password: 'SuperSecret123'",
                "test_id": "B105",
                "test_name": "hardcoded_password_string",
                "filename": "/tmp/test/bad.py",
                "line_number": 9,
            },
        ]
    }
)

# Bandit's MEDIUM findings for eval() and for requests without a timeout.
BANDIT_GATE_OUTPUT = json.dumps(
    {
        "results": [
            {
                "issue_severity": "MEDIUM",
                "issue_confidence": "HIGH",
                "issue_cwe": {"id": 78},
                "issue_text": "Use of possibly insecure function - consider using safer ast.literal_eval.",
                "test_id": "B307",
                "test_name": "blacklist",
                "filename": "scripts/run.py",
                "line_number": 3,
            },
            {
                "issue_severity": "MEDIUM",
                "issue_confidence": "LOW",
                "issue_cwe": {"id": 400},
                "issue_text": "Call to requests without timeout",
                "test_id": "B113",
                "test_name": "request_without_timeout",
                "filename": "scripts/run.py",
                "line_number": 7,
            },
        ]
    }
)

SEMGREP_OUTPUT = json.dumps(
    {
        "results": [
            {
                "check_id": "python.lang.security.audit.subprocess-shell-true",
                "path": "/tmp/test/bad.py",
                "start": {"line": 6},
                "extra": {
                    "severity": "ERROR",
                    "message": "subprocess call with shell=True",
                    "metadata": {
                        "cwe": ["CWE-78"],
                        "owasp": ["A1:2017"],
                    },
                },
            },
        ],
        "errors": [],
    }
)


# =============================================================================
# BANDIT STRUCTURED FINDINGS
# =============================================================================


def _assert_retained_lines(result: ValidationResult) -> None:
    result.validator_name = CodeRiskValidator().name
    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    (restored,) = retained_results(payload)
    assert not restored.passed
    assert restored.incomplete_scans == result.incomplete_scans
    assert [finding.line_number for finding in restored.findings] == [None, 9, None]


class TestBanditStructuredFindings:
    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_run_bandit_end_to_end(self, mock_run):
        mock_run.return_value = ToolResult(
            success=True,
            stdout=BANDIT_OUTPUT,
            stderr="",
            exit_code=1,
        )

        v = CodeRiskValidator(fail_on_low=True)
        result = v._run_bandit(Path("/tmp/test"))

        assert len(result.findings) == 2
        assert result.findings[0].file_path == "/tmp/test/bad.py"
        assert result.findings[0].severity == Severity.HIGH
        assert result.findings[0].check_name == "B602:subprocess_popen_with_shell_equals_true"
        assert result.findings[1].file_path == "/tmp/test/bad.py"
        assert result.findings[1].severity == Severity.LOW
        assert result.findings[1].check_name == "B105:hardcoded_password_string"

    @pytest.mark.parametrize(
        ("lowered", "errors"),
        [
            (
                "BANDIT.B113:request_without_timeout",
                [
                    "[BANDIT-MEDIUM] Use of possibly insecure function - consider using safer "
                    "ast.literal_eval. (CWE-78) in scripts/run.py:3"
                ],
            ),
            ("BANDIT.B307:blacklist", []),
        ],
        ids=["other-finding-lowered", "gated-finding-lowered"],
    )
    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_policy_override_keeps_bandit_confidence_gate(self, mock_run, tmp_path, lowered, errors):
        mock_run.return_value = ToolResult(success=True, stdout=BANDIT_GATE_OUTPUT, stderr="", exit_code=1)
        result = CodeRiskValidator()._run_bandit(tmp_path)
        assert not result.passed
        assert [finding.check_name for finding in result.findings if finding.is_blocking] == ["B307:blacklist"]

        apply_policy([result], ValidationPolicy(severity_overrides={lowered: Severity.LOW}))

        assert result.passed is (not errors)
        assert result.errors == errors
        assert [finding.metadata.get("fail_on_medium") for finding in result.findings] == [True, None]

    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_json_report_records_bandit_confidence(self, mock_run, tmp_path):
        mock_run.return_value = ToolResult(success=True, stdout=BANDIT_GATE_OUTPUT, stderr="", exit_code=1)
        result = CodeRiskValidator()._run_bandit(tmp_path)

        [report] = json.loads(JSONReporter().render_all([result]))["results"]

        assert [finding["metadata"] for finding in report["findings"]] == [
            {"cwe": 78, "bandit_confidence": "HIGH", "fail_on_medium": True},
            {"cwe": 400, "bandit_confidence": "LOW"},
        ]


# =============================================================================
# SEMGREP STRUCTURED FINDINGS
# =============================================================================


class TestSemgrepStructuredFindings:
    @patch.object(Tools.semgrep, "_path", "/usr/bin/semgrep")
    @patch.object(Tools.semgrep, "run")
    def test_run_semgrep_end_to_end(self, mock_run):
        mock_run.return_value = ToolResult(
            success=True,
            stdout=SEMGREP_OUTPUT,
            stderr="",
            exit_code=0,
        )

        v = CodeRiskValidator()
        result = v._run_semgrep(Path("/tmp/test"))

        assert len(result.findings) == 1
        assert result.findings[0].category == "SEMGREP"
        assert result.findings[0].file_path == "/tmp/test/bad.py"
        assert result.findings[0].severity == Severity.HIGH
        assert result.findings[0].check_name == "python.lang.security.audit.subprocess-shell-true"
        assert result.findings[0].line_number == 6

    @patch.object(Tools.semgrep, "_path", "/usr/bin/semgrep")
    @patch.object(Tools.semgrep, "run")
    def test_run_semgrep_excludes_canonical_generated_benchmark(self, mock_run, tmp_path):
        mock_run.return_value = ToolResult(
            success=True,
            stdout=json.dumps({"results": [], "errors": []}),
            stderr="",
            exit_code=0,
        )
        skill_path = tmp_path / "test"
        skill_path.mkdir()
        (skill_path / "BENCHMARK.md").write_text("generated", encoding="utf-8")

        v = CodeRiskValidator()
        v._run_semgrep(skill_path)

        args = mock_run.call_args.args[0]
        exclude_values = [args[i + 1] for i, arg in enumerate(args) if arg == "--exclude"]
        assert "BENCHMARK.md" in exclude_values
        assert "benchmark.md" not in exclude_values
        assert "benchmarks.md" not in exclude_values

    @patch.object(Tools.semgrep, "_path", "/usr/bin/semgrep")
    @patch.object(Tools.semgrep, "run")
    def test_run_semgrep_follows_filesystem_case_aliases(self, mock_run, tmp_path):
        mock_run.return_value = ToolResult(
            success=True,
            stdout=json.dumps({"results": [], "errors": []}),
            stderr="",
            exit_code=0,
        )
        skill_path = tmp_path / "test"
        skill_path.mkdir()
        lowercase = skill_path / "benchmark.md"
        lowercase.write_text("case-sensitive authored or case-insensitive generated", encoding="utf-8")

        CodeRiskValidator()._run_semgrep(skill_path)

        args = mock_run.call_args.args[0]
        exclude_values = [args[i + 1] for i, arg in enumerate(args) if arg == "--exclude"]
        canonical = skill_path / "BENCHMARK.md"
        aliases_canonical = canonical.exists() and lowercase.samefile(canonical)
        assert ("benchmark.md" in exclude_values) is aliases_canonical

    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            pytest.param(
                {"cwe": "CWE-78: OS Command Injection", "owasp": "A03:2021 - Injection"},
                "CWE: CWE-78: OS Command Injection; OWASP: A03:2021 - Injection",
                id="string-cwe-and-owasp",
            ),
            pytest.param(
                {"cwe": ["CWE-78", "CWE-89", "CWE-94"], "owasp": ["A03:2021", "A01:2021", "A05:2021"]},
                "CWE: CWE-78, CWE-89; OWASP: A03:2021, A01:2021",
                id="list-capped-at-two",
            ),
            pytest.param(
                {"cwe": 78, "owasp": None},
                "",
                id="non-string-scalar-and-null",
            ),
            pytest.param(
                {"cwe": [78, None, "CWE-89"], "owasp": "   "},
                "CWE: CWE-89",
                id="mixed-list-and-blank-string",
            ),
        ],
    )
    def test_semgrep_reference_string_handles_scalar_and_malformed_metadata(
        self, metadata: dict, expected: str
    ) -> None:
        validator = CodeRiskValidator()
        assert validator._build_reference_string(metadata) == (f" ({expected})" if expected else "")

    @pytest.mark.parametrize(
        "fields",
        [
            {},
            {"issue_severity": None},
            {"issue_severity": "  "},
            {"issue_severity": 2},
            {"line_number": None},
            {"line_number": True},
            {"line_number": -1},
            {"line_number": 0},
            {"issue_confidence": "medium"},
            {"issue_confidence": "HIGH"},
        ],
    )
    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_bandit_keeps_findings_with_invalid_severity(self, mock_run, tmp_path, fields) -> None:
        issues = [
            {"issue_confidence": " low ", "issue_cwe": None, "issue_text": "first", **fields},
            {"issue_severity": " low ", "issue_confidence": None, "issue_text": "second", "line_number": 9},
        ]
        issues.append({**issues[0], "issue_text": "third"})
        mock_run.return_value = ToolResult(success=True, stdout=json.dumps({"results": issues}), stderr="", exit_code=1)

        result = CodeRiskValidator()._run_bandit(tmp_path)

        assert not result.passed
        assert result.incomplete_scans == ["bandit"]
        assert sum("has no usable severity" in error for error in result.errors) == 1
        assert "Bandit found: 0 HIGH, 2 MEDIUM, 1 LOW" in result.messages
        first, second, _ = result.findings
        assert first.severity == Severity.MEDIUM
        assert first.message == "first"
        confidence = fields.get("issue_confidence", "LOW").upper()
        assert first.metadata["bandit_confidence"] == confidence
        assert first.is_blocking == (confidence in {"MEDIUM", "HIGH"})
        assert second.severity == Severity.LOW
        assert second.metadata == {"bandit_confidence": "MEDIUM"}
        _assert_retained_lines(result)

    @pytest.mark.parametrize(
        ("extra", "start"),
        [
            (None, None),
            ([], None),
            ({}, None),
            ({"severity": None}, None),
            ({"severity": " "}, None),
            ({"severity": 2}, None),
            ({}, {"line": None}),
            ({}, {"line": True}),
            ({}, {"line": 0}),
            ({}, {"line": -1}),
        ],
    )
    @patch.object(Tools.semgrep, "_path", "/usr/bin/semgrep")
    @patch.object(Tools.semgrep, "run")
    def test_semgrep_keeps_findings_with_invalid_severity(self, mock_run, tmp_path, extra, start) -> None:
        findings = [
            {"check_id": "first", "start": start, "extra": extra},
            {"check_id": "second", "start": {"line": 9}, "extra": {"severity": " warning ", "metadata": None}},
        ]
        findings.append({**findings[0], "check_id": "third"})
        payload = json.dumps({"results": findings, "errors": []})
        mock_run.return_value = ToolResult(success=True, stdout=payload, stderr="", exit_code=1)

        result = CodeRiskValidator()._run_semgrep(tmp_path)

        assert not result.passed
        assert result.incomplete_scans == ["semgrep"]
        assert sum("has no usable severity" in error for error in result.errors) == 1
        first, second, _ = result.findings
        assert first.severity == Severity.MEDIUM
        assert first.message == "Issue detected"
        assert first.line_number is None
        assert first.metadata == {}
        assert second.check_name == "second"
        assert second.line_number == 9
        _assert_retained_lines(result)
