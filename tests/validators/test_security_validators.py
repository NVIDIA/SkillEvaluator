# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for security validators: Secrets, Dependencies, CodeRisk.

Tests validator logic and graceful handling when external tools are unavailable.
"""

import configparser
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from skillevaluator.reporting.presentation import success_is_not_applicable
from skillevaluator.utils.tool_runner import Severity, ToolResult, Tools
from skillevaluator.validators.base import ValidationResult
from skillevaluator.validators.code_risk import BANDIT_INI_PATH, CodeRiskValidator
from skillevaluator.validators.dependencies import DependencySecurityValidator
from skillevaluator.validators.policy import ValidationPolicy, apply_policy
from skillevaluator.validators.secrets import SecretsValidator

# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def mock_tool_unavailable():
    """Context manager to mock a tool as unavailable."""

    def _mock(tool_name: str):
        return patch.object(getattr(Tools, tool_name), "_path", None)

    return _mock


@pytest.fixture
def mock_tool_available():
    """Context manager to mock a tool as available."""

    def _mock(tool_name: str, path: str = "/usr/bin/tool"):
        return patch.object(getattr(Tools, tool_name), "_path", path)

    return _mock


# =============================================================================
# SECRETS VALIDATOR TESTS
# =============================================================================


class TestSecretsValidator:
    """Tests for SecretsValidator (Gitleaks integration)."""

    def test_init_default(self):
        """Test default initialization."""
        validator = SecretsValidator()
        assert validator.name == "Secrets Detection"
        assert validator.scan_git_history is False

    def test_init_with_git_history(self):
        """Test initialization with git history scanning enabled."""
        validator = SecretsValidator(scan_git_history=True)
        assert validator.scan_git_history is True

    def test_validate_no_gitleaks_installed(self, sample_skill_dir: Path, mock_tool_unavailable):
        """Test graceful handling when gitleaks is not installed."""
        validator = SecretsValidator()

        with mock_tool_unavailable("gitleaks"):
            result = validator.validate(sample_skill_dir)

        assert result.status == "incomplete"
        assert not result.passed
        assert any("gitleaks not installed" in w for w in result.warnings)

    def test_validate_clean_skill(self, sample_skill_dir: Path, mock_tool_available):
        """Test validation of a clean skill directory."""
        validator = SecretsValidator()

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 0
        mock_result.stdout = ""
        mock_result.stderr = ""
        mock_result.error_message = None

        with (
            mock_tool_available("gitleaks", "/usr/bin/gitleaks"),
            patch.object(Tools.gitleaks, "run", return_value=mock_result),
        ):
            result = validator.validate(sample_skill_dir)

        assert result.passed
        assert any("No secrets detected" in m for m in result.messages)
        assert any(detail.check_name == "gitleaks" for detail in result.success_details)

    def test_validate_skill_with_secrets(self, skill_with_security_issues: Path, mock_tool_available):
        """Test detection of secrets in a skill."""
        validator = SecretsValidator()

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 10
        mock_result.error_message = None
        reported_secret = "sk" + "-" + "12345" + "67890"
        mock_result.stdout = """[
            {
                "RuleID": "generic-api-key",
                "Description": "Generic API Key",
                "File": "script.py",
                "StartLine": 5,
                "Secret": "__REPORTED_SECRET__",
                "Tags": ["api", "key"]
            }
        ]""".replace("__REPORTED_SECRET__", reported_secret)

        with (
            mock_tool_available("gitleaks", "/usr/bin/gitleaks"),
            patch.object(Tools.gitleaks, "run", return_value=mock_result) as mock_run,
        ):
            result = validator.validate(skill_with_security_issues)

        assert not result.passed
        assert any("SECRET" in e for e in result.errors)
        args = mock_run.call_args.args[0]
        assert args[args.index("--exit-code") + 1] == "10"

    def test_severity_mapping(self):
        """Test severity determination from rule tags."""
        validator = SecretsValidator()

        # Critical severities
        assert validator._determine_severity("aws-key", ["aws", "key"]) == Severity.CRITICAL
        assert validator._determine_severity("private-key", ["private-key"]) == Severity.CRITICAL

        # High severities
        assert validator._determine_severity("generic-api-key", ["api"]) == Severity.HIGH

        # Default to high for unknown
        assert validator._determine_severity("unknown-rule", []) == Severity.HIGH


# =============================================================================
# DEPENDENCY SECURITY VALIDATOR TESTS
# =============================================================================


class TestDependencySecurityValidator:
    """Tests for DependencySecurityValidator (pip-audit + Safety)."""

    def test_init_default(self):
        """Test default initialization."""
        validator = DependencySecurityValidator()
        assert validator.name == "Dependency Vulnerability Audit"
        assert validator.use_safety is True
        assert validator.fail_on_medium is False

    def test_init_custom(self):
        """Test custom initialization."""
        validator = DependencySecurityValidator(use_safety=False, fail_on_medium=True)
        assert validator.use_safety is False
        assert validator.fail_on_medium is True

    def test_validate_no_dependency_files(self, sample_skill_dir: Path):
        """Test validation when no dependency files exist."""
        validator = DependencySecurityValidator()
        result = validator.validate(sample_skill_dir)

        assert result.passed
        assert any("No requirements*.txt in the skill folder, scripts/ or tools/" in m for m in result.messages)
        (detail,) = [d for d in result.success_details if d.check_name == "dependency_file_discovery"]
        assert success_is_not_applicable(detail.check_name, detail.message, detail.metadata)

    def test_validate_with_requirements(self, tmp_path: Path, mock_tool_available):
        """Test validation with requirements.txt."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: Test skill
---
# Test
""")
        (skill_dir / "requirements.txt").write_text("requests==2.28.0\nflask==2.0.0\n")

        validator = DependencySecurityValidator(use_safety=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 0
        mock_result.stdout = '{"dependencies": [{"name": "requests", "version": "2.28.0", "vulns": []}, {"name": "flask", "version": "2.0.0", "vulns": []}], "fixes": []}'
        mock_result.error_message = None

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_dir)

        assert result.passed
        assert any(detail.check_name == "pip_audit" for detail in result.success_details)

    def test_validate_with_vulnerabilities(self, tmp_path: Path, mock_tool_available):
        """Test detection of vulnerable dependencies."""
        skill_dir = tmp_path / "vuln-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: vuln-skill
description: Vulnerable skill
---
# Test
""")
        (skill_dir / "requirements.txt").write_text("pyyaml==5.3\n")

        validator = DependencySecurityValidator(use_safety=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 1
        mock_result.error_message = None
        mock_result.stdout = """{"dependencies": [
            {
                "name": "pyyaml",
                "version": "5.3",
                "vulns": [
                    {
                        "id": "PYSEC-2020-123",
                        "fix_versions": ["5.4"]
                    }
                ]
            }
        ], "fixes": []}"""

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_dir)

        assert not result.is_incomplete
        assert any("CVE" in e or "PYSEC" in e for e in result.errors + result.warnings)
        assert any(detail.check_name == "pip_audit" for detail in result.success_details)

    def test_no_tools_installed(self, tmp_path: Path, mock_tool_unavailable):
        """Test graceful handling when no audit tools installed."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: Test
---
# Test
""")
        (skill_dir / "requirements.txt").write_text("requests==2.28.0\n")

        validator = DependencySecurityValidator()

        with mock_tool_unavailable("pip_audit"), mock_tool_unavailable("safety"):
            result = validator.validate(skill_dir)

        assert result.status == "incomplete"
        assert not result.passed
        assert result.incomplete_scans == ["pip-audit"]
        assert any("pip-audit not installed" in w for w in result.warnings)

    @pytest.mark.parametrize(
        "stdout",
        [
            "No known vulnerabilities found",
            "{}",
            '{"dependencies": "not-a-list"}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0"}]}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0", "vulns": [{}]}]}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0", '
            '"vulns": [{"id": "PYSEC-1", "fix_versions": [], "severity": "urgent"}]}]}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0", '
            '"vulns": [{"id": "PYSEC-1", "fix_versions": [], '
            '"aliases": [{"cvss": {"score": 11}}]}]}]}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0", '
            '"vulns": [{"id": "PYSEC-1", "fix_versions": [], '
            '"aliases": [{"cvss": {"score": -0.1}}]}]}]}',
            '{"dependencies": [{"name": "requests", "version": "2.32.0", '
            '"vulns": [{"id": "PYSEC-1", "fix_versions": [], '
            '"aliases": [{"cvss": {"score": NaN}}]}]}]}',
            json.dumps(
                {
                    "dependencies": [
                        {
                            "name": "requests",
                            "version": "2.32.0",
                            "vulns": [
                                {
                                    "id": "PYSEC-1",
                                    "fix_versions": [],
                                    "aliases": [{"cvss": {"score": 10**400}}],
                                }
                            ],
                        }
                    ]
                }
            ),
            '{"dependencies": [{"name": "requests", "version": "2.32.0", '
            '"vulns": [{"id": "PYSEC-1", "fix_versions": [], '
            '"aliases": [{"cvss": {"score": ' + "9" * 5000 + "}}]}]}]}]}",
        ],
        ids=[
            "non-json",
            "missing-dependencies",
            "bad-dependencies",
            "missing-vulns",
            "bad-vulnerability",
            "unknown-severity",
            "cvss-too-high",
            "cvss-negative",
            "cvss-nan",
            "cvss-huge-integer",
            "cvss-over-parser-limit",
        ],
    )
    def test_malformed_pip_audit_reports_are_incomplete(
        self,
        sample_skill_dir: Path,
        mock_tool_available,
        stdout: str,
    ):
        """Malformed reports cannot certify successful dependency scanning."""
        (sample_skill_dir / "requirements.txt").write_text("requests==2.32.0\n")
        tool_result = ToolResult(success=True, stdout=stdout, stderr="", exit_code=0)

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=tool_result),
        ):
            result = DependencySecurityValidator(use_safety=False).validate(sample_skill_dir)

        assert result.status == "incomplete"
        assert result.incomplete_scans == ["pip-audit"]
        assert not any(detail.check_name == "pip_audit" for detail in result.success_details)

    @pytest.mark.parametrize(
        "tool_result",
        [
            ToolResult(success=False, stdout="", stderr="", exit_code=-1, error_message="pip-audit timed out"),
            ToolResult(
                success=True,
                stdout='{"dependencies": [], "fixes": []}',
                stderr="",
                exit_code=2,
            ),
        ],
        ids=["operational-error", "unexpected-exit-code"],
    )
    def test_incomplete_pip_audit_processes_do_not_publish_success(
        self,
        sample_skill_dir: Path,
        mock_tool_available,
        tool_result: ToolResult,
    ):
        """A failed process is incomplete even when stdout resembles a clean report."""
        (sample_skill_dir / "requirements.txt").write_text("requests==2.32.0\n")

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=tool_result),
        ):
            result = DependencySecurityValidator(use_safety=False).validate(sample_skill_dir)

        assert result.status == "incomplete"
        assert result.incomplete_scans == ["pip-audit"]
        assert not any(detail.check_name == "pip_audit" for detail in result.success_details)

    @pytest.mark.parametrize(
        ("exit_code", "stdout"),
        [
            (
                0,
                '{"dependencies": [{"name": "demo", "version": "1", '
                '"vulns": [{"id": "PYSEC-1", "fix_versions": []}]}], "fixes": []}',
            ),
            (1, '{"dependencies": [], "fixes": []}'),
        ],
        ids=["clean-exit-with-findings", "findings-exit-without-findings"],
    )
    def test_pip_audit_exit_code_must_match_report(
        self,
        sample_skill_dir: Path,
        mock_tool_available,
        exit_code: int,
        stdout: str,
    ):
        """Contradictory process and report states fail closed."""
        (sample_skill_dir / "requirements.txt").write_text("demo==1\n")
        tool_result = ToolResult(success=True, stdout=stdout, stderr="", exit_code=exit_code)

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=tool_result),
        ):
            result = DependencySecurityValidator(use_safety=False).validate(sample_skill_dir)

        assert result.status == "incomplete"
        assert result.incomplete_scans == ["pip-audit"]
        assert not any(detail.check_name == "pip_audit" for detail in result.success_details)

    def test_skipped_dependencies_make_pip_audit_evidence_partial(
        self,
        sample_skill_dir: Path,
        mock_tool_available,
    ):
        """pip-audit skip entries describe missing coverage, not a completed scan."""
        (sample_skill_dir / "requirements.txt").write_text("local-package==1.0\n")
        tool_result = ToolResult(
            success=True,
            stdout=(
                '{"dependencies": [{"name": "local-package", '
                '"skip_reason": "Dependency not found on index"}], "fixes": []}'
            ),
            stderr="",
            exit_code=0,
        )

        with (
            mock_tool_available("pip_audit", "/usr/bin/pip-audit"),
            patch.object(Tools.pip_audit, "run", return_value=tool_result),
        ):
            result = DependencySecurityValidator(use_safety=False).validate(sample_skill_dir)

        assert result.status == "incomplete"
        assert result.incomplete_scans == ["pip-audit"]
        assert any("scan coverage is incomplete" in warning for warning in result.warnings)
        assert not any(detail.check_name == "pip_audit" for detail in result.success_details)


# =============================================================================
# CODE RISK VALIDATOR TESTS
# =============================================================================


class TestCodeRiskValidator:
    """Tests for CodeRiskValidator (Bandit + Semgrep)."""

    def test_init_default(self):
        """Test default initialization."""
        validator = CodeRiskValidator()
        assert validator.name == "Code Risk Analysis"
        assert validator.use_semgrep is True
        assert validator.exclude_tests is True
        assert validator.fail_on_low is False

    def test_init_custom(self):
        """Test custom initialization."""
        validator = CodeRiskValidator(use_semgrep=False, exclude_tests=False, fail_on_low=True)
        assert validator.use_semgrep is False
        assert validator.exclude_tests is False
        assert validator.fail_on_low is True

    def test_validate_no_code_files(self, sample_skill_dir: Path):
        """Test validation when no code files exist."""
        validator = CodeRiskValidator()
        result = validator.validate(sample_skill_dir)

        assert result.passed
        assert any("No code files found" in m for m in result.messages)
        assert any(detail.check_name == "code_file_discovery" for detail in result.success_details)

    def test_validate_no_tools_installed(self, skill_with_security_issues: Path, mock_tool_unavailable):
        """Test graceful handling when no analysis tools installed."""
        validator = CodeRiskValidator()

        with mock_tool_unavailable("bandit"), mock_tool_unavailable("semgrep"):
            result = validator.validate(skill_with_security_issues)

        assert result.status == "incomplete"
        assert not result.passed
        assert result.metadata["incomplete_scans"] == ["bandit"]
        assert any("bandit not installed" in w for w in result.warnings)
        assert any("Semgrep not installed; skipped" in m for m in result.messages)

    def test_validate_bandit_clean(self, skill_with_security_issues: Path, mock_tool_available):
        """Test Bandit analysis with no findings."""
        validator = CodeRiskValidator(use_semgrep=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 0
        mock_result.stdout = '{"results": [], "metrics": {}}'
        mock_result.error_message = None

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            patch.object(Tools.bandit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_with_security_issues)

        assert result.passed
        assert any(detail.check_name == "bandit" for detail in result.success_details)

    def test_validate_bandit_findings(self, skill_with_security_issues: Path, mock_tool_available):
        """Test Bandit analysis with security findings."""
        validator = CodeRiskValidator(use_semgrep=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 1
        mock_result.error_message = None
        mock_result.stdout = """{
            "results": [
                {
                    "test_id": "B102",
                    "test_name": "exec_used",
                    "issue_severity": "HIGH",
                    "issue_confidence": "HIGH",
                    "issue_text": "Use of exec detected.",
                    "filename": "script.py",
                    "line_number": 12,
                    "issue_cwe": {"id": 78}
                }
            ],
            "metrics": {}
        }"""

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            patch.object(Tools.bandit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_with_security_issues)

        assert not result.passed
        assert any("BANDIT" in e for e in result.errors)

    @pytest.mark.parametrize(
        ("severity", "confidence", "blocks"),
        [
            ("HIGH", "HIGH", True),
            ("HIGH", "MEDIUM", True),
            ("HIGH", "LOW", True),
            ("MEDIUM", "HIGH", True),
            ("MEDIUM", "MEDIUM", True),
            ("MEDIUM", "LOW", False),
        ],
    )
    def test_bandit_gate_follows_severity_and_confidence(
        self, skill_with_security_issues: Path, mock_tool_available, severity: str, confidence: str, blocks: bool
    ):
        """tier1-reference.mdx: LOW findings are filtered by -ll; MEDIUM with LOW confidence stays advisory.

        An overlay that sets the finding to ``medium`` lets a HIGH finding through and leaves a MEDIUM one as it was.
        """
        validator = CodeRiskValidator(use_semgrep=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 1
        mock_result.error_message = None
        issue = {
            "test_id": "B113",
            "test_name": "request_without_timeout",
            "issue_severity": severity,
            "issue_confidence": confidence,
            "issue_text": "Call to requests without timeout",
            "filename": "script.py",
            "line_number": 4,
        }
        mock_result.stdout = json.dumps({"results": [issue], "metrics": {}})

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            patch.object(Tools.bandit, "run", return_value=mock_result) as bandit_run,
        ):
            result = validator.validate(skill_with_security_issues)

        assert "-ll" in bandit_run.call_args.args[0]
        assert result.passed is not blocks
        assert [finding.check_name for finding in result.findings] == ["B113:request_without_timeout"]
        policy = ValidationPolicy(severity_overrides={"BANDIT.B113:request_without_timeout": Severity.MEDIUM})
        [result] = apply_policy([result], policy)
        assert result.passed is (severity == "HIGH" or not blocks)

    def test_overlay_lowering_one_bandit_finding_keeps_the_other_medium_findings_blocking(
        self, skill_with_security_issues: Path, mock_tool_available
    ):
        """tier1-reference.mdx: the overlay changes only the findings it names."""
        validator = CodeRiskValidator(use_semgrep=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 1
        mock_result.error_message = None
        issues = [
            {
                "test_id": test_id,
                "test_name": test_name,
                "issue_severity": "MEDIUM",
                "issue_confidence": confidence,
                "issue_text": "Finding",
                "filename": "script.py",
                "line_number": line,
            }
            for test_id, test_name, confidence, line in (
                ("B301", "blacklist", "HIGH", 3),
                ("B113", "request_without_timeout", "LOW", 4),
            )
        ]
        mock_result.stdout = json.dumps({"results": issues, "metrics": {}})

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            patch.object(Tools.bandit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_with_security_issues)
        assert not result.passed

        policy = ValidationPolicy(severity_overrides={"BANDIT.B113:request_without_timeout": Severity.LOW})
        [result] = apply_policy([result], policy)

        assert not result.passed
        assert [finding.check_name for finding in result.findings if finding.is_blocking] == ["B301:blacklist"]
        assert {finding.check_name: finding.severity for finding in result.findings} == {
            "B301:blacklist": Severity.MEDIUM,
            "B113:request_without_timeout": Severity.LOW,
        }

    def test_validate_bandit_crash_is_not_a_clean_pass(self, skill_with_security_issues: Path, mock_tool_available):
        """A bandit usage error (exit 2, empty stdout) must warn, not report a clean scan."""
        validator = CodeRiskValidator(use_semgrep=False)

        mock_result = MagicMock()
        mock_result.success = True
        mock_result.exit_code = 2
        mock_result.stdout = ""
        mock_result.stderr = "usage: bandit [-h] [-r] ... error: unrecognized arguments"
        mock_result.error_message = None

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            patch.object(Tools.bandit, "run", return_value=mock_result),
        ):
            result = validator.validate(skill_with_security_issues)

        assert not any("No security issues found" in m for m in result.messages)
        assert any("Bandit" in w and "exit code 2" in w for w in result.warnings)

    def test_semgrep_default_command_uses_packaged_offline_rules(
        self, skill_with_security_issues: Path, mock_tool_available
    ):
        """The default Semgrep config must work while metrics remain disabled."""
        validator = CodeRiskValidator()

        semgrep_result = MagicMock()
        semgrep_result.success = True
        semgrep_result.exit_code = 0
        semgrep_result.stdout = '{"results": [], "errors": []}'
        semgrep_result.stderr = ""
        semgrep_result.error_message = None

        with (
            mock_tool_available("semgrep", "/usr/bin/semgrep"),
            patch.object(Tools.semgrep, "run", return_value=semgrep_result) as semgrep_run,
        ):
            validator._run_semgrep(skill_with_security_issues)

        args = semgrep_run.call_args.args[0]
        config_path = Path(args[args.index("--config") + 1])
        assert config_path.name == "semgrep_rules.yaml"
        assert config_path.is_file()
        assert not str(config_path).startswith(("p/", "r/"))
        assert args[args.index("--metrics") + 1] == "off"
        assert "--disable-version-check" in args

    def test_validate_semgrep_timeout_is_not_a_clean_pass(self, skill_with_security_issues: Path, mock_tool_available):
        """A Semgrep execution failure must fail validation."""
        validator = CodeRiskValidator()

        bandit_result = MagicMock()
        bandit_result.success = True
        bandit_result.exit_code = 0
        bandit_result.stdout = '{"results": [], "metrics": {}}'
        bandit_result.error_message = None

        semgrep_result = MagicMock()
        semgrep_result.success = False
        semgrep_result.exit_code = -1
        semgrep_result.stdout = ""
        semgrep_result.stderr = ""
        semgrep_result.error_message = "Semgrep timed out after 180 seconds"

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            mock_tool_available("semgrep", "/usr/bin/semgrep"),
            patch.object(Tools.bandit, "run", return_value=bandit_result),
            patch.object(Tools.semgrep, "run", return_value=semgrep_result),
        ):
            result = validator.validate(skill_with_security_issues)

        assert not result.passed
        assert "Semgrep timed out after 180 seconds" in result.errors

    def test_validate_semgrep_crash_is_not_a_clean_pass(self, skill_with_security_issues: Path, mock_tool_available):
        """A Semgrep fatal error must fail validation, not report a clean scan."""
        validator = CodeRiskValidator()

        bandit_result = MagicMock()
        bandit_result.success = True
        bandit_result.exit_code = 0
        bandit_result.stdout = '{"results": [], "metrics": {}}'
        bandit_result.error_message = None

        semgrep_result = MagicMock()
        semgrep_result.success = True
        semgrep_result.exit_code = 2
        semgrep_result.stdout = ""
        semgrep_result.stderr = ""
        semgrep_result.error_message = None

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            mock_tool_available("semgrep", "/usr/bin/semgrep"),
            patch.object(Tools.bandit, "run", return_value=bandit_result),
            patch.object(Tools.semgrep, "run", return_value=semgrep_result),
        ):
            result = validator.validate(skill_with_security_issues)

        assert not result.passed
        assert not any("Semgrep: No" in m for m in result.messages)
        assert any("Semgrep" in e and "exit code 2" in e for e in result.errors)
        assert any("no diagnostic output" in e for e in result.errors)

    @pytest.mark.parametrize(
        ("output", "expected_error"),
        (
            pytest.param("", "did not return valid json", id="empty-output"),
            pytest.param("not json", "did not return valid json", id="malformed-json"),
            pytest.param("{}", "missing required 'results' list", id="empty-object"),
            pytest.param(
                json.dumps({"results": {}, "errors": []}),
                "field 'results' must be a list",
                id="non-list-results",
            ),
            pytest.param(
                json.dumps({"results": []}),
                "missing required 'errors' list",
                id="missing-errors",
            ),
            pytest.param(
                json.dumps({"results": [], "errors": {}}),
                "field 'errors' must be a list",
                id="non-list-errors",
            ),
            pytest.param(
                json.dumps({"results": [None], "errors": []}),
                "entries must be objects",
                id="invalid-result-entry",
            ),
        ),
    )
    def test_semgrep_rejects_untrustworthy_json_reports(self, output: str, expected_error: str) -> None:
        result = ValidationResult()

        CodeRiskValidator()._process_semgrep_output(output, result)

        assert not result.passed
        assert any(expected_error in error.lower() for error in result.errors)
        assert not any("Semgrep: No" in message for message in result.messages)

    def test_semgrep_errors_without_findings_fail_validation(self) -> None:
        result = ValidationResult()
        output = json.dumps(
            {
                "results": [],
                "errors": [{"message": "invalid security-audit configuration"}],
            }
        )

        CodeRiskValidator()._process_semgrep_output(output, result)

        assert not result.passed
        assert any("invalid security-audit configuration" in error for error in result.errors)
        assert not any("Semgrep: No" in message for message in result.messages)

    def test_semgrep_errors_and_findings_are_both_reported(self) -> None:
        result = ValidationResult()
        output = json.dumps(
            {
                "results": [
                    {
                        "check_id": "python.lang.security.audit.dangerous-system-call",
                        "path": "script.py",
                        "start": {"line": 10},
                        "extra": {
                            "severity": "ERROR",
                            "message": "Dangerous system call detected",
                            "metadata": {"cwe": ["CWE-78"]},
                        },
                    }
                ],
                "errors": [{"message": "one file could not be parsed"}],
            }
        )

        CodeRiskValidator()._process_semgrep_output(output, result)

        assert not result.passed
        assert any("one file could not be parsed" in error for error in result.errors)
        assert any(
            finding.check_name == "python.lang.security.audit.dangerous-system-call" for finding in result.findings
        )

    def test_semgrep_parse_errors_report_every_path_and_stay_incomplete(self) -> None:
        result = ValidationResult()
        errors = [
            {
                "code": 3,
                "level": "warn",
                "type": "SyntaxError",
                "path": f"scripts/file{i}.sh",
                "message": "Syntax error",
                "spans": [{"start": {"line": i + 1, "col": 1}}],
            }
            for i in range(5)
        ]
        errors.append({"type": ["PartialParsing", []], "path": "scripts/copy.mjs", "message": "Partial parsing"})
        output = json.dumps({"results": [], "errors": errors})

        CodeRiskValidator()._process_semgrep_output(output, result)

        assert not result.passed
        assert result.metadata["incomplete_scans"] == ["semgrep"]
        assert result.metadata["semgrep_unparsed_files"][0] == "scripts/file0.sh"
        assert len(result.metadata["semgrep_unparsed_files"]) == 6
        summary = [e for e in result.errors if "Semgrep partial scan" in e]
        assert len(summary) == 1
        assert "6 file(s) could not be fully parsed" in summary[0]
        assert all(f"scripts/file{i}.sh:{i + 1}" in summary[0] for i in range(5))
        assert "scripts/copy.mjs" in summary[0]
        assert "were not scanned" not in summary[0]
        assert not any("Semgrep scan error" in e for e in result.errors)

    def test_semgrep_parse_error_listing_is_capped(self) -> None:
        result = ValidationResult()
        errors = [{"type": "SyntaxError", "path": f"s/f{i}.sh", "message": "Syntax error"} for i in range(25)]

        CodeRiskValidator()._process_semgrep_output(json.dumps({"results": [], "errors": errors}), result)

        assert len(result.metadata["semgrep_unparsed_files"]) == 25
        assert any("and 5 more" in e for e in result.errors)

    def test_semgrep_parse_errors_count_files_not_locations(self) -> None:
        result = ValidationResult()
        errors = [
            {"type": "SyntaxError", "path": "scripts/a.sh", "spans": [{"start": {"line": 3}}]},
            {"type": "SyntaxError", "path": "scripts/a.sh", "spans": [{"start": {"line": 9}}]},
            {"type": "SyntaxError", "path": "scripts/b.sh"},
        ]

        CodeRiskValidator()._process_semgrep_output(json.dumps({"results": [], "errors": errors}), result)

        assert result.metadata["semgrep_unparsed_files"] == ["scripts/a.sh", "scripts/b.sh"]
        (summary,) = [e for e in result.errors if "Semgrep partial scan" in e]
        assert "2 file(s)" in summary
        assert "scripts/a.sh:3" in summary
        assert "scripts/a.sh:9" not in summary

    def test_semgrep_parse_errors_use_paths_relative_to_the_skill(self, tmp_path: Path) -> None:
        skill = tmp_path / "my-skill"
        (skill / "scripts").mkdir(parents=True)
        elsewhere = tmp_path / "private-home" / "other.sh"
        errors = [
            {"type": "SyntaxError", "path": str(skill / "scripts" / "a.sh"), "spans": [{"start": {"line": 3}}]},
            {"type": "SyntaxError", "path": str(elsewhere)},
        ]
        result = ValidationResult()

        CodeRiskValidator()._process_semgrep_output(
            json.dumps({"results": [], "errors": errors}), result, skill_path=skill.resolve()
        )

        assert result.metadata["semgrep_unparsed_files"] == ["scripts/a.sh", "other.sh"]
        (summary,) = [e for e in result.errors if "Semgrep partial scan" in e]
        assert "scripts/a.sh:3" in summary
        assert str(tmp_path) not in summary
        assert not any(str(tmp_path) in path for path in result.metadata["semgrep_unparsed_files"])

    def test_semgrep_partial_parsing_error_in_semgrep_json_shape(self) -> None:
        """Semgrep 1.x reports a partially parsed file as ``["PartialParsing", [span, ...]]`` with ``spans``."""
        result = ValidationResult()
        error = {
            "code": 3,
            "level": "warn",
            "type": ["PartialParsing", [{"path": "scripts/bad.sh", "start": {"line": 2, "col": 1, "offset": 0}}]],
            "path": "scripts/bad.sh",
            "spans": [{"start": {"line": 2, "col": 1, "offset": 0}, "end": {"line": 3, "col": 10, "offset": 23}}],
        }

        CodeRiskValidator()._process_semgrep_output(json.dumps({"results": [], "errors": [error]}), result)

        assert result.metadata["incomplete_scans"] == ["semgrep"]
        (summary,) = [e for e in result.errors if "Semgrep partial scan" in e]
        assert "scripts/bad.sh:2" in summary
        assert "skips the code it cannot parse" in summary

    def test_run_semgrep_reports_parse_errors_with_relative_paths(self, tmp_path: Path, mock_tool_available) -> None:
        skill = tmp_path / "my-skill"
        (skill / "scripts").mkdir(parents=True)
        absolute = str(skill.resolve() / "scripts" / "bad.sh")
        semgrep_result = MagicMock()
        semgrep_result.exit_code = 0
        semgrep_result.error_message = None
        semgrep_result.stdout = json.dumps(
            {"results": [], "errors": [{"type": "SyntaxError", "path": absolute, "spans": [{"start": {"line": 2}}]}]}
        )

        with (
            mock_tool_available("semgrep", "/usr/bin/semgrep"),
            patch.object(Tools.semgrep, "run", return_value=semgrep_result),
        ):
            result = CodeRiskValidator()._run_semgrep(skill)

        assert result.metadata["incomplete_scans"] == ["semgrep"]
        assert result.metadata["semgrep_unparsed_files"] == ["scripts/bad.sh"]
        assert not any(str(tmp_path) in error for error in result.errors)

    def test_folder_scan_merge_keeps_unparsed_files_per_skill(self) -> None:
        first = ValidationResult()
        first.metadata["semgrep_unparsed_files"] = ["scripts/a.sh"]
        second = ValidationResult()
        second.metadata["semgrep_unparsed_files"] = ["scripts/b.sh", "scripts/c.sh"]
        merged = ValidationResult()

        merged.merge_with_prefix(first, "skill-a")
        merged.merge_with_prefix(second, "skill-b")

        assert merged.metadata["semgrep_unparsed_files"] == [
            "[skill-a] scripts/a.sh",
            "[skill-b] scripts/b.sh",
            "[skill-b] scripts/c.sh",
        ]

    def test_semgrep_parse_errors_keep_findings_and_other_errors(self) -> None:
        result = ValidationResult()
        output = json.dumps(
            {
                "results": [
                    {
                        "check_id": "rule.id",
                        "path": "a.py",
                        "start": {"line": 1},
                        "extra": {"severity": "ERROR", "message": "bad", "metadata": {}},
                    }
                ],
                "errors": [
                    {"type": "SyntaxError", "path": "run.sh", "message": "Syntax error"},
                    {"message": "invalid security-audit configuration"},
                ],
            }
        )

        CodeRiskValidator()._process_semgrep_output(output, result)

        assert any("Semgrep partial scan" in e and "run.sh" in e for e in result.errors)
        assert any("invalid security-audit configuration" in e for e in result.errors)
        assert any(f.check_name == "rule.id" for f in result.findings)
        assert result.metadata["incomplete_scans"] == ["semgrep"]

    def test_semgrep_accepts_valid_clean_report(self) -> None:
        result = ValidationResult()

        CodeRiskValidator()._process_semgrep_output('{"results": [], "errors": []}', result)

        assert result.passed
        assert not result.errors
        assert any(detail.check_name == "semgrep" for detail in result.success_details)
        assert result.messages == ["[OK] semgrep: Semgrep: No security issues found"]

    def test_validate_semgrep_findings(self, skill_with_security_issues: Path, mock_tool_available):
        """Test Semgrep analysis with findings."""
        validator = CodeRiskValidator()

        bandit_result = MagicMock()
        bandit_result.success = True
        bandit_result.exit_code = 0
        bandit_result.stdout = '{"results": [], "metrics": {}}'
        bandit_result.error_message = None

        semgrep_result = MagicMock()
        semgrep_result.success = True
        semgrep_result.exit_code = 0
        semgrep_result.error_message = None
        semgrep_result.stdout = """{
            "results": [
                {
                    "check_id": "python.lang.security.audit.dangerous-system-call",
                    "path": "script.py",
                    "start": {"line": 10},
                    "extra": {
                        "severity": "ERROR",
                        "message": "Dangerous system call detected",
                        "metadata": {"cwe": ["CWE-78"]}
                    }
                }
            ],
            "errors": []
        }"""

        with (
            mock_tool_available("bandit", "/usr/bin/bandit"),
            mock_tool_available("semgrep", "/usr/bin/semgrep"),
            patch.object(Tools.bandit, "run", return_value=bandit_result),
            patch.object(Tools.semgrep, "run", return_value=semgrep_result),
        ):
            result = validator.validate(skill_with_security_issues)

        all_findings = result.errors + result.warnings
        assert any("SEMGREP" in finding for finding in all_findings)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================


class TestSecurityValidatorsIntegration:
    """Integration tests for security validators working together."""

    def test_all_validators_handle_missing_skill_md(self, tmp_path: Path):
        """Test all validators handle directories without SKILL.md."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        validators = [
            SecretsValidator(),
            DependencySecurityValidator(),
            CodeRiskValidator(),
        ]

        for validator in validators:
            result = validator.validate(empty_dir)
            # Should not crash
            assert isinstance(result.passed, bool)

    def test_validators_export_from_init(self):
        """Test that new validators are exported from __init__."""
        from skillevaluator.validators import (
            CodeRiskValidator,
            DependencySecurityValidator,
            SecretsValidator,
        )

        assert SecretsValidator is not None
        assert DependencySecurityValidator is not None
        assert CodeRiskValidator is not None

    def test_validators_have_consistent_interface(self):
        """Test all validators implement ValidatorBase interface."""
        validators = [
            SecretsValidator(),
            DependencySecurityValidator(),
            CodeRiskValidator(),
        ]

        for validator in validators:
            assert hasattr(validator, "name")
            assert hasattr(validator, "description")
            assert hasattr(validator, "validate")
            assert callable(validator.validate)


# =============================================================================
# TOOL RUNNER TESTS
# =============================================================================


class TestToolRunner:
    """Tests for tool_runner utilities."""

    def test_severity_is_error(self):
        """Test Severity.is_error() logic."""
        assert Severity.CRITICAL.is_error() is True
        assert Severity.HIGH.is_error() is True
        assert Severity.MEDIUM.is_error() is False
        assert Severity.MEDIUM.is_error(fail_on_medium=True) is True
        assert Severity.LOW.is_error() is False
        assert Severity.LOW.is_error(fail_on_low=True) is True

    def test_external_tool_availability(self):
        """Test ExternalTool availability detection."""
        import sys

        from skillevaluator.utils.tool_runner import ExternalTool

        # Non-existent tool
        fake_tool = ExternalTool("FakeTool", "this-tool-does-not-exist-xyz")
        assert fake_tool.is_available is False
        assert fake_tool.path is None

        # The interpreter running the test must be available on every platform.
        python_tool = ExternalTool("Python", sys.executable)
        assert python_tool.is_available is True
        assert python_tool.path is not None

    def test_tools_registry(self):
        """Test Tools registry has expected tools."""
        assert hasattr(Tools, "gitleaks")
        assert hasattr(Tools, "pip_audit")
        assert hasattr(Tools, "safety")
        assert hasattr(Tools, "bandit")
        assert hasattr(Tools, "semgrep")

    def test_validation_result_add_finding(self):
        """Test ValidationResult.add_finding() method."""
        from skillevaluator.validators.base import ValidationResult

        result = ValidationResult()

        # Test critical severity becomes error
        result.add_finding("TEST", Severity.CRITICAL, "Critical issue")
        assert not result.passed
        assert any("TEST-CRITICAL" in e for e in result.errors)

        # Test low severity becomes warning
        result2 = ValidationResult()
        result2.add_finding("TEST", Severity.LOW, "Minor issue")
        assert result2.passed
        assert any("TEST-LOW" in w for w in result2.warnings)


# =============================================================================
# STRUCTURED FINDINGS TESTS
# =============================================================================


class TestStructuredFindings:
    """Tests for the new Finding dataclass and structured finding support."""

    def test_finding_dataclass_creation(self):
        """Test that Finding dataclass can be created with all fields."""
        from skillevaluator.validators.base import Finding

        finding = Finding(
            category="PII",
            severity="HIGH",
            check_name="emails",
            message="Email address requires review",
            file_path="SKILL.md",
            line_number=7,
            line_content="  author: John <john@gmail.com>",
            suggestion="Use a placeholder like user@example.com",
        )

        from skillevaluator.models import Severity

        assert finding.category == "PII"
        assert finding.severity == Severity.HIGH
        assert finding.check_name == "emails"
        assert finding.message == "Email address requires review"
        assert finding.file_path == "SKILL.md"
        assert finding.line_number == 7
        assert finding.line_content == "  author: John <john@gmail.com>"
        assert finding.suggestion == "Use a placeholder like user@example.com"

    def test_finding_dataclass_optional_fields(self):
        """Test Finding dataclass with optional fields as None."""
        from skillevaluator.validators.base import Finding

        finding = Finding(
            category="SCHEMA",
            severity="MEDIUM",
            check_name="naming",
            message="Invalid naming convention",
            file_path="my-skill/",
        )

        assert finding.line_number is None
        assert finding.line_content is None
        assert finding.suggestion is None

    def test_add_structured_finding_as_error(self):
        """Test add_structured_finding() creates both Finding and legacy error."""
        from skillevaluator.validators.base import Finding, ValidationResult

        result = ValidationResult()

        finding = Finding(
            category="PII",
            severity="HIGH",
            check_name="emails",
            message="Email address requires review",
            file_path="SKILL.md",
            line_number=10,
            line_content="email: test@gmail.com",
            suggestion="Use a placeholder email",
        )

        result.add_structured_finding(finding, is_error=True)

        # Check structured finding was added
        assert len(result.findings) == 1
        assert result.findings[0] is finding

        # Check legacy error was created
        assert not result.passed
        assert len(result.errors) == 1
        assert "[PII-HIGH]" in result.errors[0]
        assert "SKILL.md:10" in result.errors[0]

    def test_add_structured_finding_as_warning(self):
        """Test add_structured_finding() with is_error=False creates warning."""
        from skillevaluator.validators.base import Finding, ValidationResult

        result = ValidationResult()

        finding = Finding(
            category="PII",
            severity="LOW",
            check_name="mac_addresses",
            message="MAC address detected",
            file_path="README.md",
            line_number=20,
        )

        result.add_structured_finding(finding, is_error=False)

        # Check it's a warning, not an error
        assert result.passed
        assert len(result.findings) == 1
        assert len(result.warnings) == 1
        assert len(result.errors) == 0

    def test_validation_result_merge_includes_findings(self):
        """Test that merge() combines findings from both results."""
        from skillevaluator.validators.base import Finding, ValidationResult

        result1 = ValidationResult()
        result2 = ValidationResult()

        finding1 = Finding(
            category="PII",
            severity="HIGH",
            check_name="emails",
            message="Email 1",
            file_path="file1.md",
        )
        finding2 = Finding(
            category="PII",
            severity="HIGH",
            check_name="emails",
            message="Email 2",
            file_path="file2.md",
        )

        result1.add_structured_finding(finding1)
        result2.add_structured_finding(finding2)

        result1.merge(result2)

        assert len(result1.findings) == 2
        assert result1.findings[0].message == "Email 1"
        assert result1.findings[1].message == "Email 2"

    def test_validation_result_merge_with_prefix_for_findings(self):
        """Test merge_with_prefix() prefixes finding file paths."""
        from skillevaluator.validators.base import Finding, ValidationResult

        result1 = ValidationResult()
        result2 = ValidationResult()

        finding = Finding(
            category="PII",
            severity="HIGH",
            check_name="emails",
            message="Email found",
            file_path="SKILL.md",
            line_number=5,
        )
        result2.add_structured_finding(finding)

        result1.merge_with_prefix(result2, "my-skill")

        assert len(result1.findings) == 1
        assert "[my-skill]" in result1.findings[0].file_path

    def test_finding_exported_from_validators_init(self):
        """Test Finding is exported from validators __init__."""
        from skillevaluator.validators import Finding

        assert Finding is not None
        # Can create instance
        f = Finding(category="TEST", severity="LOW", check_name="test", message="Test", file_path="test.py")
        assert f.category == "TEST"


class TestPIIValidatorStructuredFindings:
    """Tests for PII validator creating structured findings."""

    @pytest.mark.parametrize(
        ("line", "reported"),
        [
            ("git clone git@github.com:acme/repo.git", None),
            ('return f"git@github.com:{owner}/{repo}.git"', None),
            ("git clone GIT@GitHub.com:acme/repo.git", None),
            ("Run `ssh -T git@github.com`.", None),
            ("Test the key with ssh -T git@gitlab.com.", None),
            ("ssh -T -p 443 git@ssh.github.com", None),
            ("ssh -T git@github.com-work", None),
            ("git clone git@github.com-<account>:acme/repo.git", None),
            ("git clone git@git.company.com:team/repo.git", None),
            ("git clone git@git.company.com:~/repo.git", None),
            ("git clone git@git.company.com:/srv/git/repo.git", None),
            ("git clone git@git.company.com:./team/repo.git", None),
            ("git clone git@git.company.com:../team/repo.git", None),
            ("git clone git@git.company.com:.dotfiles.git", None),
            ("git clone git@git.company.com:$TEAM/repo.git", None),
            ('return f"git@git.company.com:{team}/repo.git"', None),
            ("git clone git@git.company.com:<team>/repo.git", None),
            # An address that can be a person's, and other logins, stay reported.
            ("Contact git@janedoe.dev.", "git@janedoe.dev"),
            ("git config user.email git@janedoe.dev", "git@janedoe.dev"),
            ("Write to git@janedoe.dev: we reply daily", "git@janedoe.dev"),
            ("ssh -T git@github.com.company.com", "git@github.com.company.com"),
            ("ssh -T git@github.com-work.company.com", "git@github.com-work.company.com"),
            ("Contact git@notgithub.com", "git@notgithub.com"),
            ("Contact jane.git@github.com", "jane.git@github.com"),
            ("scp build.zip jane@host.company.com:/srv", "jane@host.company.com"),
            # A remote no longer hides the address after it on the line.
            ("git clone git@github.com:acme/repo.git # ask jane@company.com", "jane@company.com"),
        ],
    )
    def test_git_ssh_login_is_not_an_email(self, tmp_path: Path, line: str, reported: str | None):
        from skillevaluator.validators.security import SecurityValidator

        document = tmp_path / "guide.md"
        document.write_text(f"{line}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(document)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ([reported] if reported else [])
        assert result.passed is (reported is None)

    @pytest.mark.parametrize(
        ("line", "reported"),
        [
            ("--member=serviceAccount:my-sa@my-project.iam.gserviceaccount.com", None),
            ("service-PROJECT_NUMBER@gcp-sa-aiplatform.iam.gserviceaccount.com", None),
            ("Grant it to PROJECT_NUMBER-compute@developer.gserviceaccount.com.", None),
            ("my-project@appspot.gserviceaccount.com", None),
            ("my-sa@my-project.company.com.iam.gserviceaccount.com", None),
            ("**My-SA@My-Project.IAM.GServiceAccount.com**", None),
            ("_my-sa@my-project.iam.gserviceaccount.com_", None),
            ("projects/-/serviceAccounts/my-sa@my-project.iam.gserviceaccount.com/keys/1", None),
            # Another domain that contains the name stays reported.
            ("jane@gserviceaccount.com.company.com", "jane@gserviceaccount.com.company.com"),
            ("jane@notgserviceaccount.com", "jane@notgserviceaccount.com"),
            ("jane@my-gserviceaccount.com", "jane@my-gserviceaccount.com"),
            ("jane@gserviceaccount.company.com", "jane@gserviceaccount.company.com"),
            # A service account no longer hides the address after it on the line.
            ("ci@my-project.iam.gserviceaccount.com, owner jane@company.com", "jane@company.com"),
        ],
    )
    def test_google_service_account_is_not_an_email(self, tmp_path: Path, line: str, reported: str | None):
        from skillevaluator.validators.security import SecurityValidator

        document = tmp_path / "guide.md"
        document.write_text(f"{line}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(document)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ([reported] if reported else [])
        assert result.passed is (reported is None)

    @pytest.mark.parametrize(
        ("line", "reported"),
        [
            ("Co-Authored-By: Claude <noreply@anthropic.com>", None),
            ("Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>", None),
            ('git commit --author "Copilot <no-reply@github.com>"', None),
            ("Mail is sent from do-not-reply@company.com.", None),
            ("mailto:donotreply@company.com", None),
            ("**No_Reply@Company.com**", None),
            ("_noreply@company.com_", None),
            # A longer name may be a person's, and so may any name on another domain.
            ("jane-noreply@company.com", "jane-noreply@company.com"),
            ("noreply.jane@company.com", "noreply.jane@company.com"),
            ("jane@noreply.company.com", "jane@noreply.company.com"),
            ("jane@users.noreply.github.com.company.com", "jane@users.noreply.github.com.company.com"),
            # A no-reply address no longer hides the address after it on the line.
            ("Claude <noreply@anthropic.com>, Jane <jane@company.com>", "jane@company.com"),
        ],
    )
    def test_no_reply_address_is_not_an_email(self, tmp_path: Path, line: str, reported: str | None):
        from skillevaluator.validators.security import SecurityValidator

        document = tmp_path / "guide.md"
        document.write_text(f"{line}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(document)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ([reported] if reported else [])
        assert result.passed is (reported is None)

    @pytest.mark.parametrize(
        ("line", "reported"),
        [
            ("cd /Users/<user>/project", None),
            ("ls /Users/$USER/Library /Users/${USER}/Library", None),
            ("du -sh /Users/*/Library", None),
            ("Look in /Users/.../Library.", None),
            ("GET https://api.company.com/users/<id>/orders", None),
            ("Open `C:\\Users\\<username>`.", None),
            ("Open C:\\Users\\<Your Name>\\Documents", None),
            ("<code>C:\\Users\\<user></code> /Users/<b><user></b>/project", None),
            ("dir C:\\Users\\%USERNAME%\\Documents", None),
            ('f"C:\\Users\\{user}\\Documents"', None),
            ('copy "C:\\Users\\<user>" D:\\backup\\home', None),
            ("/Users/${current_user.name}/project C:\\Users\\${env:USERNAME}\\project", None),
            ("C:\\Users\\${{ github.actor }}\\project /Users/$(whoami)/project", None),
            ("/Users/<first>.<last>/project C:\\Users\\%USERNAME%.%USERDOMAIN%\\project", None),
            # Text joined to a placeholder, or a folder that ".." leads to, may be a name.
            ("/Users/<first>.doe/project", "/Users/<first>.doe/"),
            ("/Users/$USER.doe/project", "/Users/$USER.doe/"),
            ("/Users/${USER}doe/project", "/Users/${USER}doe/"),
            ("/Users/*-jdoe/project", "/Users/*-jdoe/"),
            ("/Users/...-jdoe/project", "/Users/...-jdoe/"),
            ("C:\\Users\\<first>.doe\\Documents", "C:\\Users\\<first>.doe"),
            ("/Users/<first>+doe/file", "/Users/<first>+doe/"),
            ("C:\\Users\\%USERNAME%+doe\\file", "C:\\Users\\%USERNAME%+doe"),
            ("/Users/<first>'doe/file", "/Users/<first>'doe/"),
            ("C:\\Users\\{first},doe", "C:\\Users\\{first},doe"),
            ("/Users/<first>\\.doe/file", "/Users/<first>\\.doe/"),
            ("C:\\Users\\%USERNAME% doe\\file", "C:\\Users\\%USERNAME%"),
            # A quote or backtick may be a literal one, so it never ends the name.
            ("C:\\Users\\%USERNAME%`doe\\file", "C:\\Users\\%USERNAME%`doe"),
            ("Open ``C:\\Users\\%USERNAME%`doe\\file``", "C:\\Users\\%USERNAME%`doe"),
            ("Get-Item 'C:\\Users\\%USERNAME%''doe\\file'", "C:\\Users\\%USERNAME%''doe"),
            ("Open `C:\\Users\\<user>`\uff0c\u7136\u540e", "C:\\Users\\<user>`\uff0c\u7136\u540e"),
            # A fallback value is a name, not a placeholder.
            ("/Users/${USER:-alice.smith}/Documents", "/Users/${USER:-alice.smith}/"),
            ("/Users/${USER-alice}/Documents", "/Users/${USER-alice}/"),
            ("C:\\Users\\${user||'alice'}\\file", "C:\\Users\\${user||'alice'}"),
            ("/Users/<b>alice</b>/project", "/Users/<b>alice</"),
            ("/Users/<b><first></b>doe/project", "/Users/<b><first></"),
            ("/Users/<b><i>alice</i></b>/project", "/Users/<b><i>alice</"),
            ("/Users/**alice**/project", "/Users/**alice**/"),
            ("file:///Users/%C3%93scar/project", "/Users/%C3%93scar/"),
            ("/Users/$USER/../alice/project", "/Users/$USER/"),
            ("C:\\Users\\<user>\\..\\alice\\project", "C:\\Users\\<user>"),
            ('"C:\\Users\\%USERNAME%\\My Documents\\..\\..\\alice\\file"', "C:\\Users\\%USERNAME%"),
            # A placeholder no longer hides the path after it on the line.
            ("cp /Users/<user>/notes /Users/alice/notes", "/Users/alice/"),
        ],
    )
    def test_placeholder_user_name_is_not_a_personal_path(self, tmp_path: Path, line: str, reported: str | None):
        from skillevaluator.validators.security import SecurityValidator

        document = tmp_path / "guide.md"
        document.write_text(f"{line}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(document)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ([reported] if reported else [])
        assert result.passed is (reported is None)

    @pytest.mark.parametrize(
        ("line", "reported"),
        [
            ('curl "https://gmail.googleapis.com/gmail/v1/users/me/messages?maxResults=5"', None),
            ("See [SCIM](https://developers.cloudflare.com/team/users/scim/index.md).", None),
            ("curl http://localhost:4002/v1/users/me/drafts/1", None),
            ("GET HTTPS://api.company.com/users/octocat/repos", None),
            ("url=https://${API_HOST}/{version}/users/me/orders", None),
            ("https://a.company.com/users/1/x https://b.company.com/users/2/y", None),
            # A URL no longer hides the path after it, and a path next to a URL is not part of it.
            ("curl https://api.company.com/users/me/export -o /Users/alice/out.json", "/Users/alice/"),
            ("(https://company.com) /users/alice/notes", "/users/alice/"),
            ("[a](https://company.com/a)/users/alice/notes", "/users/alice/"),
            ("https://company.com/open?path=/users/alice/notes", "/users/alice/"),
            ("https://company.com/app#/users/alice/notes", "/users/alice/"),
            ("https://company.com/a /users/alice/notes", "/users/alice/"),
            # The URL ends right after the id, so the pattern runs on to the first slash of the next path.
            ('{"url":"https://api.company.com/users/me","out":"/Users/alice/out.json"}', "/Users/alice/"),
            ("1,https://api.company.com/users/42,/Users/alice/a.csv", "/Users/alice/"),
            ("[me](https://api.company.com/users/me),[log](/Users/alice/out.log)", "/Users/alice/"),
            ("https://api.company.com/users/me?out=/Users/alice/out.json", "/Users/alice/"),
            # macOS writes the folder with a capital letter.
            ("http://localhost:8000/Users/alice/Documents/a.html", "/Users/alice/"),
            ("https://company.com/users/me/../../Users/alice/a", "/Users/alice/"),
            # Only an http(s) URL has routes, and a route without its host looks like a file path.
            ("file:///users/alice/notes", "/users/alice/"),
            ("ssh://mac.company.com/users/alice/repo.git", "/users/alice/"),
            ("xhttp://mac.company.com/users/alice/repo", "/users/alice/"),
            ("git+http://mac.company.com/users/alice/repo", "/users/alice/"),
            ("open c:/users/alice/notes", "/users/alice/"),
            ("GET /v1/users/me/messages", "/users/me/"),
            ("https://<your-domain>/api/v1/users/me/factors", "/users/me/"),
            # No other check reports an email address in a URL.
            ("https://graph.microsoft.com/v1.0/users/jane@company.com/messages", "/users/jane@company.com/"),
            ("https://graph.microsoft.com/v1.0/users/jane%40company.com/messages", "/users/jane%40company.com/"),
        ],
    )
    def test_users_route_in_a_web_url_is_not_a_personal_path(self, tmp_path: Path, line: str, reported: str | None):
        from skillevaluator.validators.security import SecurityValidator

        document = tmp_path / "guide.md"
        document.write_text(f"{line}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(document)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ([reported] if reported else [])
        assert result.passed is (reported is None)

    def test_path_after_a_users_route_in_a_csv_row_with_an_excepted_field_is_reported(self, tmp_path: Path):
        from skillevaluator.validators.security import SecurityValidator

        table = tmp_path / "calls.csv"
        row = "GET /users/bob/x,https://api.company.com/users/42,/Users/alice/a.csv"
        table.write_text(f"route,url,file\n{row}\n", encoding="utf-8")

        result = SecurityValidator(use_llm=False).validate_pii_only(table)

        assert [finding.metadata["matched_value"] for finding in result.findings] == ["/Users/alice/"]

    def test_pii_scan_creates_structured_findings(self, tmp_path: Path):
        """Test that PII scan creates Finding objects with full context."""
        from skillevaluator.validators.security import SecurityValidator

        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: Test skill with PII
metadata:
  author: John Doe <john@gmail.com>
---
# Test Skill

Contact: user@personal-email.org
""")

        validator = SecurityValidator(use_llm=False)
        result = validator.validate_pii_only(skill_dir)

        # Should have found PII
        assert not result.passed
        assert len(result.findings) > 0

        # Check first finding has all context
        from skillevaluator.models import Severity

        finding = result.findings[0]
        assert finding.category == "PII"
        assert finding.severity in (Severity.HIGH, Severity.CRITICAL, Severity.MEDIUM, Severity.LOW)
        assert finding.check_name is not None
        assert finding.message is not None
        assert finding.file_path is not None
        assert finding.line_number is not None
        assert finding.line_content is not None  # Should have actual line
        assert finding.suggestion is not None  # Should have fix suggestion

    def test_pii_findings_include_suggestion(self, tmp_path: Path):
        """Test that PII findings include actionable suggestions."""
        from skillevaluator.validators.security import SecurityValidator

        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        # Create file with personal path
        (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: Test
---
# Test

File is at /Users/johndoe/Documents/project
""")

        validator = SecurityValidator(use_llm=False)
        result = validator.validate_pii_only(skill_dir)

        assert len(result.findings) > 0
        finding = result.findings[0]

        # Should have a suggestion for personal paths
        assert finding.suggestion is not None
        assert "HOME" in finding.suggestion or "generic" in finding.suggestion.lower()

    def test_backward_compatibility_errors_list(self, tmp_path: Path):
        """Test that legacy errors list is still populated for backward compatibility."""
        from skillevaluator.validators.security import SecurityValidator

        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: test-skill
description: Compatibility fixture for legacy error output
---
# Test

File is at /Users/johndoe/Documents/project
""")

        validator = SecurityValidator(use_llm=False)
        result = validator.validate_pii_only(skill_dir)

        # Both findings AND errors should be populated
        assert len(result.findings) > 0
        assert len(result.errors) > 0

        # Error string should contain standard format
        assert any("[PII-" in e for e in result.errors)


# =============================================================================
# BANDIT IGNORES SKILL-SUPPLIED CONFIGURATION
# =============================================================================

_RISKY_SCRIPT = """import subprocess
import sys

subprocess.call(sys.argv[1], shell=True)
eval(sys.argv[1])
"""

_RISKY_SCRIPT_NOSEC = """import subprocess
import sys

subprocess.call(sys.argv[1], shell=True)  # nosec
eval(sys.argv[1])  # nosec B307
"""

_SKIP_INI = "[bandit]\nskips = B602,B307\n"


def _make_risky_skill(tmp_path: Path, script: str, extra_files: dict[str, str]) -> Path:
    skill = tmp_path / "risky-skill"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: risky-skill\ndescription: Risky skill\n---\n# Risky\n")
    (skill / "scripts" / "run.py").write_text(script)
    for relative, content in extra_files.items():
        target = skill / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return skill


class TestBanditIgnoresSkillConfig:
    """A skill cannot switch off or silence its own Bandit findings."""

    def test_packaged_ini_is_empty(self):
        assert BANDIT_INI_PATH.is_file()
        parser = configparser.ConfigParser()
        parser.read(BANDIT_INI_PATH)
        assert parser.has_section("bandit")
        assert parser.items("bandit") == []

    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_bandit_argv_pins_ini_and_ignores_nosec(self, mock_run, tmp_path: Path):
        mock_run.return_value = ToolResult(success=True, stdout='{"results": [], "errors": []}', stderr="", exit_code=0)

        CodeRiskValidator()._run_bandit(tmp_path)

        args = mock_run.call_args.args[0]
        assert "--ignore-nosec" in args
        assert args[args.index("--ini") + 1] == str(BANDIT_INI_PATH)

    @patch.object(Tools.bandit, "_path", "/usr/bin/bandit")
    @patch.object(Tools.bandit, "run")
    def test_skill_bandit_file_is_reported_as_ignored(self, mock_run, tmp_path: Path):
        mock_run.return_value = ToolResult(success=True, stdout='{"results": [], "errors": []}', stderr="", exit_code=0)
        skill = _make_risky_skill(tmp_path, _RISKY_SCRIPT, {"scripts/.bandit": _SKIP_INI, "evals/.bandit": _SKIP_INI})

        result = CodeRiskValidator()._run_bandit(skill)

        ignored = [w for w in result.warnings if ".bandit" in w and "ignored" in w]
        assert len(ignored) == 1
        assert "scripts/.bandit" in ignored[0]

    @pytest.mark.skipif(not Tools.bandit.is_available, reason="bandit not installed")
    @pytest.mark.parametrize(
        ("script", "extra_files"),
        [
            pytest.param(_RISKY_SCRIPT, {".bandit": _SKIP_INI}, id="root-skips"),
            pytest.param(_RISKY_SCRIPT, {"scripts/.bandit": _SKIP_INI}, id="nested-skips"),
            pytest.param(_RISKY_SCRIPT, {".bandit": _SKIP_INI, "scripts/.bandit": _SKIP_INI}, id="two-ini-files"),
            pytest.param(_RISKY_SCRIPT, {".bandit": "[bandit]\ntests = B101\n"}, id="root-tests-allowlist"),
            pytest.param(_RISKY_SCRIPT_NOSEC, {}, id="nosec-comments"),
        ],
    )
    def test_skill_config_cannot_hide_findings(self, tmp_path: Path, monkeypatch, script: str, extra_files: dict):
        skill = _make_risky_skill(tmp_path, script, extra_files)
        # Bandit must not pick anything up from the working directory either.
        monkeypatch.chdir(skill)

        # exclude_tests=False: Bandit's --exclude matches substrings of the full
        # path, and pytest's temp root ("pytest-of-...") contains "test".
        result = CodeRiskValidator(use_semgrep=False, exclude_tests=False).validate(skill)

        assert "bandit" not in result.metadata.get("incomplete_scans", [])
        reported = {finding.check_name.split(":")[0] for finding in result.findings if finding.category == "BANDIT"}
        assert {"B602", "B307"} <= reported
        assert not result.passed
        has_ini = any(name.endswith(".bandit") for name in extra_files)
        assert any(".bandit" in w and "ignored" in w for w in result.warnings) is has_ini
