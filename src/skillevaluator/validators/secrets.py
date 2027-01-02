# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Secrets Detection Validator using Gitleaks.

Detects hardcoded secrets, API keys, tokens, and credentials using
entropy-based detection and 200+ pre-built patterns.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

from skillevaluator.constants import SCAN_EXCLUDED_DIRS
from skillevaluator.utils.scanner_install import is_rejected_scanner_download
from skillevaluator.utils.tool_runner import (
    GITLEAKS_FINDINGS_EXIT_CODE,
    Severity,
    Tools,
    create_temp_config,
    parse_json_output,
)
from skillevaluator.validators.base import Finding, ValidationResult, ValidatorBase

# Directory names Gitleaks skips at any depth. Unlike the file-walk scans, it
# keeps ``evals/`` in scope because evals.json, graders and task inputs there
# are authored and covered by the publication digest. ``.evals/`` stays in
# scope too, as it does for SkillSpector, although the digest leaves out a
# root ``.evals/``. Generated output below either, such as
# ``evals/results/``, still matches the ``results`` entry.
_GITLEAKS_EXCLUDED_DIRS = SCAN_EXCLUDED_DIRS - {"evals", ".evals"}


class SecretsValidator(ValidatorBase):
    """Scan for hardcoded secrets using Gitleaks.

    Provides entropy-based detection, 200+ pre-built patterns,
    optional git history scanning, and low false-positive rate
    via configurable allowlists.
    """

    # Map rule tags/IDs to severity levels
    _SEVERITY_KEYWORDS: ClassVar[dict[str, Severity]] = {
        "key": Severity.CRITICAL,
        "secret": Severity.CRITICAL,
        "token": Severity.CRITICAL,
        "password": Severity.CRITICAL,
        "credential": Severity.CRITICAL,
        "private-key": Severity.CRITICAL,
        "api": Severity.HIGH,
        "auth": Severity.HIGH,
        "generic": Severity.MEDIUM,
    }

    # Public NVIDIA API key detection rules
    _NVIDIA_RULES = """
[[rules]]
id = "nvidia-ngc-api-key"
description = "NVIDIA NGC API Key"
regex = '''\\$oauthtoken:\\S{84}'''
tags = ["nvidia", "ngc", "api-key"]

[[rules]]
id = "nvidia-api-key"
description = "NVIDIA API Key"
regex = '''nvapi-[A-Za-z0-9_-]{40,}'''
tags = ["nvidia", "api-key"]
"""

    def __init__(self, scan_git_history: bool = False):
        """Initialize secrets validator.

        Args:
            scan_git_history: Scan git history for secrets (slower but thorough)
        """
        self.scan_git_history = scan_git_history

    @property
    def name(self) -> str:
        return "Secrets Detection"

    @property
    def description(self) -> str:
        return "Detect hardcoded secrets, API keys, and credentials using Gitleaks"

    def validate(self, skill_path: Path) -> ValidationResult:
        """Run secrets detection on skill(s) at path."""
        return self._validate_folder_or_skill(
            skill_path,
            self._validate_single_skill,
            action_description="Scanning for secrets in",
        )

    def _validate_single_skill(self, skill_path: Path) -> ValidationResult:
        """Run Gitleaks scan on a single skill directory or file."""
        result = ValidationResult()

        if not Tools.gitleaks.is_available:
            result.add_warning(
                f"gitleaks not installed - secrets scanning skipped. {Tools.gitleaks.get_install_hint()}"
            )
            result.mark_scan_incomplete("gitleaks")
            return result

        scan_root = skill_path.resolve()
        if self.scan_git_history:
            source = str(scan_root)
            cwd = None
        else:
            # Keep no-git finding paths relative to the requested scan root so
            # allowlists cannot match unrelated absolute ancestors. Direct
            # files run from their parent, with "./" protecting option-like
            # filenames while preserving Gitleaks' native ignore semantics.
            scan_is_dir = scan_root.is_dir()
            source = "." if scan_is_dir else f"./{scan_root.name}"
            cwd = scan_root if scan_is_dir else scan_root.parent

        config_path = self._create_gitleaks_config()
        try:
            tool_result = Tools.gitleaks.run(
                [
                    "detect",
                    "--source",
                    source,
                    "--report-format",
                    "json",
                    "--report-path",
                    "-",
                    "--exit-code",
                    str(GITLEAKS_FINDINGS_EXIT_CODE),
                    "--config",
                    str(config_path),
                    *([] if self.scan_git_history else ["--no-git"]),
                ],
                cwd=cwd,
                timeout=120,
            )

            if tool_result.error_message:
                detail = tool_result.error_message
                if tool_result.managed_install_failed and not is_rejected_scanner_download(detail):
                    detail = f"{detail}. {Tools.gitleaks.get_install_hint()}"
                result.add_warning(detail.rstrip(". "))
                result.mark_scan_incomplete("gitleaks")
                return result

            def returned_report() -> None:
                # An operational failure also exits. Only a report that could
                # be read shows that Gitleaks ran.
                result.record_scanner("gitleaks", Tools.gitleaks.version)

            # The custom findings code disambiguates findings from Gitleaks'
            # default exit 1, which is also used for operational failures.
            if tool_result.exit_code == 0:
                if not tool_result.stdout.strip():
                    returned_report()
                    result.add_success(
                        check_name="gitleaks",
                        message="No secrets detected by Gitleaks",
                    )
                else:
                    findings = parse_json_output(tool_result.stdout)
                    if findings == []:
                        returned_report()
                        result.add_success(
                            check_name="gitleaks",
                            message="No secrets detected by Gitleaks",
                        )
                    elif isinstance(findings, list) and findings and all(isinstance(item, dict) for item in findings):
                        returned_report()
                        self._process_findings(findings, result)
                        result.add_error(
                            "Gitleaks returned findings with clean exit code 0; scanner status is inconsistent"
                        )
                        result.mark_scan_incomplete("gitleaks")
                    else:
                        result.add_error("Gitleaks clean exit did not return a valid empty JSON report")
                        result.mark_scan_incomplete("gitleaks")
            elif tool_result.exit_code == GITLEAKS_FINDINGS_EXIT_CODE:
                findings = parse_json_output(tool_result.stdout)
                if isinstance(findings, list) and findings and all(isinstance(item, dict) for item in findings):
                    returned_report()
                    self._process_findings(findings, result)
                else:
                    result.add_error("Gitleaks findings exit did not return a valid nonempty JSON report")
                    result.mark_scan_incomplete("gitleaks")
            else:
                error_msg = (
                    tool_result.stderr.strip()[:200] if tool_result.stderr.strip() else "scanner output redacted"
                )
                result.add_error(f"Gitleaks error (exit code {tool_result.exit_code}): {error_msg}")
                result.mark_scan_incomplete("gitleaks")

        finally:
            config_path.unlink(missing_ok=True)

        return result

    def _create_gitleaks_config(self) -> Path:
        """Create Gitleaks config with NVIDIA rules and allowlists.

        Generated output dirs (results/, versions/ and their dot forms) hold
        Tier 3 output snapshots that routinely carry harvested test
        credentials, and dependency or cache dirs are not skill content;
        gitleaks has to skip them via config since it takes no exclude flag.
        Authored ``evals/`` files stay in scope; ``evals/results/`` is skipped
        by the ``results`` entry.

        Test/example/fixture/mock skips are directory path components, not
        substrings. ``(.*)?test(.*)?`` would also skip ``latest`` and
        ``attestation``.
        """
        artifact_paths = "\n".join(
            f"    '''(^|/){re.escape(name)}(/|$)'''," for name in sorted(_GITLEAKS_EXCLUDED_DIRS)
        )
        config = f"""
[extend]
useDefault = true

[allowlist]
description = "SkillEvaluator allowlist"
paths = [
    '''(^|/)(tests?|examples?|fixtures?|mocks?)(/|$)''',
{artifact_paths}
]
regexes = [
    '''YOUR_.*_HERE''',
    '''INSERT_.*_HERE''',
    '''PLACEHOLDER''',
    '''example\\.com''',
    '''test\\.nvidia\\.com''',
    '''dummy''',
    '''fake''',
]

"""
        return create_temp_config(config + self._NVIDIA_RULES, suffix=".toml")

    def _process_findings(self, findings: list[dict], result: ValidationResult) -> None:
        """Report an already validated, nonempty Gitleaks findings list."""
        result.add_message(f"Gitleaks found {len(findings)} potential secret(s)")

        for finding in findings:
            rule_id = self._non_empty_str(finding.get("RuleID"), "unknown")
            description = self._non_empty_str(finding.get("Description"), "Secret detected")
            file_path = self._non_empty_str(finding.get("File"), "unknown")
            raw_line = finding.get("StartLine")
            line = raw_line if isinstance(raw_line, int) and not isinstance(raw_line, bool) and raw_line > 0 else None

            severity = self._determine_severity(rule_id, finding.get("Tags"))
            location = f" in {file_path}:{line}" if line is not None else ""
            message = f"{description}{location} [{rule_id}]"

            result.add_structured_finding(
                Finding(
                    category="SECRET",
                    severity=severity,
                    check_name=rule_id,
                    message=message,
                    file_path=file_path,
                    line_number=line,
                    suggestion=f"Remove the secret from {file_path}, revoke it, and read it from an environment variable",
                ),
                is_error=severity.is_error(),
            )

    @staticmethod
    def _non_empty_str(value: object, default: str) -> str:
        return value if isinstance(value, str) and value.strip() else default

    def _determine_severity(self, rule_id: object, tags: object) -> Severity:
        """Determine severity from rule ID and tags."""
        # Check tags first (more specific)
        if isinstance(tags, list | tuple):
            for tag in tags:
                if not isinstance(tag, str):
                    continue
                tag_lower = tag.lower()
                for keyword, severity in self._SEVERITY_KEYWORDS.items():
                    if keyword in tag_lower:
                        return severity

        # Fall back to rule ID
        if isinstance(rule_id, str):
            rule_lower = rule_id.lower()
            for keyword, severity in self._SEVERITY_KEYWORDS.items():
                if keyword in rule_lower:
                    return severity

        return Severity.HIGH  # Default for unknown secrets
