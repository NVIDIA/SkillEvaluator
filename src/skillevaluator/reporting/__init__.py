# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reporting module for SkillEvaluator validation results.

This module provides reporters that render ValidationResult objects
in various formats for different use cases:

- CLIReporter: Terminal output with Rich formatting
- JSONReporter: Machine-readable JSON for CI/CD pipelines
- HTMLReporter: Standalone HTML reports for archiving/sharing
- MarkdownReporter: Markdown for PR comments and documentation
- SARIFReporter: SARIF 2.1.0 for GitHub Code Scanning
- JUnitReporter: JUnit XML for CI test-report consumers
- GitHubReporter: GitHub Actions workflow commands for inline annotations
- BadgeReporter: shields.io endpoint JSON for a README score badge
- CodeQualityReporter: GitLab Code Quality JSON for merge-request code quality reports

All reporters consume the same ValidationResult data structure from
skillevaluator.models, ensuring consistent information across all output formats.

Bundle reports add a bundle's evidence to the documents those reporters render:

- load_plugin_runtime_report: Read the runtime evidence snapshot a saved bundle run keeps
- render_plugin_runtime_reports: Render reports with a bundle run's static and runtime evidence
- render_plugin_static_reports: Render reports with a bundle's static evidence

Example usage:
    from skillevaluator.models import ValidationResult
    from skillevaluator.reporting import CLIReporter, JSONReporter

    result = ValidationResult(validator_name="SCHEMA")
    # ... populate result ...

    # CLI output
    cli = CLIReporter()
    cli.print(result)

    # JSON output
    json_reporter = JSONReporter()
    json_output = json_reporter.render(result)
"""

from skillevaluator.reporting.badge_reporter import BadgeReporter
from skillevaluator.reporting.base import ReporterBase
from skillevaluator.reporting.benchmark import BenchmarkReporter
from skillevaluator.reporting.cli import CLIReporter
from skillevaluator.reporting.codequality_reporter import CodeQualityReporter
from skillevaluator.reporting.github_reporter import GitHubReporter
from skillevaluator.reporting.html import HTMLReporter
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.reporting.junit_reporter import JUnitReporter
from skillevaluator.reporting.markdown import MarkdownReporter
from skillevaluator.reporting.plugin_runtime_io import load_plugin_runtime_report
from skillevaluator.reporting.plugin_runtime_render import render_plugin_runtime_reports
from skillevaluator.reporting.plugin_static_render import render_plugin_static_reports
from skillevaluator.reporting.sarif_reporter import SARIFReporter

__all__ = [
    "BadgeReporter",
    "BenchmarkReporter",
    "CLIReporter",
    "CodeQualityReporter",
    "GitHubReporter",
    "HTMLReporter",
    "JSONReporter",
    "JUnitReporter",
    "MarkdownReporter",
    "ReporterBase",
    "SARIFReporter",
    "load_plugin_runtime_report",
    "render_plugin_runtime_reports",
    "render_plugin_static_reports",
]
