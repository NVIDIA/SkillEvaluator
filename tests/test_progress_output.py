# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 validation streams per-check progress.

All Tier 1 results used to be buffered until the final report; on slow
targets the run printed nothing for many minutes and looked hung. Each
check must announce itself when it starts and report its duration when
it completes, on the progress (stderr) console.
"""

import io
import re
from pathlib import Path

import pytest
from rich.console import Console

from skillevaluator.constants import CONTENT_TYPE_PLUGIN
from skillevaluator.models.result import Severity
from skillevaluator.tier1 import commands
from skillevaluator.validators.policy import ValidationPolicy


@pytest.fixture
def progress_capture(monkeypatch) -> io.StringIO:
    buffer = io.StringIO()
    monkeypatch.setattr(commands, "progress_console", Console(file=buffer, force_terminal=False, width=200))
    return buffer


@pytest.fixture
def tiny_skill(tmp_path) -> Path:
    skill = tmp_path / "tiny-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: tiny-skill\ndescription: minimal test skill\n---\n\n# Tiny\n\nDoes nothing.\n"
    )
    return skill


class TestPerCheckProgress:
    def test_enabled_checks_default_and_aliases_are_explicit(self):
        assert commands._enabled_checks(None) == set(commands.DEFAULT_CHECKS)
        assert commands._enabled_checks(" schema, code, dependencies, licence, script-lint, version ,, ") == {
            "schema",
            "code-integrity",
            "dependency",
            "license",
            "lint",
            "version",
        }

    def test_each_check_announces_start_and_duration(self, tiny_skill, progress_capture):
        commands.run_validation(tiny_skill, checks="schema,license")

        output = progress_capture.getvalue()
        assert "[1/2] schema ..." in output
        assert "[2/2] license ..." in output
        assert output.count("done in") == 2

    def test_completion_line_reports_outcome(self, tiny_skill, progress_capture):
        commands.run_validation(tiny_skill, checks="license")

        output = progress_capture.getvalue()
        assert "[1/1] license done in" in output
        assert "s (" in output  # duration followed by outcome summary

    def test_step_count_reflects_enabled_checks_only(self, tiny_skill, progress_capture):
        commands.run_validation(tiny_skill, checks="schema")

        output = progress_capture.getvalue()
        assert "[1/1] schema" in output
        assert "[1/2]" not in output

    def test_step_count_excludes_skill_only_checks_for_plugin(self, tmp_path, progress_capture):
        plugin = tmp_path / "my-plugin"
        plugin.mkdir()
        (plugin / "agent_plugin.yaml").write_text(
            """
name: my-bundle
author:
  email: dev@example.com
skills:
  refs:
    - "github::example-org/example-repo::skills::build-infra"
""",
            encoding="utf-8",
        )

        commands.run_validation(plugin, checks="schema,quality,lint", content_type=CONTENT_TYPE_PLUGIN)

        output = progress_capture.getvalue()
        assert "[1/1] schema ..." in output
        assert "quality" not in output
        assert "lint" not in output

    def test_plugin_progress_covers_bundled_checks_and_duration(self, tmp_path, progress_capture):
        from skillevaluator.tier1.plugin_public import run_public_plugin_validation

        manifest = tmp_path / ".claude-plugin/plugin.json"
        manifest.parent.mkdir()
        manifest.write_text('{"name":"demo"}', encoding="utf-8")
        member = tmp_path / "skills/a/SKILL.md"
        member.parent.mkdir(parents=True)
        member.write_text("---\nname: a\ndescription: Follow the workflow.\n---\nBody.\n", encoding="utf-8")

        run_public_plugin_validation(tmp_path, checks="schema,quality", min_score=0)

        output = progress_capture.getvalue()
        assert "[1/3] schema ..." in output
        assert "[2/3] schema ..." in output
        assert "[3/3] quality ..." in output
        assert output.count("done in") == 3

    @pytest.mark.parametrize(
        ("overrides", "passed"),
        [
            ({}, False),
            ({"SCHEMA.name_consistency": Severity.LOW}, True),
            ({"SCHEMA.name_consistency": Severity.LOW, "SCHEMA.folder_hierarchy": Severity.HIGH}, False),
        ],
    )
    def test_completion_line_reports_the_verdict_under_the_policy(self, tmp_path, progress_capture, overrides, passed):
        skill = tmp_path / "sample"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: renamed\ndescription: Test skill\n---\n# Sample\n\nBody.\n")

        commands.run_validation(skill, checks="schema", policy=ValidationPolicy(severity_overrides=overrides))

        verdict = re.search(r"\[1/1\] schema done in [\d.]+s \((ok|\d+ error\(s\))", progress_capture.getvalue())
        assert (verdict.group(1) == "ok") is passed

    @pytest.mark.parametrize("lowered", [False, True])
    def test_plugin_completion_line_reports_the_verdict_under_the_policy(self, tmp_path, progress_capture, lowered):
        from skillevaluator.tier1.plugin_public import run_public_plugin_validation

        manifest = tmp_path / ".claude-plugin/plugin.json"
        manifest.parent.mkdir()
        manifest.write_text('{"name":"demo"}', encoding="utf-8")
        member = tmp_path / "skills/a/SKILL.md"
        member.parent.mkdir(parents=True)
        member.write_text("---\nname: a\ndescription: Follow the workflow.\n---\nBody.\n", encoding="utf-8")
        policy = ValidationPolicy(severity_overrides={"SCHEMA.body_heading": Severity.LOW}) if lowered else None

        run_public_plugin_validation(tmp_path, checks="schema", policy=policy)

        verdict = re.search(r"\[2/2\] schema done in [\d.]+s \((ok|\d+ error\(s\))", progress_capture.getvalue())
        assert (verdict.group(1) == "ok") is lowered
