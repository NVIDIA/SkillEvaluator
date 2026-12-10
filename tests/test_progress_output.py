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

    @pytest.mark.parametrize(
        ("name", "overrides", "outcome"),
        [
            ("renamed", {}, "1 error(s)"),
            ("renamed", {"SCHEMA.name_consistency": Severity.LOW}, "ok"),
            ("sample", {}, "ok"),
            ("sample", {"SCHEMA.folder_hierarchy": Severity.HIGH}, "1 error(s)"),
        ],
    )
    def test_completion_line_reports_outcome(self, tmp_path, progress_capture, name, overrides, outcome):
        """The outcome is the check's verdict under the policy, which --fail-fast stops on."""
        skill = tmp_path / "sample"
        skill.mkdir()
        (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Test skill\n---\n# Sample\n\nBody.\n")

        commands.run_validation(skill, checks="schema", policy=ValidationPolicy(severity_overrides=overrides))

        assert re.search(rf"\[1/1\] schema done in [\d.]+s \({re.escape(outcome)}[,)]", progress_capture.getvalue())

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

    @pytest.mark.parametrize(
        ("heading", "override", "passed"),
        [
            ("", None, False),
            ("", {"SCHEMA.body_heading": Severity.LOW}, True),
            ("# A\n\n", None, True),
            ("# A\n\n", {"SCHEMA.body_recommended_section": Severity.HIGH}, False),
        ],
    )
    def test_plugin_progress_covers_bundled_checks_and_duration(
        self, tmp_path, progress_capture, heading, override, passed
    ):
        from skillevaluator.tier1.plugin_public import run_public_plugin_validation

        manifest = tmp_path / ".claude-plugin/plugin.json"
        manifest.parent.mkdir()
        manifest.write_text('{"name":"demo"}', encoding="utf-8")
        member = tmp_path / "skills/a/SKILL.md"
        member.parent.mkdir(parents=True)
        member.write_text(f"---\nname: a\ndescription: Follow the workflow.\n---\n{heading}Body.\n", encoding="utf-8")

        policy = ValidationPolicy(severity_overrides=override) if override else None
        run_public_plugin_validation(tmp_path, checks="schema,quality", min_score=0, policy=policy)

        output = progress_capture.getvalue()
        assert "[1/3] schema ..." in output
        assert "[2/3] schema ..." in output
        assert "[3/3] quality ..." in output
        assert output.count("done in") == 3
        # The member's schema verdict under the policy: a lowered finding passes, a raised advisory fails.
        assert bool(re.search(r"\[2/3\] schema done in [\d.]+s \(ok", output)) is passed
