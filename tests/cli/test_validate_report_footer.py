# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``validate`` footer lists every report file the run wrote."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator import cli as cli_module

FIXTURE = Path(__file__).parents[1] / "fixtures" / "skills" / "simple"


@pytest.fixture(autouse=True)
def _default_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKILLEVALUATOR_PROFILE", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_PREVIOUS_VERSION", raising=False)


def test_validate_footer_lists_the_badge_report_path(tmp_path: Path) -> None:
    skill = tmp_path / "simple"
    shutil.copytree(FIXTURE, skill)
    output = tmp_path / "reports"

    result = CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(skill),
            "--tiers",
            "1",
            "--no-llm",
            "--checks",
            "schema",
            "-r",
            "badge,json",
            "-o",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    badges = list(output.glob("*.badge.json"))
    assert len(badges) == 1
    # Rich wraps long paths across lines, so compare with all whitespace removed.
    printed = "".join(result.output.split())
    assert str(badges[0]) in printed
    assert str(badges[0].with_name(badges[0].name.removesuffix(".badge.json") + ".json")) in printed
