# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bundled create-custom-grader skill names a validate command that exists."""

from __future__ import annotations

import shutil
from pathlib import Path

from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3.evals_spec import validate_harbor_contract
from skillevaluator.tier3.harbor.adapter import stage_native_harbor_tasks

SKILL = Path(__file__).parents[2] / "src/skillevaluator/tier3/reference_skills/create-custom-grader"
SKILL_TEXT = (SKILL / "SKILL.md").read_text(encoding="utf-8")
EVALS_TEXT = (SKILL / "evals" / "evals.json").read_text(encoding="utf-8")


def test_every_command_that_names_the_contract_flag_is_a_tier3_validate_command(tmp_path: Path) -> None:
    # Only `tier3 validate` has --harbor-contract; `validate` rejects it as an unknown option.
    lines = [line for line in (SKILL_TEXT + "\n" + EVALS_TEXT).splitlines() if "--harbor-contract" in line]

    assert lines
    assert all("tier3 validate" in line for line in lines), lines

    # What the command does with tests/test.sh, as the three texts that describe it say: a task with a grader
    # passes without it (staging writes it), and a task with neither a grader nor test.sh gets a warning.
    skill = tmp_path / "simple"
    shutil.copytree(Path(__file__).parents[1] / "fixtures" / "skills" / "simple", skill)
    assert CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--with-config"]).exit_code == 0
    tests = skill / "evals" / "harbor" / "case-001" / "tests"
    (tests / "test.sh").unlink()
    assert {result.status for result in validate_harbor_contract(skill)} == {"ok"}
    for mode in ("default", "custom_only", "default_plus_custom"):
        [staged] = stage_native_harbor_tasks(skill, tmp_path / f"staged-{mode}", grading_mode=mode)
        assert (staged / "tests" / "test.sh").is_file(), mode
    (tests / "grader.py").unlink()
    assert [result.status for result in validate_harbor_contract(skill) if result.status != "ok"] == ["warning"]
    # A script the author keeps in test.sh runs only in custom_only; the other modes stage their own entry point.
    (tests / "test.sh").write_text("#!/bin/sh\necho OWN-VERIFIER\n", encoding="utf-8")
    for mode, kept in (("default", False), ("custom_only", True), ("default_plus_custom", False)):
        [staged] = stage_native_harbor_tasks(skill, tmp_path / f"own-{mode}", grading_mode=mode)
        assert ("OWN-VERIFIER" in (staged / "tests" / "test.sh").read_text(encoding="utf-8")) is kept, mode
    repo = Path(__file__).parents[2]
    for path, marker in (
        (SKILL / "SKILL.md", "Keep `--strict`"),
        (repo / "skills/skillevaluator/references/custom-graders.md", "is a static check"),
        (repo / "docs/custom-graders.mdx", "The check is static."),
    ):
        passage = " ".join(_passage(path, marker).split())
        assert "does not require `tests/test.sh`" in passage, path
        assert "staging replaces `tests/test.sh` with its own entry point" in passage, path


def _passage(path: Path, marker: str) -> str:
    text = path.read_text(encoding="utf-8")
    start = text.index(marker)
    end = text.find("\n\n", start)
    return text[start : end if end != -1 else None]


def test_every_reserved_metric_name_is_listed_in_the_grader_authoring_text() -> None:
    from skillevaluator.tier3.harbor.metrics import RESERVED_METRIC_NAMES

    repo = Path(__file__).parents[2]
    passages = {
        "bundled skill": _passage(SKILL / "SKILL.md", "Never emit custom metric names"),
        "agent skill reference": _passage(
            repo / "skills/skillevaluator/references/custom-graders.md", "Do not name custom metrics"
        ),
        "docs page": _passage(repo / "docs/custom-graders.mdx", "reserved standard or reward-metadata names"),
    }

    missing = {
        where: sorted(n for n in RESERVED_METRIC_NAMES if f"`{n}`" not in text) for where, text in passages.items()
    }

    assert not any(missing.values()), missing
