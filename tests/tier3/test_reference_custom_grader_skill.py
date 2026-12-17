# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The bundled create-custom-grader skill names a validate command that exists."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest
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


def _step_local_skill(root: Path, *steps: str, keep_grader: bool = False) -> tuple[Path, Path]:
    """A native task with the given [[steps]] and no verifier script of its own."""
    skill = root / "simple"
    shutil.copytree(Path(__file__).parents[1] / "fixtures" / "skills" / "simple", skill)
    assert CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--with-config"]).exit_code == 0
    case = skill / "evals" / "harbor" / "case-001"
    if keep_grader:
        (case / "tests" / "test.sh").unlink()
    else:
        shutil.rmtree(case / "tests")
    task_toml = case / "task.toml"
    task_toml.write_text(
        task_toml.read_text(encoding="utf-8") + "".join(f'\n[[steps]]\nname = "{name}"\n' for name in steps),
        encoding="utf-8",
    )
    for name in steps:
        _write(case / "steps" / name / "instruction.md", f"Run step {name}.\n")
    return skill, case


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _script(label: str) -> str:
    return f"#!/bin/sh\necho {label}\n"


def _stage(skill: Path, tmp_path: Path, name: str, mode: str = "custom_only") -> Path:
    [staged] = stage_native_harbor_tasks(skill, tmp_path / name, grading_mode=mode)
    return staged


def _warnings(skill: Path) -> list[str]:
    return [result.message.split(".")[0] for result in validate_harbor_contract(skill) if result.status != "ok"]


def _append(path: Path, text: str) -> None:
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


def _verifier_definition(case: Path):
    """Harbor's own answer for the case's only step: a dedicated or built image, or None when shared."""
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.paths import TaskPaths
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition

    config = TaskConfig.model_validate(tomllib.loads((case / "task.toml").read_text(encoding="utf-8")))
    return resolve_verifier_environment_definition(config, TaskPaths(case), config.steps[0])


IMAGE_FILES = {
    "Dockerfile": "FROM python:3.12-slim\n",
    "docker-compose.yaml": "services:\n  helper:\n    image: busybox:1.36\n",
}


MISSING_SCRIPT = r"custom_only requires evals/grader\.py or evals/grader\.sh"
NO_ENTRY_POINT = "No custom grader/test entrypoint found"


def test_step_local_verifier_scripts_stage_and_validate_as_the_guides_describe(tmp_path: Path) -> None:
    from harbor.models.task.config import TaskOS
    from harbor.models.task.paths import TaskPaths

    # A task whose only verifier script is steps/greet/tests/test.sh: the check warns, --strict exits 1.
    skill, case = _step_local_skill(tmp_path / "step-only", "greet")
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("STEP-LOCAL"))
    assert _warnings(skill) == [NO_ENTRY_POINT]
    validate = ["tier3", "validate", str(skill), "--harbor-contract"]
    assert CliRunner().invoke(cli, validate).exit_code == 0
    assert CliRunner().invoke(cli, [*validate, "--strict"]).exit_code == 1

    # custom_only resolves the step's own script, so no top-level tests/test.sh is needed or written.
    staged = _stage(skill, tmp_path, "staged-step-only")
    assert not (staged / "tests" / "test.sh").exists()
    assert "STEP-LOCAL" in (staged / "steps" / "greet" / "tests" / "test.sh").read_text(encoding="utf-8")
    # The other two modes write their own entry point and refuse a non-empty step tests/ directory.
    for mode in ("default", "default_plus_custom"):
        with pytest.raises(ValueError, match="step tests overlay"):
            _stage(skill, tmp_path, f"staged-{mode}", mode)

    # A second step with no script of its own needs the top-level one, and the check cannot tell the difference.
    task_toml = case / "task.toml"
    task_toml.write_text(task_toml.read_text(encoding="utf-8") + '\n[[steps]]\nname = "bye"\n', encoding="utf-8")
    _write(case / "steps" / "bye" / "instruction.md", "Run step bye.\n")
    assert _warnings(skill) == [NO_ENTRY_POINT]
    with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
        _stage(skill, tmp_path, "staged-missing-step-script")
    _write(case / "tests" / "test.sh", _script("TOP-LEVEL"))
    assert _warnings(skill) == []
    assert CliRunner().invoke(cli, [*validate, "--strict"]).exit_code == 0
    staged = _stage(skill, tmp_path, "staged-fallback")
    paths = TaskPaths(staged)
    # Harbor's own resolution: the step's script when it has one, the top-level script otherwise.
    assert (
        paths.discovered_step_test_path_for("greet", TaskOS.LINUX) == staged / "steps" / "greet" / "tests" / "test.sh"
    )
    assert paths.discovered_step_test_path_for("bye", TaskOS.LINUX) is None
    assert paths.discovered_test_path_for(TaskOS.LINUX) == staged / "tests" / "test.sh"

    # Next to a grader, a step with its own script runs that script instead of the entry point staging writes.
    skill, case = _step_local_skill(tmp_path / "grader", "greet", keep_grader=True)
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("STEP-LOCAL"))
    assert _warnings(skill) == []
    staged = _stage(skill, tmp_path, "staged-grader")
    assert "STEP-LOCAL" in (staged / "steps" / "greet" / "tests" / "test.sh").read_text(encoding="utf-8")
    assert "custom_grader_runner.py" in (staged / "tests" / "test.sh").read_text(encoding="utf-8")

    # While the verifier is shared, a Dockerfile or docker-compose.yaml in a step's tests/ defines no image:
    # the layout stages and the step falls back to the top-level script.
    for image_file, image_text in IMAGE_FILES.items():
        skill, case = _step_local_skill(tmp_path / f"shared-{image_file}", "greet")
        _write(case / "steps" / "greet" / "tests" / image_file, image_text)
        _write(case / "tests" / "test.sh", _script("TOP-LEVEL"))
        assert _warnings(skill) == []
        assert _verifier_definition(case) is None
        staged = _stage(skill, tmp_path, f"staged-shared-{image_file}")
        paths = TaskPaths(staged)
        assert paths.discovered_step_test_path_for("greet", TaskOS.LINUX) is None
        assert paths.discovered_test_path_for(TaskOS.LINUX) == staged / "tests" / "test.sh"
        assert "TOP-LEVEL" in (staged / "tests" / "test.sh").read_text(encoding="utf-8")
        # environment_mode = "separate" on the step turns the same layout into a dedicated image with no fallback.
        _append(case / "task.toml", '\n[steps.verifier]\nenvironment_mode = "separate"\n')
        assert _verifier_definition(case).bundled_tests
        with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
            _stage(skill, tmp_path, f"staged-separate-{image_file}")

    # A step with its own verifier image has no fallback: only a test.sh beside its Dockerfile counts.
    skill, case = _step_local_skill(tmp_path / "step-image", "greet")
    _append(case / "task.toml", '\n[steps.verifier]\nenvironment_mode = "separate"\n')
    _write(case / "steps" / "greet" / "tests" / "Dockerfile", IMAGE_FILES["Dockerfile"])
    _write(case / "tests" / "test.sh", _script("TOP-LEVEL"))
    assert _verifier_definition(case).bundled_tests
    assert _warnings(skill) == []  # the check is quiet although staging rejects this layout
    with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
        _stage(skill, tmp_path, "staged-step-image-top-script")
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("IMAGE-LOCAL"))
    staged = _stage(skill, tmp_path, "staged-step-image")
    assert "IMAGE-LOCAL" in (staged / "steps" / "greet" / "tests" / "test.sh").read_text(encoding="utf-8")

    # A task-level verifier image is not satisfied by a step's script either.
    skill, case = _step_local_skill(tmp_path / "task-image", "greet")
    task_toml = case / "task.toml"
    task_toml.write_text(
        task_toml.read_text(encoding="utf-8").replace("[verifier]\n", '[verifier]\nenvironment_mode = "separate"\n', 1),
        encoding="utf-8",
    )
    _write(case / "tests" / "Dockerfile", "FROM python:3.12-slim\n")
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("STEP-LOCAL"))
    with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
        _stage(skill, tmp_path, "staged-task-image-step-script")
    _write(case / "tests" / "test.sh", _script("IMAGE-LOCAL"))
    staged = _stage(skill, tmp_path, "staged-task-image")
    assert "IMAGE-LOCAL" in (staged / "tests" / "test.sh").read_text(encoding="utf-8")

    # A step's own environment_mode wins over the task's: a shared step ignores the task's Dockerfile.
    skill, case = _step_local_skill(tmp_path / "step-shared-in-separate-task", "greet")
    task_toml = case / "task.toml"
    task_toml.write_text(
        task_toml.read_text(encoding="utf-8").replace("[verifier]\n", '[verifier]\nenvironment_mode = "separate"\n', 1),
        encoding="utf-8",
    )
    _write(case / "tests" / "Dockerfile", IMAGE_FILES["Dockerfile"])
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("STEP-LOCAL"))
    with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
        _stage(skill, tmp_path, "staged-step-inherits-task-image")
    _append(case / "task.toml", '\n[steps.verifier]\nenvironment_mode = "shared"\n')
    assert _verifier_definition(case) is None
    staged = _stage(skill, tmp_path, "staged-step-shared-in-separate-task")
    assert not (staged / "tests" / "test.sh").exists()

    # An environment table makes the verifier separate without environment_mode. Its docker_image is a dedicated
    # image whose own tests/ directory, at the step or task level that sets it, must hold the script.
    for level, header, wrong, right in (
        ("task", "[verifier.environment]", "steps/greet/tests", "tests"),
        ("step", "[steps.verifier.environment]", "tests", "steps/greet/tests"),
    ):
        skill, case = _step_local_skill(tmp_path / f"{level}-docker-image", "greet")
        _append(case / "task.toml", f'\n{header}\ndocker_image = "registry.example/verifier:1"\n')
        definition = _verifier_definition(case)
        assert definition.bundled_tests
        assert definition.config.docker_image == "registry.example/verifier:1"
        _write(case / wrong / "test.sh", _script("WRONG-DIRECTORY"))
        with pytest.raises(FileNotFoundError, match=MISSING_SCRIPT):
            _stage(skill, tmp_path, f"staged-{level}-docker-image-wrong-directory")
        _write(case / right / "test.sh", _script("IMAGE-LOCAL"))
        staged = _stage(skill, tmp_path, f"staged-{level}-docker-image")
        assert "IMAGE-LOCAL" in (staged / right / "test.sh").read_text(encoding="utf-8")

    # An environment table with no docker_image and no Dockerfile builds the separate verifier from
    # environment/, which receives the uploaded tests, so a step's own script still resolves.
    skill, case = _step_local_skill(tmp_path / "environment-table", "greet")
    _append(case / "task.toml", "\n[verifier.environment]\ncpus = 1\n")
    definition = _verifier_definition(case)
    assert definition is not None and not definition.bundled_tests
    _write(case / "steps" / "greet" / "tests" / "test.sh", _script("STEP-LOCAL"))
    staged = _stage(skill, tmp_path, "staged-environment-table")
    assert not (staged / "tests" / "test.sh").exists()


def test_every_guide_states_the_step_local_verifier_rules() -> None:
    repo = Path(__file__).parents[2]
    for path, markers in (
        (SKILL / "SKILL.md", ("Keep `--strict`",)),
        (repo / "skills/skillevaluator/references/custom-graders.md", ("is a static check",)),
        (repo / "docs/custom-graders.mdx", ("The check is static.", "The check warns when the task's")),
    ):
        passage = " ".join(" ".join(_passage(path, marker).split()) for marker in markers)
        for phrase in (
            "a script to resolve for every verifier pass",
            "a step's pass runs `steps/<step-name>/tests/test.sh` when the step has one and `tests/test.sh` otherwise",
            "needs no top-level `tests/test.sh`",
            "staging fails for a step that has neither script",
            "a non-empty `steps/<step-name>/tests/` directory fails staging",
            "A verifier is shared by default, and separate when its `[verifier]` table (`[steps.verifier]` for a step)"
            ' sets `environment_mode = "separate"` or has an `environment` table',
            "a step's own `environment_mode` or `environment` table wins, and a step with neither uses the task's",
            "A pass with a separate verifier and a dedicated image (a `docker_image` in `[verifier.environment]`"
            " (`[steps.verifier.environment]` for a step), or a `Dockerfile` or `docker-compose.yaml` in `tests/`)"
            " has no fallback: Harbor uploads no tests to it",
            "the `tests/` directory at the level that defines the image",
            "With a shared verifier, a `Dockerfile` or `docker-compose.yaml` in `tests/` defines no image,"
            " so staging accepts the layout and the step's pass resolves its script as for any shared verifier",
            "such as a step whose separate verifier has its own image and a `test.sh` only at the top level",
            "runs that script instead of the entry point staging writes",
            "it never looks in `steps/<step-name>/tests/`",
            "`No custom grader/test entrypoint found`, so `--strict` exits `1` for it",
            "cannot tell a step that has its own script from one that has none",
            "`grading.mode=custom_only requires evals/grader.py or evals/grader.sh`",
        ):
            assert phrase in passage, (path, phrase)
        # A Dockerfile or compose file only makes a dedicated image for a separate verifier.
        assert "A pass with a dedicated verifier image" not in passage, path

    page = repo / "docs/custom-graders.mdx"
    for marker, phrases in (
        (
            "- Use `custom_only` when the native task must own those surfaces.",
            (
                "A verifier is shared by default, and separate when its `[verifier]` table (`[steps.verifier]` for a step)"
                ' sets `environment_mode = "separate"` or has an `environment` table',
                "A separate verifier instead has a dedicated image when `[verifier.environment]`"
                " (`[steps.verifier.environment]` for a step) sets `docker_image`, or when a `Dockerfile` or"
                " `docker-compose.yaml` is in the step's or task's `tests/` directory. The `tests/` directory at the"
                " level that defines the image must contain its own test script, and Harbor uploads no tests to it."
                " With a shared verifier, those two files define no image.",
            ),
        ),
        (
            "`custom_only` refuses to run without a grader",
            (
                "A separate verifier with a dedicated image, defined by a `docker_image` in `[verifier.environment]`"
                " (`[steps.verifier.environment]` for a step) or by a `Dockerfile` or `docker-compose.yaml` in a step or"
                " task `tests/` directory, must have its own test script in the `tests/` directory at the level that defines the image, because Harbor uploads no"
                " tests to it. With a shared verifier, those files define no image.",
            ),
        ),
    ):
        passage = " ".join(_passage(page, marker).split())
        for phrase in phrases:
            assert phrase in passage, (marker, phrase)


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
