# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner
from tests.changelog_entries import changelog_entry, newer_than_0_9_0

from skillevaluator.cli import cli
from skillevaluator.tier3 import commands, workflow
from skillevaluator.tier3.harbor import secure_copy
from skillevaluator.tier3.harbor.adapter import _write_dataset_toml
from skillevaluator.tier3.toml_utils import toml_quote


def _skill(tmp_path: Path) -> Path:
    skill = tmp_path / "sample-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: sample-skill\ndescription: Test fixture.\n---\n# Sample\n",
        encoding="utf-8",
    )
    return skill


def _denied(path: Path | str) -> PermissionError:
    return PermissionError(13, "Permission denied", str(path))


def _denial(path: Path) -> str:  # how the CLI shows _denied(path), quoted as OSError quotes a file name
    return f"[Errno 13] Permission denied: {str(path)!r}"


_RUN: dict[str, Callable[[Path, bool], int]] = {  # each command as a Python caller runs it
    "init-harbor-task": lambda skill, force: commands.init_harbor_task(
        skill, force=force, case_id="case-001", mode="custom_only", language="python", with_config=False
    ),
    "init-custom-grader": lambda skill, force: commands.init_custom_grader(
        skill, mode="default_plus_custom", language="python", force=force, no_config=False
    ),
}


def test_harbor_scaffold_verifier_timeout_covers_all_structured_judge_attempts(tmp_path: Path) -> None:
    skill = _skill(tmp_path)

    assert (
        commands.init_harbor_task(
            skill,
            force=False,
            case_id="case-001",
            mode="default",
            language="python",
            with_config=True,
        )
        == 0
    )
    task = tomllib.loads((skill / "evals" / "harbor" / "case-001" / "task.toml").read_text(encoding="utf-8"))

    assert task["verifier"]["timeout_sec"] >= (3 * 2 * 90) + 60
    assert task["agent"]["timeout_sec"] == 900.0


@pytest.mark.parametrize("case_id", ["../outside", r"..\outside", "/tmp/outside", r"C:\outside"])
def test_scaffold_rejects_escaping_case_id_before_mutation(tmp_path: Path, case_id: str) -> None:
    skill = _skill(tmp_path)

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--case-id", case_id])

    assert result.exit_code != 0
    assert not (skill / "evals").exists()


@pytest.mark.parametrize("case_id", ["dataset.toml", "README.md", "metric.py", "results"])
def test_scaffold_rejects_harbor_root_reserved_name_before_mutation(tmp_path: Path, case_id: str) -> None:
    skill = _skill(tmp_path)

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--case-id", case_id])

    assert result.exit_code != 0
    assert not (skill / "evals").exists()


def test_scaffold_rejects_symlinked_evals_root_without_touching_target(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    (skill / "evals").symlink_to(outside, target_is_directory=True)

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code != 0
    assert (skill / "evals").is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_custom_grader_rejects_symlinked_evals_root_without_touching_target(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    (skill / "evals").symlink_to(outside, target_is_directory=True)

    result = CliRunner().invoke(cli, ["init-custom-grader", str(skill)])

    assert result.exit_code != 0
    assert (skill / "evals").is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (outside / "grader.py").exists()


@pytest.mark.parametrize(
    ("invalid_name", "invalid_content", "named_relative"),
    [
        pytest.param("evals.json", "{not-json", True, id="malformed-eval-dataset"),
        pytest.param("config.yml", "harbor: [not-valid\n", False, id="malformed-eval-config"),
        pytest.param("evals.yaml", "evals: []\n", False, id="second-eval-dataset"),
        pytest.param(
            "config.yml",
            'schema_version: 1\n"bad\\rNAME\\nDETAIL\\u2028MORE\\u2029END": 1\n',
            False,
            id="key-with-line-breaks",
        ),
    ],
)
def test_scaffold_rejects_malformed_existing_authored_state_without_with_config(
    tmp_path: Path,
    invalid_name: str,
    invalid_content: str,
    named_relative: bool,
) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    if invalid_name != "evals.json":
        (evals / "evals.json").write_text(
            json.dumps(
                {
                    "skill_name": "sample-skill",
                    "evals": [{"id": "case-001", "prompt": "Q", "expected_output": "A"}],
                }
            ),
            encoding="utf-8",
        )
    invalid = evals / invalid_name
    invalid.write_text(invalid_content, encoding="utf-8")
    before = {path.name: path.read_bytes() for path in evals.iterdir()}

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    # An error message and exit 1, not a traceback, naming the skill's file rather than the private copy.
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert result.output.startswith("Error: ") and len(result.output.splitlines()) == 1, result.output
    assert result.stdout == ""  # the error goes to stderr
    if "DETAIL" in invalid_content:  # the key's line breaks are escaped, not dropped
        assert "bad\\rNAME\\nDETAIL\\u2028MORE\\u2029END" in result.output
    assert "skillevaluator-scaffold-" not in result.output.replace(str(skill.resolve()), "<skill>")
    assert (f"Error: evals/{invalid_name}: " if named_relative else str(invalid.resolve())) in result.output
    assert not (evals / "harbor").exists()
    assert {path.name: path.read_bytes() for path in evals.iterdir()} == before
    if named_relative:  # tier3 PATH runs the same check on a snapshot of the skill
        with workflow._source_snapshot(skill) as snapshot, pytest.raises(ValueError, match=rf"^evals/{invalid_name}: "):
            workflow._prepare_dataset(skill, source_path=snapshot)


@pytest.mark.parametrize(
    ("invalid_name", "invalid_content"),
    [
        pytest.param("evals.yaml", "evals: []\n", id="second-eval-dataset"),
        pytest.param("config.yml", "harbor: [not-valid\n", id="malformed-eval-config"),
        pytest.param("config.yml", "harbor:\n  n_attempts: 2\n  n_attempts: 5\n", id="repeated-config-key"),
        pytest.param("config.yml", b"harbor:\n  n_attempts: \xff\n", id="config-not-utf-8"),
        pytest.param("config.yml", "- a\n", id="config-not-a-mapping"),
        pytest.param("grader.py", "x = 1\n", id="existing-grader"),
        pytest.param(
            "config.yml",
            'schema_version: 1\n"bad\\rNAME\\nDETAIL\\u2028MORE\\u2029END": 1\n',
            id="key-with-line-breaks",
        ),
    ],
)
def test_custom_grader_reports_malformed_authored_state_as_an_error(
    tmp_path: Path, invalid_name: str, invalid_content: str | bytes
) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    (evals / "evals.json").write_text("[]", encoding="utf-8")
    invalid = evals / invalid_name
    invalid.write_bytes(invalid_content if isinstance(invalid_content, bytes) else invalid_content.encode("utf-8"))
    before = {path.name: path.read_bytes() for path in evals.iterdir()}

    result = CliRunner().invoke(cli, ["init-custom-grader", str(skill)])

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert result.output.startswith("Error: ") and len(result.output.splitlines()) == 1, result.output
    assert result.stdout == ""  # the error goes to stderr
    if "DETAIL" in str(invalid_content):  # the key's line breaks are escaped, not dropped
        assert "bad\\rNAME\\nDETAIL\\u2028MORE\\u2029END" in result.output
    assert str(invalid.resolve()) in result.output
    assert "skillevaluator-custom-grader-" not in result.output.replace(str(skill.resolve()), "<skill>")
    assert {path.name: path.read_bytes() for path in evals.iterdir()} == before


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions and a non-root user")
@pytest.mark.parametrize("command", list(_RUN))
@pytest.mark.parametrize("read_only", ["evals", "skill", "skill-with-evals", "existing-case"])
@pytest.mark.parametrize("copy_path", ["descriptor", "fallback"])
def test_scaffold_names_evals_when_it_cannot_be_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    read_only: str,
    copy_path: str,
) -> None:
    run = _RUN[command]
    if read_only == "existing-case" and command != "init-harbor-task":
        pytest.skip("only init-harbor-task replaces a case folder with --force")
    if copy_path == "fallback":  # the copy used where no atomic rename is available
        monkeypatch.setattr(secure_copy, "_ATOMIC_RENAME", None)
    elif secure_copy._ATOMIC_RENAME is None or not secure_copy._DESCRIPTOR_BACKEND:
        pytest.skip("this host has only the fallback copy")
    skill = _skill(tmp_path)
    evals = skill / "evals"
    case = evals / "harbor" / "case-001"
    if read_only in {"evals", "skill-with-evals"}:
        evals.mkdir()
        (evals / "evals.json").write_text(
            json.dumps(
                {"skill_name": "sample-skill", "evals": [{"id": "case-001", "prompt": "Q", "expected_output": "A"}]}
            ),
            encoding="utf-8",
        )
    elif read_only == "existing-case":
        assert run(skill, False) == 0
    locked = {"evals": evals, "skill": skill, "skill-with-evals": skill, "existing-case": case}[read_only]
    force = read_only == "existing-case"  # --force has to remove the read-only case folder's copy
    before = {path: path.read_bytes() if path.is_file() else None for path in skill.rglob("*")}
    locked.chmod(0o555)
    try:
        result = CliRunner().invoke(cli, [command, str(skill), *(["--force"] if force else [])])
        with pytest.raises(PermissionError) as raised:  # the error keeps its type and a file name, not just text
            run(skill, force)
    finally:
        locked.chmod(0o755)

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert len(result.output.splitlines()) == 1, result.output
    assert result.stdout == ""  # the error goes to stderr
    # Nothing was written, and no hidden staging folder is left beside evals/.
    assert {path: path.read_bytes() if path.is_file() else None for path in skill.rglob("*")} == before
    # A read-only skill folder: creating evals/ fails, so the message names evals/ itself, not its staging folder.
    if read_only.startswith("skill"):
        assert f"Permission denied: {str(evals.resolve())!r}" in result.output  # quoted as OSError quotes it
        assert raised.value.filename == str(evals.resolve())
    else:  # the read-only folder itself or an entry in it
        assert f"Permission denied: {raised.value.filename!r}" in result.output
        assert raised.value.filename.startswith(str(locked.resolve()))


@pytest.mark.parametrize("command", ["init-harbor-task", "init-custom-grader"])
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            lambda _skill, _root: _denied(Path("evals")), lambda skill: _denial(skill / "evals"), id="relative"
        ),
        # The fallback copy's hidden folders beside evals/, and paths inside them, are named as evals/.
        pytest.param(
            lambda skill, _root: _denied(skill / ".evals.staging-0a1b"),
            lambda skill: _denial(skill / "evals"),
            id="staging-folder",
        ),
        pytest.param(
            lambda skill, _root: _denied(skill / ".evals.staging-0a1b" / "harbor"),
            lambda skill: _denial(skill / "evals" / "harbor"),
            id="in-staging",
        ),
        pytest.param(
            lambda skill, _root: _denied(skill / ".evals.rollback-0a1b"),
            lambda skill: _denial(skill / "evals"),
            id="rollback-folder",
        ),
        pytest.param(  # the fallback's inbound stage beside the private evals/
            lambda _skill, root: _denied(root / ".evals.staging-0a1b" / "harbor"),
            lambda skill: _denial(skill / "evals" / "harbor"),
            id="private-stage",
        ),
        pytest.param(
            lambda skill, _root: PermissionError(
                1, "Operation not permitted", str(skill / ".evals.staging-0a1b"), None, str(skill / "evals")
            ),
            lambda skill: f"[Errno 1] Operation not permitted: {str(skill / 'evals')!r}",
            id="staging-renamed-onto-evals",
        ),
        pytest.param(  # moving evals/ aside to its backup
            lambda skill, _root: PermissionError(
                1, "Operation not permitted", str(skill / "evals"), None, str(skill / ".evals.backup-0a1b")
            ),
            lambda skill: f"[Errno 1] Operation not permitted: {str(skill / 'evals')!r}",
            id="backup-as-second-name",
        ),
        pytest.param(  # paths in the message text, as secure_copy's own errors give them
            lambda skill, _root: ValueError(f"{skill / '.evals.staging-0a1b'} not moved: {skill / '.evals.backup-0a'}"),
            lambda skill: f"{skill / 'evals'} not moved: {skill / 'evals'}",
            id="paths-in-text",
        ),
        pytest.param(  # FileExistsError(path) has no file name, only text
            lambda _skill, root: FileExistsError(str(root / "evals")),
            lambda skill: str(skill / "evals"),
            id="private-path-as-text",
        ),
        # Other file names are kept.
        pytest.param(
            lambda skill, _root: _denied(skill.parent / ".evals.staging-0a1b"), None, id="staging-name-elsewhere"
        ),
        pytest.param(lambda skill, _root: _denied(skill / ".evals.bak"), None, id="similar-hidden-name"),
        pytest.param(lambda skill, _root: _denied(skill / ".evals.staging-0a1b.txt"), None, id="staging-like-file"),
        pytest.param(lambda skill, _root: _denied(skill / ".evals.staging-0a1b-old"), None, id="staging-like-folder"),
        pytest.param(  # a longer path that only ends with the skill's
            lambda skill, _root: _denied(f"{skill.parent / 'x'}{skill / '.evals.staging-0a1b'}"), None, id="longer-path"
        ),
        pytest.param(lambda _skill, _root: OSError(28, "No space left on device"), None, id="no-file-name"),
        pytest.param(
            lambda skill, _root: PermissionError(
                1, "Operation not permitted", str(skill / "evals" / "a"), None, str(skill / "evals" / "b")
            ),
            None,
            id="second-name-kept",
        ),
        pytest.param(lambda _skill, _root: ValueError("bad\x1b[2J name"), None, id="terminal-control"),
        pytest.param(lambda _skill, _root: ValueError("bad\r\nname"), None, id="line-breaks"),
    ],
)
def test_scaffold_commands_print_an_error_and_strip_terminal_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    error: Callable[[Path, Path], Exception],
    expected: Callable[[Path], str] | None,
) -> None:
    (tmp_path / "a[b]+c$(d)").mkdir()  # regex characters in the skill's path
    skill = _skill(tmp_path / "a[b]+c$(d)").resolve()
    errors: list[Exception] = []

    def fail(*args: object, allowed_root: Path, **kwargs: object) -> None:  # publishing evals/ fails
        errors.append(error(skill, allowed_root))  # allowed_root is the private copy's folder
        raise errors[-1]

    monkeypatch.setattr(commands, "copytree_secure", fail)

    # color=True keeps escape sequences in the output, as a terminal would show them.
    result = CliRunner().invoke(cli, [command, str(skill)], color=True)

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert result.output.startswith("Error: ") and len(result.output.splitlines()) == 1, result.output
    assert result.stdout == ""  # the error goes to stderr
    assert "\x1b" not in result.output
    raised = errors[0]
    if "\n" in str(raised):
        assert "bad\\r\\nname" in result.output
    if expected or isinstance(raised, OSError):  # the whole message; names not mapped are kept as they were
        assert result.output == f"Error: {expected(skill) if expected else raised}\n"
    with pytest.raises(Exception) as caught:  # a Python caller gets the same exception class and errno
        _RUN[command](skill, False)
    assert (type(caught.value), getattr(caught.value, "errno", None)) == (
        type(errors[-1]),
        getattr(raised, "errno", None),
    )


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({"id": "case-001", "expected_output": "A"}, id="missing-prompt"),
        pytest.param({"id": "case-001", "prompt": 7, "expected_output": "A"}, id="numeric-prompt"),
        pytest.param({"id": "case-001", "prompt": "Q"}, id="missing-expected-output"),
        pytest.param({"id": "case-001", "prompt": "Q", "expected_output": []}, id="non-string-output"),
        pytest.param(
            {"id": "case-001", "prompt": "Q", "expected_output": "A", "assertions": "not-a-list"},
            id="non-list-assertions",
        ),
        pytest.param(
            {"id": "case-001", "prompt": "Q", "expected_output": "A", "assertions": [7]},
            id="non-string-assertion",
        ),
        pytest.param(
            {"id": "case-001", "prompt": "Q", "question": 7, "expected_output": "A"},
            id="invalid-effective-question-alias",
        ),
        pytest.param(
            {"id": "case-001", "prompt": "Q", "expected_output": "A", "ground_truth": []},
            id="invalid-effective-ground-truth-alias",
        ),
        pytest.param(
            {
                "id": "case-001",
                "prompt": "Q",
                "expected_output": "A",
                "assertions": ["Expected behavior"],
                "expected_behavior": "not-a-list",
            },
            id="invalid-effective-behavior-alias",
        ),
    ],
)
def test_scaffold_rejects_contract_invalid_existing_dataset_before_publish(
    tmp_path: Path,
    entry: dict[str, object],
) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    dataset = evals / "evals.json"
    dataset.write_text(json.dumps({"skill_name": "sample-skill", "evals": [entry]}), encoding="utf-8")
    before = dataset.read_bytes()

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code != 0
    assert dataset.read_bytes() == before
    assert not (evals / "harbor").exists()


def test_docs_limit_the_empty_expected_output_rejection_to_the_object_shape(tmp_path: Path) -> None:
    # Only the {"skill_name", "evals"} shape requires a reference; a flat dataset is
    # legacy, so an empty one is accepted and leaves accuracy and goal_accuracy N/A.
    docs = (Path(__file__).resolve().parents[1] / "docs" / "tier3-results.mdx").read_text(encoding="utf-8")
    normalized = " ".join(docs.split())
    assert 'reject an empty `expected_output` only in a `{"skill_name", "evals"}` dataset' in normalized
    assert (
        'A flat dataset (a JSON or YAML list, `{"cases": [...]}`, or any `evals.jsonl`) is legacy: there an empty '
        "or whitespace-only `expected_output` or `ground_truth` is accepted and makes `accuracy` and "
        "`goal_accuracy` N/A."
    ) in normalized

    entry = {"id": "case-001", "prompt": "Q", "expected_output": " "}
    for index, (name, content, accepted) in enumerate(
        (
            ("evals.json", json.dumps({"skill_name": "sample-skill", "evals": [entry]}), False),
            ("evals.yml", yaml.safe_dump({"skill_name": "sample-skill", "evals": [entry]}), False),
            ("evals.json", json.dumps([entry]), True),
            ("evals.json", json.dumps({"cases": [{**entry, "expected_output": ""}]}), True),
            ("evals.yml", yaml.safe_dump({"cases": [entry]}), True),
            ("evals.yaml", yaml.safe_dump([{"id": "case-001", "prompt": "Q", "ground_truth": ""}]), True),
            ("evals.jsonl", json.dumps(entry) + "\n", True),
            ("evals.json", json.dumps([{**entry, "ground_truth": 5}]), False),  # tier3 evaluate runs it
        )
    ):
        root = tmp_path / str(index)
        root.mkdir()
        skill = _skill(root)
        evals = skill / "evals"
        evals.mkdir()
        (evals / name).write_text(content, encoding="utf-8")

        # `tier3 PATH` checks the dataset in its own step before it evaluates anything.
        if accepted:
            workflow._prepare_dataset(skill, source_path=skill)
        else:
            with pytest.raises(ValueError, match=r"(expected_output|ground_truth) must be a non-empty string"):
                workflow._prepare_dataset(skill, source_path=skill)
        assert sorted(path.name for path in evals.iterdir()) == [name]

        result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--case-id", "case-001"])

        assert (result.exit_code == 0) is accepted, (name, content, result.output)
        assert (evals / "harbor").exists() is accepted


def test_changelog_limits_the_empty_expected_output_rejection_to_the_object_shape() -> None:
    # The entry is found by its opening words in any section, so a release that
    # moves Unreleased into a dated section keeps it valid. It must stay out of
    # 0.9.0 and older released sections.
    release, subsection, entry = changelog_entry(
        "- The Tier 3 live evaluation guide said that `skillevaluator tier3 ./my-skill`"
    )
    assert subsection == "### Documentation"
    assert newer_than_0_9_0(release), release
    assert 'They reject it only in a `{"skill_name", "evals"}` dataset.' in entry
    assert (
        'A flat dataset (a JSON or YAML list, `{"cases": [...]}`, or any `evals.jsonl`) is legacy: there an empty '
        "or whitespace-only `expected_output` or `ground_truth` is accepted and makes `accuracy` and "
        "`goal_accuracy` N/A."
    ) in entry


def test_force_late_config_failure_preserves_complete_old_scaffold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = _skill(tmp_path)
    assert (
        commands.init_harbor_task(
            skill, force=False, case_id="case-001", mode="custom_only", language="python", with_config=True
        )
        == 0
    )
    case_dir = skill / "evals" / "harbor" / "case-001"
    sentinel = case_dir / "old-sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")
    old_dataset = (skill / "evals" / "harbor" / "dataset.toml").read_bytes()
    old_config = (skill / "evals" / "config.yml").read_bytes()

    original_write_text = Path.write_text

    def fail_config(path: Path, data: str, *args: object, **kwargs: object) -> int:
        if path.name == "config.yml":
            raise OSError("injected late config failure")
        return original_write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_config)

    with pytest.raises(OSError, match="injected late config failure"):
        commands.init_harbor_task(
            skill, force=True, case_id="case-001", mode="default", language="shell", with_config=True
        )

    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert (skill / "evals" / "harbor" / "dataset.toml").read_bytes() == old_dataset
    assert (skill / "evals" / "config.yml").read_bytes() == old_config


def test_custom_grader_force_late_config_failure_preserves_old_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = _skill(tmp_path)
    assert (
        commands.init_custom_grader(
            skill,
            mode="custom_only",
            language="python",
            force=False,
            no_config=False,
        )
        == 0
    )
    evals = skill / "evals"
    old_grader = (evals / "grader.py").read_bytes()
    old_dataset = (evals / "evals.json").read_bytes()
    old_config = (evals / "config.yml").read_bytes()

    original_write_text = Path.write_text

    def fail_config(path: Path, data: str, *args: object, **kwargs: object) -> int:
        if path.name == "config.yml":
            raise OSError("injected late config failure")
        return original_write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_config)

    with pytest.raises(OSError, match="injected late config failure"):
        commands.init_custom_grader(
            skill,
            mode="default_plus_custom",
            language="shell",
            force=True,
            no_config=False,
        )

    assert (evals / "grader.py").read_bytes() == old_grader
    assert not (evals / "grader.sh").exists()
    assert (evals / "evals.json").read_bytes() == old_dataset
    assert (evals / "config.yml").read_bytes() == old_config


def test_scaffold_without_with_config_keeps_opt_in_default(tmp_path: Path) -> None:
    skill = _skill(tmp_path)

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code == 0, result.output
    assert not (skill / "evals" / "config.yml").exists()


def test_scaffold_preserves_existing_dataset_tasks(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    for case_id in ("case-001", "case-002"):
        result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--case-id", case_id])
        assert result.exit_code == 0, result.output

    dataset = tomllib.loads((skill / "evals" / "harbor" / "dataset.toml").read_text(encoding="utf-8"))
    assert [task["name"] for task in dataset["tasks"]] == ["nvidia/case-001", "nvidia/case-002"]
    payload = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    assert payload["evals"][0]["id"] == "case-001"


def test_force_success_removes_stale_case_files_transactionally(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    assert (
        commands.init_harbor_task(
            skill, force=False, case_id="case-001", mode="custom_only", language="python", with_config=False
        )
        == 0
    )
    sentinel = skill / "evals" / "harbor" / "case-001" / "stale.txt"
    sentinel.write_text("remove", encoding="utf-8")

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])  # without --force the case is kept

    assert result.exit_code == 1 and len(result.output.splitlines()) == 1, result.output
    assert result.stdout == ""  # the error goes to stderr
    assert result.output.startswith(f"Error: {sentinel.parent.resolve()} already exists. Re-run with --force")
    assert sentinel.read_text(encoding="utf-8") == "remove"

    assert (
        commands.init_harbor_task(
            skill, force=True, case_id="case-001", mode="custom_only", language="shell", with_config=False
        )
        == 0
    )

    assert not sentinel.exists()
    assert (skill / "evals" / "harbor" / "case-001" / "tests" / "grader.sh").is_file()


def test_existing_yaml_dataset_is_not_shadowed(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    existing = evals / "evals.yaml"
    existing.write_text(
        "skill_name: sample-skill\nevals:\n  - id: case-001\n    prompt: Q\n    expected_output: A\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code == 0, result.output
    assert existing.is_file()
    assert not (evals / "evals.json").exists()


def test_init_harbor_task_accepts_agentskills_assertion_placeholder(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    (evals / "evals.json").write_text(
        json.dumps(
            {
                "skill_name": "sample-skill",
                "evals": [
                    {
                        "id": "case-001",
                        "prompt": "Q",
                        "expected_output": "A",
                        "assertions": ["None"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code == 0, result.output


def test_init_harbor_task_accepts_yaml_block_scalar_assertion(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    (evals / "evals.yaml").write_text(
        "skill_name: sample-skill\n"
        "evals:\n"
        "  - id: case-001\n"
        "    prompt: Q\n"
        "    expected_output: A\n"
        "    assertions:\n"
        "      - |\n"
        "        None\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill)])

    assert result.exit_code == 0, result.output


def test_with_config_updates_existing_config_yaml_without_shadow_file(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    evals = skill / "evals"
    evals.mkdir()
    config = evals / "config.yaml"
    config.write_text(
        "schema_version: 1\nharbor:\n  n_attempts: 3\ngrading:\n  mode: default\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--with-config"])

    assert result.exit_code == 0, result.output
    parsed = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert parsed["harbor"]["task_source"] == "native_harbor"
    assert parsed["harbor"]["n_attempts"] == 3
    assert not (evals / "config.yml").exists()


def test_casefold_colliding_existing_case_is_rejected_without_mutation(tmp_path: Path) -> None:
    skill = _skill(tmp_path)
    assert (
        commands.init_harbor_task(
            skill, force=False, case_id="Case-001", mode="custom_only", language="python", with_config=False
        )
        == 0
    )
    sentinel = skill / "evals" / "harbor" / "Case-001" / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = CliRunner().invoke(cli, ["init-harbor-task", str(skill), "--case-id", "case-001"])

    assert result.exit_code != 0
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_native_dataset_writer_quotes_hostile_directory_names(tmp_path: Path) -> None:
    hostile = 'case"\n[[tasks]]\nname="injected'

    _write_dataset_toml(tmp_path, [hostile])

    parsed = tomllib.loads((tmp_path / "dataset.toml").read_text(encoding="utf-8"))
    assert parsed["tasks"] == [{"name": f"nvidia/{hostile}"}]


@pytest.mark.parametrize("value", ['quote"slash\\line\n', "emoji-😀", "\x7f"])
def test_toml_quote_round_trips_valid_strings(value: str) -> None:
    assert tomllib.loads(f"value = {toml_quote(value)}\n")["value"] == value


def test_toml_quote_rejects_lone_surrogates() -> None:
    with pytest.raises(ValueError, match="surrogate"):
        toml_quote("bad-\ud800")
