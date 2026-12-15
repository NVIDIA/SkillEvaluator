# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Watch mode reruns offline checks for the skill roots whose files changed."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator import watch as watch_module
from skillevaluator.cli import cli
from skillevaluator.models.result import ValidationResult
from skillevaluator.precommit import CHECKS, run_precommit
from skillevaluator.watch import watch_loop

_SKILL_MD = """\
---
name: {name}
description: A {name} skill used to test watch mode.
---

# {name}
"""


class _Capture:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, message: str, **_kwargs: object) -> None:
        self.lines.append(message)


def _write_skill(parent: Path, name: str) -> Path:
    skill = parent / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(_SKILL_MD.format(name=name), encoding="utf-8")
    return skill


def _append(path: Path, extra: str = "\nmore\n") -> None:
    path.write_text(path.read_text(encoding="utf-8") + extra, encoding="utf-8")


def _passing_check(calls: list[tuple[str, str]]):
    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        calls.append((check, root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    return run_check


def test_watch_reruns_only_the_changed_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    _write_skill(parent, "beta")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            _append(alpha / "SKILL.md")

    console = _Capture()
    code = watch_loop(
        [parent],
        interval=0.5,
        min_score=70,
        console=console,
        sleep=fake_sleep,
        max_cycles=2,
    )

    assert code == 0
    initial = [name for _check, name in calls[: len(CHECKS) * 2]]
    rerun = [name for _check, name in calls[len(CHECKS) * 2 :]]
    assert sorted(initial) == sorted(["alpha", "beta"] * len(CHECKS))
    assert rerun == ["alpha"] * len(CHECKS)
    assert [name for _check, name in calls].count("beta") == len(CHECKS)
    assert any(line.startswith("[") and line.endswith("UTC]") for line in console.lines)
    assert "PASS  alpha  quality" in console.lines
    assert "PASS  beta  schema" in console.lines
    assert console.lines.count("PASS  beta  schema") == 1


def test_a_busy_skill_does_not_hold_back_a_stable_edit_in_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    beta = _write_skill(parent, "beta")
    log = beta / "notes.txt"
    log.write_text("start\n", encoding="utf-8")
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            _append(alpha / "SKILL.md")
        # Beta keeps changing for four polls, then pauses.
        if phase["n"] <= 4:
            _append(log)

    code = watch_loop([parent], interval=0.2, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=6)

    assert code == 0
    rerun = runs[len(CHECKS) * 2 :]
    # Alpha reruns after its own quiet poll while beta is still changing
    # (polls 2-4); beta reruns on poll 5 once it pauses.
    alpha_polls = {poll for poll, name in rerun if name == "alpha"}
    beta_polls = {poll for poll, name in rerun if name == "beta"}
    assert alpha_polls and alpha_polls <= {2, 3, 4}
    assert beta_polls == {5}
    assert [name for _poll, name in rerun] == ["alpha"] * len(CHECKS) + ["beta"] * len(CHECKS)


def test_watch_ignores_excluded_dirs_symlinks_and_files_outside_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "skills"
    skill = _write_skill(parent, "alpha")
    readme = parent / "README.md"
    readme.write_text("notes\n", encoding="utf-8")
    git_file = skill / ".git" / "config"
    git_file.parent.mkdir()
    git_file.write_text("bare\n", encoding="utf-8")
    module = skill / "node_modules" / "pkg" / "index.js"
    module.parent.mkdir(parents=True)
    module.write_text("module\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    link = skill / "alias.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        # Keep touching the places the loop must ignore on every poll. A
        # wrongly counted edit keeps the snapshot unsettled, which would
        # block the rerun the SKILL.md edit has to produce.
        _append(readme)
        _append(git_file, "\nchanged\n")
        _append(module, "\nchanged\n")
        _append(outside, "\nchanged\n")
        if phase["n"] == 1:
            _append(skill / "SKILL.md")

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=3)

    assert code == 0
    # The initial run plus exactly one rerun for the SKILL.md edit: the
    # churn in the ignored places neither triggers nor delays a run.
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 2


def test_watch_ignores_virtualenvs_and_site_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "skills"
    skill = _write_skill(parent, "alpha")
    venv = parent / "venv"
    bundled = _write_skill(venv / "lib" / "python3.12" / "site-packages", "pkg")
    venv_cfg = venv / "pyvenv.cfg"
    venv_cfg.write_text("home = /usr/bin\n", encoding="utf-8")
    venv_skill = _write_skill(venv, "direct")
    site_pkg = _write_skill(parent / "site-packages", "other")
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        # Keep editing inside the pruned folders on every poll. Polls 1-2
        # touch only those folders (must trigger no rerun); poll 3 edits the
        # real skill while pruned folders keep churning (must still settle).
        _append(venv_cfg, "\nchanged\n")
        _append(bundled / "SKILL.md")
        _append(venv_skill / "SKILL.md")
        _append(site_pkg / "SKILL.md")
        if phase["n"] == 3:
            _append(skill / "SKILL.md")

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=5)

    assert code == 0
    assert runs == [(0, "alpha")] * len(CHECKS) + [(4, "alpha")] * len(CHECKS)


def test_scan_prunes_pyvenv_folders_and_explicit_site_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    # Virtualenv nested inside a real skill: no stamps, subfolders, or links recorded.
    inner_venv = alpha / "env"
    inner_venv_sub = _write_skill(inner_venv, "nested")
    (inner_venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (inner_venv / "SKILL.md").write_text(_SKILL_MD.format(name="env"), encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("x\n", encoding="utf-8")
    with contextlib.suppress(OSError):
        (inner_venv / "link.txt").symlink_to(outside)
    # A directory named pyvenv.cfg is not a regular file, so the folder is not pruned.
    not_a_venv = _write_skill(parent, "beta")
    (not_a_venv / "pyvenv.cfg").mkdir()
    # Top-level site-packages folder without pyvenv.cfg.
    site_packages = parent / "site-packages"
    _write_skill(site_packages, "other")

    scanned: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path="."):
        scanned.append(os.fsdecode(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    roots, groups = watch_module._scan([parent])

    assert roots == [alpha.resolve(), not_a_venv.resolve()]
    alpha_stamps = groups[alpha.resolve()]
    assert not any(path.startswith(str(inner_venv.resolve())) for path in alpha_stamps)
    assert str(inner_venv_sub.resolve()) not in scanned
    assert str(site_packages.resolve()) not in scanned

    # An explicitly named site-packages path is skipped, matching SCAN_EXCLUDED_DIRS.
    assert watch_module._scan([site_packages]) == ([], {})

    # A watch root that itself holds pyvenv.cfg is not pruned (only folders below it).
    root_with_cfg = _write_skill(tmp_path, "root-with-cfg")
    (root_with_cfg / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    root_roots, _groups = watch_module._scan([root_with_cfg])
    assert root_roots == [root_with_cfg.resolve()]


def test_edit_during_a_run_is_checked_on_the_next_quiet_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    calls: list[tuple[str, str]] = []
    edited = {"done": False}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        calls.append((check, root.name))
        # The first rerun (after the initial pass over the one skill) sees another save.
        if not edited["done"] and len(calls) == len(CHECKS) + 1:
            edited["done"] = True
            _append(alpha / "SKILL.md", "\nduring\n")
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            _append(alpha / "SKILL.md")

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=3)

    assert code == 0
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 3


def test_creating_or_removing_an_empty_folder_reruns_the_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The quality validator treats a skill with an ``assets/`` folder as
    # resource-based even when the folder is empty, so its presence is a change.
    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    _write_skill(parent, "beta")
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            (alpha / "assets").mkdir()
        elif phase["n"] == 3:
            (alpha / "assets").rmdir()

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=5)

    assert code == 0
    rerun = runs[len(CHECKS) * 2 :]
    assert rerun == [(2, "alpha")] * len(CHECKS) + [(4, "alpha")] * len(CHECKS)


def test_adding_retargeting_or_removing_a_link_reruns_the_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The quality check follows a linked ``scripts/`` folder, so a link that
    # appears, points elsewhere, or goes away can change its verdict. Edits
    # behind the link are not watched, since the link is never followed.
    parent = tmp_path / "skills"
    alpha = _write_skill(parent, "alpha")
    _write_skill(parent, "beta")
    shared = tmp_path / "shared"
    first = shared / "scripts"
    second = shared / "other"
    for target in (first, second):
        target.mkdir(parents=True)
        (target / "run.py").write_text("print('hi')\n", encoding="utf-8")
    link = alpha / "scripts"
    try:
        (tmp_path / "probe").symlink_to(first, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        # Churn behind the link on every poll must not start or delay a run.
        _append(first / "run.py", "\n# changed\n")
        if phase["n"] == 1:
            link.symlink_to(first, target_is_directory=True)
        elif phase["n"] == 3:
            link.unlink()
            link.symlink_to(second, target_is_directory=True)
        elif phase["n"] == 5:
            link.unlink()

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=7)

    assert code == 0
    rerun = runs[len(CHECKS) * 2 :]
    assert rerun == [(2, "alpha")] * len(CHECKS) + [(4, "alpha")] * len(CHECKS) + [(6, "alpha")] * len(CHECKS)


def test_a_link_inside_a_skill_is_stamped_with_its_target_without_following_it(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path / "skills", "alpha")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "run.py").write_text("print('hi')\n", encoding="utf-8")
    try:
        (skill / "scripts").symlink_to(shared, target_is_directory=True)
        (skill / "notes.md").symlink_to(shared / "run.py")
    except OSError:
        pytest.skip("symlinks are unavailable")

    roots, groups = watch_module._scan([tmp_path / "skills"])

    root = skill.resolve()
    assert roots == [root]
    assert groups[root][str(root / "scripts")] == "link:" + str(shared)
    assert groups[root][str(root / "notes.md")] == "link:" + str(shared / "run.py")
    assert str(root / "scripts" / "run.py") not in groups[root]


def test_folder_visited_before_the_first_file_of_its_skill_is_stamped(tmp_path: Path) -> None:
    # With a linked manifest the skill folder holds no regular file, so the
    # root is first reported from ``scripts/run.py``; ``assets/`` sorts before
    # it and must still be stamped.
    skill = tmp_path / "skills" / "alpha"
    (skill / "scripts").mkdir(parents=True)
    (skill / "scripts" / "run.py").write_text("print('hi')\n", encoding="utf-8")
    (skill / "assets").mkdir()
    manifest = tmp_path / "SKILL.md"
    manifest.write_text(_SKILL_MD.format(name="alpha"), encoding="utf-8")
    try:
        (skill / "SKILL.md").symlink_to(manifest)
    except OSError:
        pytest.skip("symlinks are unavailable")

    roots, groups = watch_module._scan([tmp_path / "skills"])

    root = skill.resolve()
    assert roots == [root]
    assert groups[root][str(root / "assets")] == watch_module.FOLDER_STAMP
    assert groups[root][str(root)] == watch_module.FOLDER_STAMP


def test_watch_loop_stops_after_max_cycles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill = _write_skill(tmp_path, "alpha")
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check([]))
    sleeps: list[float] = []

    code = watch_loop(
        [skill],
        interval=0.5,
        min_score=70,
        console=_Capture(),
        sleep=sleeps.append,
        max_cycles=3,
    )

    assert code == 0
    assert sleeps == [0.5, 0.5, 0.5]


def test_ctrl_c_exits_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_skill(tmp_path, "alpha")
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check([]))

    def interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    assert watch_loop([tmp_path], interval=0.5, min_score=70, console=_Capture(), sleep=interrupt, max_cycles=5) == 0


def test_ctrl_c_during_path_resolution_exits_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    console = _Capture()

    def interrupt(_paths: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(watch_module, "resolve_watch_paths", interrupt)

    assert watch_loop([tmp_path], interval=0.5, min_score=70, console=console, sleep=lambda _s: None, max_cycles=1) == 0
    assert console.lines == []


def test_missing_path_is_a_startup_error(tmp_path: Path) -> None:
    console = _Capture()
    missing = tmp_path / "missing"
    slept = {"called": False}

    def fake_sleep(_seconds: float) -> None:
        slept["called"] = True

    code = watch_loop([missing], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=1)

    assert code == 1
    assert slept["called"] is False
    assert console.lines == [f"watch: path not found: {missing}"]


def test_failing_checks_do_not_fail_the_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_skill(tmp_path, "alpha")

    def fail(check: str, root: Path, *, min_score: int, quality_config: Path | None = None) -> list[ValidationResult]:
        return [ValidationResult(validator_name=check, passed=False, errors=["broken skill"])]

    monkeypatch.setattr("skillevaluator.precommit.run_check", fail)
    console = _Capture()

    code = watch_loop([tmp_path], interval=0.5, min_score=80, console=console, max_cycles=0)

    assert code == 0
    assert "FAIL  alpha  schema  broken skill" in console.lines


def test_watch_help_is_grouped_with_offline_checks() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert result.exit_code == 0
    tier1 = result.output.split("Tier 1 · Static and security:", 1)[1].split("Tier 2 · Deduplication:", 1)[0]
    assert "\n  watch" in tier1 or "\nwatch " in tier1 or " watch " in tier1
    assert any(line.split() and line.split()[0] == "watch" for line in tier1.splitlines())

    command_help = CliRunner().invoke(cli, ["watch", "-h"])
    assert command_help.exit_code == 0
    assert "--interval" in command_help.output
    assert "--min-score" in command_help.output
    assert "0.5" in command_help.output


def test_watch_loop_passes_the_quality_config_to_every_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    config = tmp_path / "quality.yaml"
    config.write_text("expected_headers: []\n", encoding="utf-8")
    seen: list[tuple[str, int, Path | None]] = []

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        seen.append((check, min_score, quality_config))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)
    polls = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        polls["n"] += 1
        if polls["n"] == 1:
            _append(alpha / "SKILL.md")

    code = watch_loop(
        [alpha], interval=0.5, min_score=80, quality_config=config, console=_Capture(), sleep=fake_sleep, max_cycles=3
    )

    assert code == 0
    # The initial pass and at least one rerun both see the config, as the pre-commit hook does.
    assert len(seen) == len(CHECKS) * 2
    assert {(min_score, quality_config) for _check, min_score, quality_config in seen} == {(80, config)}


def test_watch_command_forwards_options_and_rejects_a_bad_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_loop(paths, *, interval, min_score, quality_config=None, console, sleep=None, max_cycles=None):
        captured["paths"] = tuple(paths)
        captured["interval"] = interval
        captured["min_score"] = min_score
        captured["quality_config"] = quality_config
        captured["max_cycles"] = max_cycles
        return 0

    monkeypatch.setattr("skillevaluator.watch.watch_loop", fake_loop)
    result = CliRunner().invoke(cli, ["watch", str(tmp_path), "--interval", "1.25", "--min-score", "80"])

    assert result.exit_code == 0, result.output
    assert captured == {
        "paths": (tmp_path,),
        "interval": 1.25,
        "min_score": 80,
        "quality_config": None,
        "max_cycles": None,
    }

    config = tmp_path / "quality.yaml"
    config.write_text("expected_headers: []\n", encoding="utf-8")
    with_config = CliRunner().invoke(cli, ["watch", str(tmp_path), "--quality-config", str(config)])
    assert with_config.exit_code == 0, with_config.output
    assert captured["quality_config"] == config
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("expected_headers: [\n", encoding="utf-8")
    assert CliRunner().invoke(cli, ["watch", str(tmp_path), "--quality-config", str(bad_config)]).exit_code == 2

    missing = CliRunner().invoke(cli, ["watch", str(tmp_path / "missing")])
    assert missing.exit_code == 2
    rejected = CliRunner().invoke(cli, ["watch", str(tmp_path), "--interval", "-1", "--min-score", "101"])
    assert rejected.exit_code == 2
    # Zero would remove the debounce delay entirely, so the interval minimum is exclusive.
    zero_interval = CliRunner().invoke(cli, ["watch", str(tmp_path), "--interval", "0"])
    assert zero_interval.exit_code == 2
    # A huge interval would overflow time.sleep() after the first scan, so Click rejects it up front.
    huge_interval = CliRunner().invoke(cli, ["watch", str(tmp_path), "--interval", "1e20"])
    assert huge_interval.exit_code == 2
    at_max = CliRunner().invoke(cli, ["watch", str(tmp_path), "--interval", "3600"])
    assert at_max.exit_code == 0, at_max.output
    assert captured["interval"] == 3600.0


def test_symlinked_folder_argument_is_watched_at_its_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path / "real", "alpha")
    link = tmp_path / "harness" / "alpha"
    link.parent.mkdir()
    try:
        link.symlink_to(alpha, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    initial, rerun = _rerun_after(link, lambda: _append(alpha / "SKILL.md"), monkeypatch)

    assert initial == ["alpha"] * len(CHECKS)
    assert rerun == ["alpha"] * len(CHECKS)


def test_symlinked_file_argument_watches_the_skill_that_holds_the_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    shared = tmp_path / "shared" / "notes.md"
    shared.parent.mkdir()
    shared.write_text("notes\n", encoding="utf-8")
    link = alpha / "notes.md"
    try:
        link.symlink_to(shared)
    except OSError:
        pytest.skip("symlinks are unavailable")

    initial, rerun = _rerun_after(link, lambda: _append(alpha / "SKILL.md"), monkeypatch)

    assert initial == ["alpha"] * len(CHECKS)
    assert rerun == ["alpha"] * len(CHECKS)


def test_watch_command_rejects_a_symlinked_file_outside_every_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    link = tmp_path / "outside" / "manifest.md"
    link.parent.mkdir()
    try:
        link.symlink_to(alpha / "SKILL.md")
    except OSError:
        pytest.skip("symlinks are unavailable")

    def fake_loop(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("the loop must not start")

    monkeypatch.setattr("skillevaluator.watch.watch_loop", fake_loop)
    result = CliRunner().invoke(cli, ["watch", str(link)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert f"not inside a skill: {link}" in result.stderr


def test_file_outside_every_skill_is_a_startup_error(tmp_path: Path) -> None:
    console = _Capture()
    notes = tmp_path / "notes.txt"
    notes.write_text("notes\n", encoding="utf-8")
    slept = {"called": False}

    def fake_sleep(_seconds: float) -> None:
        slept["called"] = True

    code = watch_loop([notes], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=1)

    assert code == 1
    assert slept["called"] is False
    assert console.lines == [f"watch: not inside a skill: {notes}"]


def test_watch_command_rejects_a_file_outside_every_skill_as_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("notes\n", encoding="utf-8")

    def fake_loop(*_args: object, **_kwargs: object) -> int:
        raise AssertionError("the loop must not start")

    monkeypatch.setattr("skillevaluator.watch.watch_loop", fake_loop)
    result = CliRunner().invoke(cli, ["watch", str(notes)])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Invalid value for '[PATHS]...'" in result.stderr
    assert f"not inside a skill: {notes}" in result.stderr

    missing = CliRunner().invoke(cli, ["watch", str(tmp_path / "missing")])
    assert missing.exit_code == 2
    assert missing.stdout == ""
    assert "'[PATHS]...'" in missing.stderr


def _rerun_after(watch: Path, edit, monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[str]]:
    """Watch *watch*, run *edit* on the first poll, and split check calls into initial and rerun names."""
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0, "initial": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            phase["initial"] = len(calls)
            edit()

    code = watch_loop([watch], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=3)

    assert code == 0
    names = [name for _check, name in calls]
    return names[: phase["initial"]], names[phase["initial"] :]


def test_an_added_or_removed_file_reruns_only_its_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "skills"
    _write_skill(parent, "alpha")
    beta = _write_skill(parent, "beta")
    notes = beta / "notes.md"

    initial, rerun = _rerun_after(parent, lambda: notes.write_text("note\n", encoding="utf-8"), monkeypatch)

    assert sorted(initial) == sorted(["alpha", "beta"] * len(CHECKS))
    assert rerun == ["beta"] * len(CHECKS)

    _initial, rerun = _rerun_after(parent, notes.unlink, monkeypatch)

    assert rerun == ["beta"] * len(CHECKS)


def test_a_replaced_symlink_does_not_rerun_its_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill = _write_skill(tmp_path, "alpha")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    link = skill / "alias.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")

    def replace_link() -> None:
        link.unlink()
        link.symlink_to(outside)
        _append(outside, "\nchanged\n")

    _initial, rerun = _rerun_after(skill, replace_link, monkeypatch)

    assert rerun == []


def test_file_target_keeps_watching_its_skill_after_the_file_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    script = alpha / "run.py"
    script.write_text("print('hi')\n", encoding="utf-8")

    def remove_then_edit() -> None:
        script.unlink()
        _append(alpha / "SKILL.md")

    initial, rerun = _rerun_after(script, remove_then_edit, monkeypatch)

    assert initial == ["alpha"] * len(CHECKS)
    assert rerun == ["alpha"] * len(CHECKS)


def test_file_target_under_an_excluded_ancestor_is_watched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skills = tmp_path / "results" / "project" / "skills"
    alpha = _write_skill(skills, "alpha")

    initial, rerun = _rerun_after(alpha / "SKILL.md", lambda: _append(alpha / "SKILL.md"), monkeypatch)

    assert initial == ["alpha"] * len(CHECKS)
    assert rerun == ["alpha"] * len(CHECKS)


def test_file_target_skips_an_eval_fixture_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    fixture = _write_skill(alpha / "evals", "fixture")

    initial, _rerun = _rerun_after(fixture / "SKILL.md", lambda: None, monkeypatch)

    assert initial == ["alpha"] * len(CHECKS)


def test_file_target_reruns_the_nested_skill_and_its_enclosing_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = _write_skill(tmp_path, "outer")
    inner = _write_skill(outer, "inner")

    initial, rerun = _rerun_after(outer / "SKILL.md", lambda: _append(inner / "SKILL.md"), monkeypatch)

    assert sorted(initial) == sorted(["outer", "inner"] * len(CHECKS))
    assert rerun == ["outer"] * len(CHECKS) + ["inner"] * len(CHECKS)


def test_new_file_in_a_nested_skill_rechecks_the_enclosing_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The quality validator of ``outer`` reads files under ``outer/helpers`` too,
    # so a file added there can change the verdict of both skills.
    outer = _write_skill(tmp_path, "outer")
    helpers = _write_skill(outer, "helpers")
    _write_skill(tmp_path, "sibling")

    initial, rerun = _rerun_after(
        tmp_path, lambda: (helpers / "__init__.py").write_text("", encoding="utf-8"), monkeypatch
    )

    assert sorted(initial) == sorted(["outer", "helpers", "sibling"] * len(CHECKS))
    assert rerun == ["outer"] * len(CHECKS) + ["helpers"] * len(CHECKS)


def test_nested_edit_rechecks_an_enclosing_skill_whose_own_change_reverts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A temporary file in ``outer`` keeps it settling while a lasting file
    # lands in ``outer/helpers``. Removing the temporary file returns the
    # outer files to their baseline, but the helpers file still changes
    # the outer verdict, so ``outer`` must rerun once it is quiet.
    outer = _write_skill(tmp_path, "outer")
    helpers = _write_skill(outer, "helpers")
    scratch = outer / "scratch.tmp"
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            (helpers / "__init__.py").write_text("", encoding="utf-8")
        if phase["n"] <= 3:
            scratch.write_text("x" * phase["n"], encoding="utf-8")
        if phase["n"] == 4:
            scratch.unlink()

    code = watch_loop([tmp_path], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=8)

    assert code == 0
    rerun = runs[len(CHECKS) * 2 :]
    helpers_polls = {poll for poll, name in rerun if name == "helpers"}
    outer_polls = {poll for poll, name in rerun if name == "outer"}
    assert helpers_polls == {2}
    # Outer reruns once, after the poll that saw it back at baseline.
    assert outer_polls == {5}
    assert [name for _poll, name in rerun].count("outer") == len(CHECKS)


def test_watch_output_matches_precommit_unwrapped_on_narrow_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = _write_skill(tmp_path, "alpha")
    long_error = "validation failed for [red]frontmatter[/red] :warning: " + "x" * 90 + " with trailing detail"

    def fail(check: str, root: Path, *, min_score: int, quality_config: Path | None = None) -> list[ValidationResult]:
        if check == "schema":
            return [ValidationResult(validator_name=check, passed=False, errors=[long_error])]
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", fail)
    _code, expected_lines = run_precommit("schema", [skill], cwd=skill, min_score=70)
    assert len(expected_lines) == 1

    buf = io.StringIO()
    narrow = Console(file=buf, width=30, force_terminal=False, color_system=None)
    code = watch_loop([skill], interval=0.5, min_score=70, console=narrow, max_cycles=0)

    assert code == 0
    assert expected_lines[0] in buf.getvalue().splitlines()


def test_watch_strips_terminal_control_sequences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        skill = _write_skill(tmp_path, "g\x1b[2Jone")
    except OSError:
        skill = _write_skill(tmp_path, "gone")

    def dirty(check: str, root: Path, *, min_score: int, quality_config: Path | None = None) -> list[ValidationResult]:
        if check == "lint-scripts":
            return [ValidationResult(validator_name=check, passed=False, errors=["scripts/x\x1b[2Ky.py: syntax error"])]
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", dirty)
    buf = io.StringIO()
    console = Console(file=buf, width=200, force_terminal=True, color_system=None)
    code = watch_loop([skill], interval=0.5, min_score=70, console=console, max_cycles=0)

    output = buf.getvalue()
    assert code == 0
    assert "\x1b" not in output
    assert "scripts/xy.py: syntax error" in output
    assert "gone" in output


def _gone(root: Path) -> str:
    return f"gone  {root.name}  (no SKILL.md under {root.resolve()})"


def test_a_skill_that_loses_its_manifest_is_reported_gone_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    manifest = (alpha / "SKILL.md").read_text(encoding="utf-8")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            (alpha / "SKILL.md").unlink()
        if phase["n"] == 4:
            (alpha / "SKILL.md").write_text(manifest, encoding="utf-8")

    console = _Capture()
    code = watch_loop([alpha], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=6)

    assert code == 0
    assert console.lines.count(_gone(alpha)) == 1
    gone_at = console.lines.index(_gone(alpha))
    assert console.lines[gone_at - 1].endswith("UTC]")
    # Restoring the manifest brings the skill back and checks it again.
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 2
    assert "PASS  alpha  schema" in console.lines[gone_at + 1 :]


def test_a_renamed_skill_folder_is_reported_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check([]))

    def rename(_seconds: float) -> None:
        if alpha.exists():
            alpha.rename(tmp_path / "renamed")

    console = _Capture()
    code = watch_loop([alpha], interval=0.5, min_score=70, console=console, sleep=rename, max_cycles=3)

    assert code == 0
    assert console.lines.count(_gone(alpha)) == 1


def test_a_skill_that_vanishes_before_its_checks_is_reported_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    monkeypatch.setattr("skillevaluator.watch.run_precommit", lambda *_args, **_kwargs: (0, []))

    console = _Capture()
    code = watch_loop([alpha], interval=0.5, min_score=70, console=console, max_cycles=0)

    assert code == 0
    assert console.lines[1:] == [_gone(alpha)]


def test_a_skill_whose_checks_print_nothing_is_reported_gone_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A skill folder named ``skill.md`` keeps its manifest, but its checks
    # print nothing for the folder path, so each run reports it gone. With
    # the manifest still there, the gone line owes no recheck: a second gone
    # line on every other poll would repeat for as long as watch runs.
    skill = _write_skill(tmp_path, "skill.md")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))

    console = _Capture()
    code = watch_loop([skill], interval=0.5, min_score=70, console=console, sleep=lambda _s: None, max_cycles=6)

    assert code == 0
    assert calls == []
    assert console.lines == [console.lines[0], _gone(skill)]


def test_an_idle_poll_lists_each_folder_once_and_stats_no_file_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    skills = tmp_path / "skills"
    for index in range(4):
        skill = _write_skill(skills, f"skill{index}")
        scripts = skill / "scripts"
        scripts.mkdir()
        for number in range(5):
            (scripts / f"tool{number}.py").write_text("print('hi')\n", encoding="utf-8")
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check([]))
    inside = str(skills.resolve())
    listings: dict[str, int] = {}
    stats: list[str] = []
    real = {name: getattr(os, name) for name in ("scandir", "listdir", "stat", "lstat")}

    def counting(name: str):
        def wrapper(path=".", *args, **kwargs):
            spelled = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
            if spelled == inside or spelled.startswith(inside + os.sep):
                if name in ("scandir", "listdir"):
                    listings[spelled] = listings.get(spelled, 0) + 1
                else:
                    stats.append(spelled)
            return real[name](path, *args, **kwargs)

        return wrapper

    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            for name in real:
                monkeypatch.setattr(os, name, counting(name))
        else:
            for name, func in real.items():
                monkeypatch.setattr(os, name, func)

    code = watch_loop([skills], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=2)

    assert code == 0
    folders = {str(path) for path in skills.resolve().rglob("*") if path.is_dir()} | {inside}
    assert listings == dict.fromkeys(folders, 1)
    # Only the watched folder itself is checked by path (link check, resolve).
    assert [path for path in stats if path != inside] == []


def test_a_skill_created_on_the_first_poll_is_checked_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path / "skills"
    _write_skill(parent, "alpha")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            _write_skill(parent, "beta")

    code = watch_loop([parent], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=3)

    assert code == 0
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) + ["beta"] * len(CHECKS)


def test_a_subfolder_that_gains_a_manifest_regroups_its_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    inner = alpha / "inner"
    inner.mkdir()
    (inner / "notes.md").write_text("notes\n", encoding="utf-8")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            (inner / "SKILL.md").write_text(_SKILL_MD.format(name="inner"), encoding="utf-8")
        if phase["n"] == 2:
            _append(inner / "notes.md")

    code = watch_loop([alpha], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=4)

    assert code == 0
    # notes.md now belongs to inner, so alpha's own files are unchanged and alpha
    # waits for inner to settle, then reruns once as its enclosing skill.
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 2 + ["inner"] * len(CHECKS)


def test_an_edit_during_the_initial_run_is_checked_on_the_first_quiet_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    calls: list[tuple[str, str]] = []

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        calls.append((check, root.name))
        if len(calls) == 1:
            _append(alpha / "SKILL.md", "\nduring\n")
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    code = watch_loop([alpha], interval=0.5, min_score=70, console=_Capture(), sleep=lambda _s: None, max_cycles=1)

    assert code == 0
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 2


def test_a_folder_with_no_skills_prints_no_skills_found(tmp_path: Path) -> None:
    console = _Capture()
    code = watch_loop([tmp_path], interval=0.5, min_score=70, console=console, max_cycles=0)

    assert code == 0
    assert console.lines[1:] == ["no skills found"]


def test_a_manifest_renamed_away_and_back_unchanged_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    manifest = alpha / "SKILL.md"
    away = alpha / "SKILL.md.away"
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            manifest.rename(away)
        if phase["n"] == 2:
            # A rename keeps the mtime and size the initial run recorded.
            away.rename(manifest)

    console = _Capture()
    code = watch_loop([alpha], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=4)

    assert code == 0
    assert console.lines.count(_gone(alpha)) == 1
    # The skill came back after a gone line, so it is checked again even
    # though its files match what the initial run saw.
    assert [name for _check, name in calls] == ["alpha"] * len(CHECKS) * 2


def test_a_skill_restored_with_its_pending_edit_still_waits_a_quiet_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha = _write_skill(tmp_path, "alpha")
    manifest = alpha / "SKILL.md"
    away = alpha / "SKILL.md.away"
    notes = alpha / "notes.md"
    notes.write_text("notes\n", encoding="utf-8")
    runs: list[tuple[int, str]] = []
    phase = {"n": 0}

    def run_check(
        check: str, root: Path, *, min_score: int, quality_config: Path | None = None
    ) -> list[ValidationResult]:
        runs.append((phase["n"], root.name))
        return [ValidationResult(validator_name=check, passed=True)]

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            _append(notes)
        if phase["n"] == 2:
            manifest.rename(away)
        if phase["n"] == 3:
            away.rename(manifest)

    code = watch_loop([alpha], interval=0.5, min_score=70, console=_Capture(), sleep=fake_sleep, max_cycles=4)

    assert code == 0
    # The edit from poll 1 was still pending when the skill went away. On
    # poll 3 the skill is back with the same files, which is a new change to
    # debounce, not the old pending edit settling: it reruns on poll 4.
    assert runs == [(0, "alpha")] * len(CHECKS) + [(4, "alpha")] * len(CHECKS)


def test_a_nested_manifest_moved_out_and_back_unchanged_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # While the nested manifest is away, the nested files fall under the
    # enclosing skill, whose baseline still holds their original stamps. The
    # restored skill matches that baseline, yet it printed a gone line, so it
    # must be checked again.
    outer = _write_skill(tmp_path, "outer")
    inner = _write_skill(outer, "inner")
    manifest = inner / "SKILL.md"
    away = tmp_path.parent / f"{tmp_path.name}-inner-SKILL.md"
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            manifest.rename(away)
        if phase["n"] == 2:
            away.rename(manifest)

    console = _Capture()
    code = watch_loop([outer], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=4)

    assert code == 0
    assert console.lines.count(_gone(inner)) == 1
    gone_at = console.lines.index(_gone(inner))
    assert "PASS  inner  schema" in console.lines[gone_at + 1 :]


def test_a_manifest_moved_away_during_a_check_and_restored_unchanged_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The second skill's manifest leaves while the first skill is checked, so
    # the run prints a gone line for it. It is back with its old stamps before
    # the next poll, so the skill is still discovered and matches its
    # baseline, yet it must be checked again.
    parent = tmp_path / "skills"
    _write_skill(parent, "alpha")
    beta = _write_skill(parent, "beta")
    manifest = beta / "SKILL.md"
    away = tmp_path / "beta-SKILL.md"
    calls: list[tuple[str, str]] = []
    passing = _passing_check(calls)

    def run_check(check: str, root: Path, **kwargs: object) -> list[ValidationResult]:
        if root.name == "alpha" and manifest.exists() and not calls:
            manifest.rename(away)
        return passing(check, root, **kwargs)

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)
    phase = {"n": 0}

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if phase["n"] == 1:
            away.rename(manifest)

    console = _Capture()
    code = watch_loop([parent], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=4)

    assert code == 0
    assert console.lines.count(_gone(beta)) == 1
    gone_at = console.lines.index(_gone(beta))
    assert "PASS  beta  schema" in console.lines[gone_at + 1 :]


@pytest.mark.parametrize("during_rerun", [False, True], ids=["initial-run", "rerun"])
def test_a_manifest_restored_unchanged_while_a_later_skill_is_checked_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_rerun: bool
) -> None:
    # Beta's manifest leaves while alpha is checked and is back, with its old
    # stamps, while gamma is still being checked. At the end of the run beta
    # has its manifest again, yet it printed a gone line, so it owes one
    # check. With *during_rerun* this happens in a rerun after an edit to all
    # three skills instead of in the initial run.
    parent = tmp_path / "skills"
    skills = [_write_skill(parent, name) for name in ("alpha", "beta", "gamma")]
    beta = skills[1]
    manifest = beta / "SKILL.md"
    away = tmp_path / "beta-SKILL.md"
    calls: list[tuple[str, str]] = []
    passing = _passing_check(calls)
    phase = {"n": 0, "moved": False}
    target_phase = 2 if during_rerun else 0

    def run_check(check: str, root: Path, **kwargs: object) -> list[ValidationResult]:
        if phase["n"] == target_phase:
            if root.name == "alpha" and not phase["moved"]:
                manifest.rename(away)
                phase["moved"] = True
            elif root.name == "gamma" and away.exists():
                away.rename(manifest)
        return passing(check, root, **kwargs)

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if during_rerun and phase["n"] == 1:
            for skill in skills:
                _append(skill / "SKILL.md")

    console = _Capture()
    code = watch_loop([parent], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=6)

    assert code == 0
    assert phase["moved"]
    assert console.lines.count(_gone(beta)) == 1
    gone_at = console.lines.index(_gone(beta))
    assert console.lines[gone_at + 1 :].count("PASS  beta  schema") == 1


def test_a_manifest_restored_unchanged_right_after_its_last_check_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Beta's manifest is missing for all three of its checks, then comes back
    # unchanged right after its last check returns (before the post-check
    # manifest test). The run prints a gone line, and the pre-check test
    # records that the manifest was missing so beta still owes one full pass.
    parent = tmp_path / "skills"
    _write_skill(parent, "alpha")
    beta = _write_skill(parent, "beta")
    beta_root = beta.resolve()
    manifest = beta / "SKILL.md"
    away = tmp_path / "beta-SKILL.md"
    calls: list[tuple[str, str]] = []
    passing = _passing_check(calls)

    def run_check(check: str, root: Path, **kwargs: object) -> list[ValidationResult]:
        if root.name == "alpha" and manifest.exists() and not calls:
            manifest.rename(away)
        return passing(check, root, **kwargs)

    real_run_precommit = watch_module.run_precommit

    def restoring_run_precommit(check: str, paths, **kwargs):
        result = real_run_precommit(check, paths, **kwargs)
        if paths == [beta_root] and check == CHECKS[-1] and away.exists():
            away.rename(manifest)
        return result

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)
    monkeypatch.setattr(watch_module, "run_precommit", restoring_run_precommit)

    console = _Capture()
    code = watch_loop([parent], interval=0.5, min_score=70, console=console, sleep=lambda _s: None, max_cycles=6)

    assert code == 0
    assert not away.exists()
    assert console.lines.count(_gone(beta)) == 1
    gone_at = console.lines.index(_gone(beta))
    assert console.lines[gone_at + 1 :].count("PASS  beta  quality") == 1
    assert console.lines[gone_at + 1 :].count("PASS  beta  schema") == 1
    assert [check for check, name in calls if name == "beta"] == list(CHECKS)


@pytest.mark.parametrize("during_rerun", [False, True], ids=["initial-run", "rerun"])
def test_a_manifest_restored_between_checks_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, during_rerun: bool
) -> None:
    # Beta's manifest is missing for its first check (quality) and returns
    # unchanged before its second check, so only schema and lint-scripts print.
    # Beta stays checked, owes one full pass, and then settles without looping.
    parent = tmp_path / "skills"
    skills = [_write_skill(parent, name) for name in ("alpha", "beta")]
    beta = skills[1]
    beta_root = beta.resolve()
    manifest = beta / "SKILL.md"
    away = tmp_path / "beta-SKILL.md"
    calls: list[tuple[str, str]] = []
    passing = _passing_check(calls)
    phase = {"n": 0, "moved": False}
    target_phase = 2 if during_rerun else 0

    def run_check(check: str, root: Path, **kwargs: object) -> list[ValidationResult]:
        if phase["n"] == target_phase and root.name == "alpha" and not phase["moved"]:
            manifest.rename(away)
            phase["moved"] = True
        return passing(check, root, **kwargs)

    real_run_precommit = watch_module.run_precommit

    def restoring_run_precommit(check: str, paths, **kwargs):
        result = real_run_precommit(check, paths, **kwargs)
        if paths == [beta_root] and check == CHECKS[0] and away.exists():
            away.rename(manifest)
        return result

    monkeypatch.setattr("skillevaluator.precommit.run_check", run_check)
    monkeypatch.setattr(watch_module, "run_precommit", restoring_run_precommit)

    def fake_sleep(_seconds: float) -> None:
        phase["n"] += 1
        if during_rerun and phase["n"] == 1:
            for skill in skills:
                _append(skill / "SKILL.md")

    console = _Capture()
    code = watch_loop([parent], interval=0.5, min_score=70, console=console, sleep=fake_sleep, max_cycles=8)

    assert code == 0
    assert phase["moved"]
    assert not away.exists()
    assert _gone(beta) not in console.lines
    expected_beta = ([*CHECKS] if during_rerun else []) + [*CHECKS[1:], *CHECKS]
    assert [check for check, name in calls if name == "beta"] == expected_beta
    schema_indices = [i for i, line in enumerate(console.lines) if line == "PASS  beta  schema"]
    partial_schema_at = schema_indices[1 if during_rerun else 0]
    assert console.lines[partial_schema_at + 1 :].count("PASS  beta  quality") == 1
    assert console.lines[partial_schema_at + 1 :].count("PASS  beta  schema") == 1


def test_an_idle_poll_does_no_membership_scan_over_the_skill_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(20):
        _write_skill(tmp_path, f"skill{index:02d}")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr("skillevaluator.precommit.run_check", _passing_check(calls))
    lookups = {"n": 0}

    class _CountingRoots(list):
        def __contains__(self, item: object) -> bool:
            lookups["n"] += 1
            return super().__contains__(item)

    real_scan = watch_module._scan

    def counting_scan(paths):
        roots, groups = real_scan(paths)
        return _CountingRoots(roots), groups

    monkeypatch.setattr(watch_module, "_scan", counting_scan)
    console = _Capture()
    code = watch_loop([tmp_path], interval=0.5, min_score=70, console=console, sleep=lambda _s: None, max_cycles=5)

    assert code == 0
    assert len(calls) == 20 * len(CHECKS)
    # Unchanged skills skip the rediscovery bookkeeping, so an idle poll
    # never scans the skill list once per skill.
    assert lookups["n"] == 0
