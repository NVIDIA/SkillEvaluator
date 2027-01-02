# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in pytest items for the offline skill checks.

Pytest loads this module through the ``pytest11`` entry point. It is the only
SkillEvaluator module that imports pytest. Collection is unchanged unless
``--skillevaluator`` is passed or ``skillevaluator_paths`` is set. A run that
names test paths or node ids only adds skill items when the flag is passed.
``--skillevaluator-harness`` (or ``skillevaluator_harness``) then adds one
``skill::<name>::harness`` item per collected skill.

The checks need pytest 7.2 or newer. On an older pytest the module still
loads, so ordinary runs are unaffected, and enabling the checks is a usage
error that names the minimum.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from skillevaluator.testing import SkippedSkill

_NODE_PREFIX = "skill"
_MIN_PYTEST = (7, 2)


def _pytest_version(version: str) -> tuple[int, int]:
    """Major and minor release, so "7.2.0rc1" reads as (7, 2)."""
    match = re.match(r"(\d+)\.(\d+)", version)
    return (int(match[1]), int(match[2])) if match else (0, 0)


_SUPPORTED = _pytest_version(pytest.__version__) >= _MIN_PYTEST
# StashKey and Config.ArgsSource are missing before pytest 7.2.
_SESSION_WRAPPED = pytest.StashKey[bool]() if _SUPPORTED else None


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the opt-in flag, minimum score, harness check, and path configuration."""
    group = parser.getgroup("skillevaluator", "Offline skill checks")
    group.addoption(
        "--skillevaluator",
        nargs="*",
        action="extend",
        default=None,
        metavar="PATH",
        help="Run offline skill checks on PATH (default: the skillevaluator_paths ini value).",
    )
    group.addoption(
        "--skillevaluator-min-score",
        type=int,
        default=None,
        metavar="N",
        help="Minimum quality score (0-100) for --skillevaluator (default: 70).",
    )
    group.addoption(
        "--skillevaluator-harness",
        action="store_true",
        default=False,
        help="Also collect skill::<name>::harness items when skill checks are enabled.",
    )
    parser.addini(
        "skillevaluator_paths",
        # pytest 6 has no "paths" ini type; the value is only read on 7.2+.
        type="paths" if _SUPPORTED else "linelist",
        default=[],
        help="Skill files or directories to check. Setting this enables the plugin.",
    )
    parser.addini(
        "skillevaluator_harness",
        type="bool",
        default=False,
        help="Collect harness-check items for each skill (same as --skillevaluator-harness).",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Check the skill options once, on the process that reports errors.

    With pytest-xdist, collection runs only in the workers and a usage error
    raised there is dropped, so the run would print "no tests ran". Checking
    here, on the controller (no ``workerinput``), stops a bad path, score, or
    ``--skillevaluator-harness`` without skill paths before any worker starts.
    Packaged harness profiles are loaded here too, so a profile that cannot be
    read is one usage error rather than a failed item per skill.
    """
    if _SUPPORTED:
        if not hasattr(config, "workerinput"):
            paths = _selected_paths(config)
            if paths is not None:
                _min_score(config)
                if _harness_requested(config):
                    _ensure_packaged_harness_profiles()
            elif config.getoption("skillevaluator_harness"):
                raise pytest.UsageError(
                    "--skillevaluator-harness needs --skillevaluator or skillevaluator_paths."
                )
        return
    if (
        config.getoption("skillevaluator") is None
        and not config.getini("skillevaluator_paths")
        and not config.getoption("skillevaluator_harness")
    ):
        return
    minimum = ".".join(map(str, _MIN_PYTEST))
    raise pytest.UsageError(f"--skillevaluator needs pytest>={minimum} (found {pytest.__version__}).")


_SCAN_RESULTS: pytest.StashKey[dict[Path, tuple[list[Path], list[SkippedSkill]]]] | None = (
    pytest.StashKey() if _SUPPORTED else None
)


def _scan_path(config: pytest.Config, path: Path) -> tuple[list[Path], list[SkippedSkill]]:
    from skillevaluator.testing import scan_skill_path

    cache = config.stash.setdefault(_SCAN_RESULTS, {})
    if path not in cache:
        cache[path] = scan_skill_path(path, config.rootpath)
    return cache[path]


def _selected_paths(config: pytest.Config) -> tuple[Path, ...] | None:
    """Return enabled skill paths, or None when the plugin stays inert."""
    cli = config.getoption("skillevaluator")
    ini_paths = tuple(Path(path) for path in config.getini("skillevaluator_paths"))
    if cli is None and not ini_paths:
        return None
    if cli is None and config.args_source == pytest.Config.ArgsSource.ARGS:
        # Enabled only by the ini key, and the run names its own tests:
        # keep a targeted run (or a CI shard) to what it selected.
        return None
    if cli:
        if "" in cli:
            raise pytest.UsageError("--skillevaluator: empty path. Pass a path or omit the value.")
        base = config.invocation_params.dir
        selected = tuple(path if path.is_absolute() else base / path for path in map(Path, cli))
    elif ini_paths:
        selected = ini_paths
    else:
        raise pytest.UsageError("--skillevaluator needs at least one PATH, or set skillevaluator_paths.")
    missing = [str(path) for path in selected if not path.exists()]
    if missing:
        raise pytest.UsageError(f"--skillevaluator: path not found: {', '.join(missing)}")
    # Checked here, before collection runs, so pytest reports a usage error
    # (exit 4) like a missing path, not an interrupted collection (exit 2).
    empty = [str(path) for path in selected if not _scan_path(config, path)[0]]
    if empty:
        raise pytest.UsageError(f"--skillevaluator: no skills found under {', '.join(empty)}")
    return selected


def _min_score(config: pytest.Config) -> int:
    value = config.getoption("skillevaluator_min_score")
    if value is None:
        from skillevaluator.constants import QUALITY_DEFAULT_MIN_SCORE

        return QUALITY_DEFAULT_MIN_SCORE
    score = int(value)
    # The same 0 through 100 range precommit-run --min-score accepts.
    if not 0 <= score <= 100:
        raise pytest.UsageError(f"--skillevaluator-min-score: {score} is not in the range 0<=x<=100.")
    return score


def _harness_requested(config: pytest.Config) -> bool:
    return bool(config.getoption("skillevaluator_harness") or config.getini("skillevaluator_harness"))


def _ensure_packaged_harness_profiles() -> None:
    from skillevaluator.harness.overlay import load_profiles

    try:
        load_profiles("all", None)
    except (OSError, ValueError) as exc:
        raise pytest.UsageError(f"--skillevaluator-harness: cannot load packaged harness profiles: {exc}") from exc


def _directory_identity(path: Path) -> object:
    """The filesystem identity of *path*, or its spelling when it cannot be read."""
    try:
        info = path.stat()
    except OSError:
        return path
    return (info.st_dev, info.st_ino)


type _SpellingIndex = dict[Path, tuple[set[str], dict[str, str | None]]]


def _stored_spelling(path: Path, *, index: _SpellingIndex | None = None) -> Path:
    """Spell *path* the way its directories are stored on disk.

    On a case-insensitive filesystem ``skills/ALPHA`` opens ``skills/alpha``,
    and ``Path.resolve()`` keeps the typed case. Each component is matched
    against its parent's listing (exact name first, then a case-insensitive
    match), so naming and validation see the stored ``alpha``. A component
    that cannot be listed or matched keeps its typed spelling.
    """
    if not path.is_absolute():
        return path
    if index is None:
        index = {}
    spelled = Path(path.anchor)
    for part in path.parts[1:]:
        if part in (".", ".."):
            spelled /= part
            continue
        if spelled not in index:
            try:
                entries = {entry.name for entry in spelled.iterdir()}
            except OSError:
                entries = set()
            by_folded_name: dict[str, str | None] = {}
            for name in entries:
                folded = name.casefold()
                by_folded_name[folded] = None if folded in by_folded_name else name
            index[spelled] = entries, by_folded_name
        entries, by_folded_name = index[spelled]
        if part not in entries:
            part = by_folded_name.get(part.casefold()) or part
        spelled /= part
    return spelled


def _item_names(roots: list[Path], rootdir: Path) -> list[str]:
    """Use each directory name, qualifying it when two skills share that name."""
    counts: dict[str, int] = {}
    for skill_root in roots:
        counts[skill_root.name] = counts.get(skill_root.name, 0) + 1
    used: set[str] = set()
    names: list[str] = []
    for skill_root in roots:
        if counts[skill_root.name] == 1:
            label = skill_root.name
        else:
            try:
                label = skill_root.resolve().relative_to(rootdir.resolve()).as_posix()
            except ValueError:
                label = skill_root.resolve().as_posix().lstrip("/")
            label = label.replace("::", "__").replace("/", "__")
        base = label or skill_root.name
        label = base
        suffix = 2
        while label in used:
            label = f"{base}__{suffix}"
            suffix += 1
        used.add(label)
        names.append(label)
    return names


def _failure_message(failing: list[str], lines: list[str], *, prefix: str = "skill checks failed") -> str:
    """Lead with the failing names so pytest's one-line summary names them."""
    header = f"{prefix}: {', '.join(dict.fromkeys(failing))}" if failing else prefix
    return "\n".join([header, *lines])


class SkillCheckFailure(Exception):
    """Offline skill checks failed. The message is the pre-commit output."""


class SkillCheckItem(pytest.Item):
    """One skill, checked with the offline pre-commit lineup."""

    def __init__(
        self,
        name: str,
        parent: pytest.Collector,
        *,
        skill_root: Path,
        min_score: int,
        **kwargs: object,
    ) -> None:
        super().__init__(name, parent, **kwargs)
        self.skill_root = skill_root
        self.min_score = min_score

    def runtest(self) -> None:
        from skillevaluator.testing import offline_check_lines

        failing, lines = offline_check_lines(self.skill_root, min_score=self.min_score)
        if failing:
            raise SkillCheckFailure(_failure_message(failing, lines))

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException], style: object = None) -> object:
        if isinstance(excinfo.value, SkillCheckFailure):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)  # type: ignore[arg-type]

    def reportinfo(self) -> tuple[Path, int, str]:
        return self.path, 0, f"{_NODE_PREFIX}::{self.name}"


class HarnessCheckItem(pytest.Item):
    """One skill, checked against packaged harness profiles."""

    def __init__(
        self,
        name: str,
        parent: pytest.Collector,
        *,
        skill_root: Path,
        **kwargs: object,
    ) -> None:
        super().__init__(name, parent, **kwargs)
        self.skill_root = skill_root

    def runtest(self) -> None:
        from skillevaluator.testing import harness_not_loaded_lines

        failing, lines = harness_not_loaded_lines(self.skill_root)
        if failing:
            raise SkillCheckFailure(_failure_message(failing, lines, prefix="harness check failed"))

    def repr_failure(self, excinfo: pytest.ExceptionInfo[BaseException], style: object = None) -> object:
        if isinstance(excinfo.value, SkillCheckFailure):
            return str(excinfo.value)
        return super().repr_failure(excinfo, style)  # type: ignore[arg-type]

    def reportinfo(self) -> tuple[Path, int, str]:
        return self.path, 0, f"{_NODE_PREFIX}::{self.name}"


class SkillCheckCollector(pytest.Collector):
    """Collect ``skill::<name>`` items, and ``skill::<name>::harness`` when enabled."""

    def __init__(
        self,
        name: str,
        parent: pytest.Collector,
        *,
        paths: tuple[Path, ...],
        min_score: int,
        rootdir: Path,
        check_harness: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(name, parent, **kwargs)
        self.paths = paths
        self.min_score = min_score
        self.rootdir = rootdir
        self.check_harness = check_harness

    def collect(self) -> Iterable[pytest.Item]:
        from skillevaluator.testing import _resolve_within, _resolved, skill_manifest

        roots: list[Path] = []
        seen: set[object] = set()
        skipped: dict[SkippedSkill, None] = {}
        spellings: _SpellingIndex = {}
        for path in self.paths:
            path_roots, lines = _scan_path(self.config, path)
            skipped.update(dict.fromkeys(lines))
            for root in path_roots:
                # Two spellings of one stored directory (``skills/alpha`` and
                # ``skills/ALPHA`` on a case-insensitive filesystem) are one skill.
                identity = _directory_identity(root)
                if identity in seen:
                    continue
                seen.add(identity)
                # Whichever spelling comes first, the item and the checks use
                # the stored one, so ``skills/ALPHA`` alone still reads ``alpha``.
                roots.append(_stored_spelling(root, index=spellings))
        skipped_directories = {_directory_identity(skip.path) for skip in skipped if skip.requires_directory_scan}
        scanned_directories: set[object] = set()
        for path in self.paths:
            identity = _directory_identity(path)
            if identity in skipped_directories:
                boundary = _resolved(path)
                if any(_resolve_within(_resolved(root), boundary) for root in _scan_path(self.config, path)[0]):
                    scanned_directories.add(identity)
        for skip in skipped:
            checked = scanned_directories if skip.requires_directory_scan else seen
            if _directory_identity(skip.path) not in checked:
                warnings.warn(pytest.PytestWarning(f"--skillevaluator skipped {skip}"), stacklevel=1)
        rootdir = _stored_spelling(self.rootdir.resolve(), index=spellings)
        names = _item_names(roots, rootdir)
        for skill_root, name in zip(roots, names, strict=True):
            manifest = skill_manifest(skill_root)
            yield SkillCheckItem.from_parent(
                self,
                name=name,
                path=manifest,
                skill_root=skill_root,
                min_score=self.min_score,
            )
            if self.check_harness:
                yield HarnessCheckItem.from_parent(
                    self,
                    name=f"{name}::harness",
                    path=manifest,
                    skill_root=skill_root,
                )


def pytest_collectstart(collector: pytest.Collector) -> None:
    """Yield skill items from the session when the plugin is enabled.

    Items are produced by :class:`SkillCheckCollector` instead of
    ``pytest_collect_file`` or ``pytest_collection_modifyitems``, so a normal
    pytest run does not scan skills or rewrite the collected tests.
    """
    if not _SUPPORTED or not isinstance(collector, pytest.Session):
        return
    if collector.stash.get(_SESSION_WRAPPED, False):
        return
    paths = _selected_paths(collector.config)
    if paths is None:
        return
    min_score = _min_score(collector.config)
    rootdir = collector.config.rootpath
    original = collector.collect

    def collect() -> Iterable[pytest.Collector | pytest.Item]:
        yield from original()
        yield SkillCheckCollector.from_parent(
            collector,
            name=_NODE_PREFIX,
            nodeid=_NODE_PREFIX,
            paths=paths,
            min_score=min_score,
            rootdir=rootdir,
            check_harness=_harness_requested(collector.config),
        )

    collector.collect = collect  # type: ignore[method-assign]
    collector.stash[_SESSION_WRAPPED] = True
