# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit offline skill checks for test authors.

``assert_skill`` runs the same schema, quality, and script-lint checks as the
pre-commit hooks. This module does not import pytest; the opt-in plugin lives
in :mod:`skillevaluator.pytest_plugin` and is loaded only by pytest.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from skillevaluator.constants import QUALITY_DEFAULT_MIN_SCORE, SCAN_EXCLUDED_DIRS, SKILL_MANIFEST_VARIANTS
from skillevaluator.precommit import (
    CHECK_LINT_SCRIPTS,
    CHECKS,
    _has_skill_manifest,
    collect_skill_roots,
    format_lint_findings,
    format_result_line,
    run_check,
)
from skillevaluator.utils.tier2_paths import is_link_or_reparse

__all__ = ["assert_skill"]


def _manifests_under(directory: Path) -> list[Path]:
    """Return skill manifests under *directory*, skipping excluded and linked dirs."""
    found: list[Path] = []
    pending = [directory]
    while pending:
        current = pending.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            if is_link_or_reparse(entry):
                continue
            try:
                if entry.is_dir():
                    if entry.name in SCAN_EXCLUDED_DIRS:
                        continue
                    pending.append(entry)
                    continue
                if entry.is_file() and entry.name in SKILL_MANIFEST_VARIANTS:
                    found.append(entry)
            except OSError:
                continue
    found.sort(key=lambda path: path.as_posix())
    return found


def _existing_target(path: Path) -> Path:
    """Resolve a symlink the caller named, without following links during the walk."""
    if not is_link_or_reparse(path):
        return path
    try:
        return path.resolve()
    except OSError:
        return path


def _is_within(path: Path, boundary: Path) -> bool:
    try:
        return path.resolve().is_relative_to(boundary.resolve())
    except (OSError, RuntimeError):
        return True  # let collect_skill_roots apply its own containment check


def nearest_skill_root(path: str | Path) -> Path | None:
    """Return the skill that encloses *path*: *path* itself if it holds a manifest, else the nearest ancestor.

    A manifest in a ``SCAN_EXCLUDED_DIRS`` folder of an enclosing skill (an
    eval fixture, a version snapshot) is skipped for that enclosing skill.
    Exclusions apply only below a skill, so a skill that happens to live
    under a folder named ``results`` or ``evals`` is still found.
    """
    candidate = Path(path)
    if candidate.name in SKILL_MANIFEST_VARIANTS or not candidate.is_dir():
        candidate = candidate.parent
    try:
        start = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    with_manifest = [ancestor for ancestor in (start, *start.parents) if _has_skill_manifest(ancestor)]
    if not with_manifest:
        return None
    # Walk from the outermost manifest inward and stop before entering an
    # excluded subtree, so a fixture nested inside another fixture still
    # resolves to the skill that encloses both.
    root, *inner_manifests = reversed(with_manifest)
    for inner in inner_manifests:
        if any(part in SCAN_EXCLUDED_DIRS for part in inner.relative_to(root).parts):
            break
        root = inner
    return root


def _roots_for_path(raw: str | Path, cwd: Path) -> list[Path]:
    candidate = _existing_target(Path(raw))
    if not candidate.is_absolute():
        candidate = cwd / candidate
    try:
        is_dir = candidate.is_dir()
    except OSError:
        is_dir = False
    inside = _is_within(candidate, cwd)
    if is_dir:
        manifests = _manifests_under(candidate)
        if manifests:
            # A directory outside *cwd* is its own lookup boundary.
            return collect_skill_roots(manifests, cwd=cwd if inside else candidate)
    if inside:
        return collect_skill_roots([candidate], cwd=cwd)
    root = nearest_skill_root(candidate)
    return [] if root is None else [root]


def skill_roots_from_paths(paths: Sequence[str | Path], *, cwd: Path) -> list[Path]:
    """Return skill roots for *paths*, scanning directories for child skills.

    A directory contributes each skill manifest under it, except manifests in
    ``SCAN_EXCLUDED_DIRS`` (``evals/``, ``.versions/``, and the other folders
    folder-mode validation skips). A file, or a directory with no manifest,
    is passed through :func:`skillevaluator.precommit.collect_skill_roots`.
    Paths outside *cwd* are looked up from the path itself instead of being
    dropped.
    """
    roots: list[Path] = []
    for raw in paths:
        roots.extend(root for root in _roots_for_path(raw, cwd) if root not in roots)
    return roots


def skill_manifest(skill_root: Path) -> Path:
    """Return the on-disk manifest in *skill_root*, preferring ``SKILL.md``."""
    try:
        children = list(skill_root.iterdir())
    except OSError:
        return skill_root
    for name in SKILL_MANIFEST_VARIANTS:
        for child in children:
            if child.name == name and child.is_file():
                return child
    return skill_root


def offline_check_lines(skill_root: Path, *, min_score: int) -> tuple[bool, list[str]]:
    """Return ``(failed, lines)`` for every offline check of one skill.

    The lines match :func:`skillevaluator.precommit.run_precommit` for the same
    skill, including advisory script-lint findings. Lint findings do not fail
    the skill.
    """
    lines: list[str] = []
    failed = False
    for check in CHECKS:
        try:
            results = run_check(check, skill_root, min_score=min_score)
        except Exception as exc:  # one broken check must not hide the others
            lines.append(f"FAIL  {skill_root.name}  {check}  error: {type(exc).__name__}: {exc}")
            failed = True
            continue
        lines.append(format_result_line(skill_root.name, check, results, min_score=min_score))
        if check == CHECK_LINT_SCRIPTS:
            lines.extend(format_lint_findings(results))
        if not all(result.passed for result in results):
            failed = True
    return failed, lines


def _skill_root(path: str | Path) -> Path | None:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return nearest_skill_root(_existing_target(candidate))


def assert_skill(path: str | Path, *, min_score: int = QUALITY_DEFAULT_MIN_SCORE) -> None:
    """Raise ``AssertionError`` when the skill at *path* fails offline checks.

    *path* may be a skill directory, its manifest, or a file inside the skill.
    *min_score* is the quality bar (default ``QUALITY_DEFAULT_MIN_SCORE``).
    The error text is the same lines the pre-commit hooks print. Script lint
    stays advisory. No report files are written.
    """
    skill_root = _skill_root(path)
    if skill_root is None:
        raise AssertionError(f"No skill found at {path}")
    failed, lines = offline_check_lines(skill_root, min_score=min_score)
    if failed:
        raise AssertionError("\n".join(lines))
