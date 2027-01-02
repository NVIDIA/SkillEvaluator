# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit offline skill checks for test authors.

``assert_skill`` runs the same schema, quality, and script-lint checks as the
pre-commit hooks. ``harness_not_loaded_lines`` evaluates packaged harness
profiles for one skill. This module does not import pytest; the opt-in plugin
lives in :mod:`skillevaluator.pytest_plugin` and is loaded only by pytest.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from skillevaluator.constants import (
    QUALITY_DEFAULT_MIN_SCORE,
    SCAN_ARTIFACT_DIRS,
    SCAN_EXCLUDED_DIRS,
    SKILL_MANIFEST_VARIANTS,
    SKILL_NOT_SHIPPED_DIRS,
)
from skillevaluator.precommit import (
    CHECK_LINT_SCRIPTS,
    CHECKS,
    _has_skill_manifest,
    format_lint_findings,
    format_result_line,
    run_check,
    skill_root_for,
)
from skillevaluator.utils.tier2_paths import is_link_or_reparse

__all__ = ["assert_skill"]


class SkippedSkill(NamedTuple):
    """Path and reason for skipping one skill or a folder holding skills.

    *path* is the folder that must be collected to clear the skip. For a
    linked manifest, *link* is the manifest itself, which the message names
    because passing that folder can still scan past the link.
    """

    path: Path
    reason: str
    requires_directory_scan: bool = False
    link: Path | None = None

    def __str__(self) -> str:
        return f"{self.link or self.path}: {self.reason}"


def _scan_manifests(directory: Path) -> tuple[list[Path], list[SkippedSkill]]:
    """Return ``(manifests, skipped)`` for a directory scan.

    The walk does not follow links and does not enter ``SCAN_EXCLUDED_DIRS``
    folders, matching folder-mode validation and the hooks. *skipped* names
    each skill that rule leaves out: a link to a skill directory or manifest,
    a linked folder outside the scan directory holding nested skills,
    and a skill under an excluded folder that is not some skill's own fixture
    folder (``alpha/evals/`` belongs to ``alpha``; ``skills/evals/x`` is skipped).
    Only ``SCAN_ARTIFACT_DIRS`` folders are reported, since those are where a
    user keeps skills; dependency, cache and VCS folders (``.venv``,
    ``node_modules``, ``.git``, ``__pycache__``) are skipped without a walk.
    Each resolved link target is searched for skills once per scan, so many
    links to one shared folder cost one walk of it.
    """
    found: list[Path] = []
    links: list[Path] = []
    linked_folders: list[Path] = []
    resolved_directory = _resolved(directory)
    excluded: list[Path] = []
    target_holds_skills: dict[Path, bool] = {}
    pending = [(directory, _has_skill_manifest(directory))]
    while pending:
        current, inside_skill = pending.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.name in SKILL_NOT_SHIPPED_DIRS:
                    continue
                if is_link_or_reparse(entry):
                    if entry.name in SKILL_MANIFEST_VARIANTS or (entry.is_dir() and _has_skill_manifest(entry)):
                        links.append(entry)
                    elif entry.is_dir():
                        resolved_target = _resolved(entry)
                        if not _resolve_within(resolved_target, resolved_directory):
                            if resolved_target not in target_holds_skills:
                                target_holds_skills[resolved_target] = _contains_manifest(entry)
                            if target_holds_skills[resolved_target]:
                                linked_folders.append(entry)
                    continue
                if entry.is_dir():
                    if entry.name in SCAN_EXCLUDED_DIRS:
                        if not inside_skill and entry.name in SCAN_ARTIFACT_DIRS:
                            excluded.append(entry)
                        continue
                    pending.append((entry, inside_skill or _has_skill_manifest(entry)))
                    continue
                if entry.is_file() and entry.name in SKILL_MANIFEST_VARIANTS:
                    found.append(entry)
            except OSError:
                continue
    found.sort(key=lambda path: path.as_posix())
    skipped: list[SkippedSkill] = []
    scanned = {_resolved(manifest.parent) for manifest in found}
    for link in sorted(links, key=lambda path: path.as_posix()):
        is_manifest = link.name in SKILL_MANIFEST_VARIANTS
        target = link.parent if is_manifest else link
        if not is_manifest and _resolved(target) in scanned:
            continue  # the linked skill is checked through its real path
        skipped.append(
            SkippedSkill(
                target,
                "linked skill not followed in a directory scan; pass the link path to check it",
                link=link if is_manifest else None,
            )
        )
    for folder in sorted(linked_folders, key=lambda path: path.as_posix()):
        skipped.append(
            SkippedSkill(
                folder,
                "linked folder holding skills not followed in a directory scan; pass the link path to check it",
                requires_directory_scan=True,
            )
        )
    for folder in sorted(excluded, key=lambda path: path.as_posix()):
        if _contains_manifest(folder):
            skipped.append(
                SkippedSkill(
                    folder,
                    f"skills under a folder named {folder.name!r} are not checked; "
                    "the hooks and folder-mode validation skip that name too",
                    requires_directory_scan=True,
                )
            )
    return found, skipped


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path


def _contains_manifest(directory: Path) -> bool:
    pending = [directory]
    while pending:
        try:
            for entry in pending.pop().iterdir():
                try:
                    if is_link_or_reparse(entry):
                        continue
                    if entry.name in SKILL_MANIFEST_VARIANTS and entry.is_file():
                        return True
                    if entry.name not in SKILL_NOT_SHIPPED_DIRS and entry.is_dir():
                        pending.append(entry)
                except OSError:
                    continue
        except OSError:
            continue
    return False


def _resolve_directory_alias(path: Path) -> Path:
    """Resolve explicitly named directory links and keep file links with their owner."""
    try:
        if is_link_or_reparse(path) and path.is_dir():
            return _resolved(path)
    except OSError:
        pass
    return path


def _resolve_within(resolved_path: Path, resolved_boundary: Path) -> bool:
    if resolved_path.is_relative_to(resolved_boundary):
        return True
    for ancestor in (resolved_path, *resolved_path.parents):
        try:
            if ancestor.samefile(resolved_boundary):
                return True
        except OSError:
            continue
    return False


def _nearest_git_root(directory: Path) -> Path | None:
    """Return the nearest ancestor of *directory* (inclusive) holding ``.git``."""
    for ancestor in (directory, *directory.parents):
        try:
            if (ancestor / ".git").exists():
                return ancestor
        except OSError:
            continue
    return None


def _own_skill_dir(directory: Path, *, stop: Path | None = None) -> Path | None:
    """Find the enclosing skill or the owner of its artifact folder, respecting *stop*."""
    for ancestor in (directory, *directory.parents):
        if _has_skill_manifest(ancestor):
            return ancestor
        if ancestor == stop:
            return None
        if ancestor.name in SCAN_EXCLUDED_DIRS:
            if ancestor.name in SCAN_ARTIFACT_DIRS and _has_skill_manifest(ancestor.parent):
                return ancestor.parent
            return None
    return None


def _project_boundary(resolved_start: Path, *, base: Path) -> Path:
    """Return the project root that bounds skill lookup for *resolved_start*.

    Uses *base* (pytest ``rootdir`` or ``Path.cwd()``) when *resolved_start*
    lies inside it, unless a deeper ancestor holds ``.git``; otherwise the
    nearest ancestor holding ``.git``; otherwise *resolved_start*'s own skill
    directory (or *resolved_start* itself), so nothing above it is consulted.
    """
    base_boundary: Path | None = None
    try:
        resolved_base = base.resolve()
    except (OSError, RuntimeError):
        resolved_base = None
    if resolved_base is not None and _resolve_within(resolved_start, resolved_base):
        base_boundary = resolved_base
    git_root = _nearest_git_root(resolved_start)
    if base_boundary is not None and git_root is not None:
        try:
            same = git_root.samefile(base_boundary)
        except OSError:
            same = git_root == base_boundary
        if same:
            return base_boundary
        return git_root if _resolve_within(git_root, base_boundary) else base_boundary
    if base_boundary is not None:
        return base_boundary
    if git_root is not None:
        return git_root
    return _own_skill_dir(resolved_start) or resolved_start


def nearest_skill_root(path: str | Path, *, cwd: Path | None = None) -> Path | None:
    """Return the skill that encloses *path* within its project boundary.

    Delegates to :func:`skillevaluator.precommit.skill_root_for` using a
    project boundary rather than walking to the filesystem root:

    - *cwd* (default :meth:`Path.cwd`) when *path* lies inside it, unless a
      deeper ancestor holds ``.git``;
    - otherwise the nearest ancestor of *path* that holds ``.git``;
    - otherwise *path*'s own skill directory (or *path* itself), so nothing
      above it is consulted.

    Within that boundary, a manifest in a ``SCAN_EXCLUDED_DIRS`` folder (an
    eval fixture, a version snapshot) resolves to its enclosing skill. When no
    enclosing skill exists within the boundary, a skill that happens to live
    under an excluded folder name such as ``results`` is still resolved.
    A nested checkout without a matching skill can fall back to its enclosing skill.
    """
    base = Path.cwd() if cwd is None else Path(cwd)
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = base / candidate
    candidate = _resolve_directory_alias(candidate)
    try:
        is_dir = candidate.is_dir()
    except OSError:
        is_dir = False
    start = candidate.parent if candidate.name in SKILL_MANIFEST_VARIANTS or not is_dir else candidate
    try:
        resolved_start = start.resolve()
    except (OSError, RuntimeError):
        return None
    boundary = _project_boundary(resolved_start, base=base)
    root = skill_root_for(candidate, cwd=boundary)
    if root is not None:
        return root
    own = _own_skill_dir(resolved_start, stop=boundary)
    if own is not None:
        return skill_root_for(candidate, cwd=own)

    # A nested checkout can still be part of an enclosing skill. Use its
    # outer boundary only when the checkout itself yielded no skill and the
    # checkout lies below *base*, so the retry never climbs past it.
    if not (boundary / ".git").exists():
        return None
    if not _resolve_within(boundary.parent, _resolved(base)):
        return None
    outer = _project_boundary(boundary.parent, base=base)
    return skill_root_for(candidate, cwd=outer)


def scan_skill_path(raw: str | Path, cwd: Path) -> tuple[list[Path], list[SkippedSkill]]:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = cwd / candidate
    candidate = _resolve_directory_alias(candidate)
    try:
        is_dir = candidate.is_dir()
    except OSError:
        is_dir = False
    # Every manifest a scan finds, and every explicit path, goes through
    # nearest_skill_root so a nested ``.git`` project boundary and the
    # fixture-folder exclusions apply the same way whether the caller named
    # a directory or its manifest, inside *cwd* or outside it.
    targets, skipped = _scan_manifests(candidate) if is_dir else ([], [])
    roots: list[Path] = []
    for target in targets or [candidate]:
        root = nearest_skill_root(target, cwd=cwd)
        if root is not None and root not in roots:
            roots.append(root)
    return roots, skipped


def skill_roots_from_paths(paths: Sequence[str | Path], *, cwd: Path) -> list[Path]:
    """Return skill roots for *paths*, scanning directories for child skills.

    A directory contributes each skill manifest under it, except manifests in
    ``SCAN_EXCLUDED_DIRS`` (``evals/``, ``.versions/``, and the other folders
    folder-mode validation skips). Each manifest found, and each file or
    directory with no manifest, resolves through :func:`nearest_skill_root`,
    so a nested ``.git`` project and fixture folders bound the lookup the same
    way whether a directory or its manifest is named. Paths outside *cwd* are
    bounded by their nearest ``.git`` ancestor (or their own skill directory
    when none exists) instead of being dropped or walking to the filesystem root.
    """
    roots: list[Path] = []
    for raw in paths:
        roots.extend(root for root in scan_skill_path(raw, cwd)[0] if root not in roots)
    return roots


def skipped_skills(paths: Sequence[str | Path], *, cwd: Path) -> list[str]:
    """Describe skills a directory scan of *paths* leaves out.

    Each line names a linked skill, a linked folder holding skills outside the scan directory, or
    a skill under a ``SCAN_EXCLUDED_DIRS`` folder that is not a skill's own
    fixture folder. Files, and links named directly in *paths*, are not scans
    and report nothing.
    """
    return list(dict.fromkeys(str(skip) for raw in paths for skip in scan_skill_path(raw, cwd)[1]))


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


def offline_check_lines(skill_root: Path, *, min_score: int) -> tuple[list[str], list[str]]:
    """Return ``(failing_checks, lines)`` for every offline check of one skill.

    *failing_checks* names each check that failed, in run order, so callers do
    not have to parse it back out of a line whose skill name may hold spaces.
    The lines match :func:`skillevaluator.precommit.run_precommit` for the same
    skill, including advisory script-lint findings. Lint findings do not fail
    the skill.
    """
    lines: list[str] = []
    failing: list[str] = []
    for check in CHECKS:
        try:
            results = run_check(check, skill_root, min_score=min_score)
        except Exception as exc:  # one broken check must not hide the others
            lines.append(f"FAIL  {skill_root.name}  {check}  error: {type(exc).__name__}: {exc}")
            failing.append(check)
            continue
        lines.append(format_result_line(skill_root.name, check, results, min_score=min_score))
        if check == CHECK_LINT_SCRIPTS:
            lines.extend(format_lint_findings(results))
        if not all(result.passed for result in results):
            failing.append(check)
    return failing, lines


def _not_loaded_row_message(row: dict) -> str:
    """Return a profile finding message for a dropped harness, never skill body text."""
    findings = [finding for finding in (row.get("findings") or ()) if isinstance(finding, dict)]
    for finding in findings:
        if finding.get("effect") == "not_loaded" and finding.get("message"):
            return str(finding["message"])
    for finding in findings:
        if finding.get("message"):
            return str(finding["message"])
    return ""


def harness_not_loaded_lines(skill_root: Path) -> tuple[list[str], list[str]]:
    """Return ``(failing_harnesses, lines)`` for packaged harnesses that drop *skill_root*.

    Uses :func:`skillevaluator.harness.overlay.load_profiles` with ``("all", None)``
    and :func:`skillevaluator.harness.evaluation.evaluate_target`. A row fails
    when ``status == "not_loaded"``. ``loads``, ``degraded``, ``pending``, and
    advisory notes do not fail. Each line is ``"<harness>  not loaded  <message>"``
    from the profile finding, not the console renderer.
    """
    from skillevaluator.harness.evaluation import evaluate_target
    from skillevaluator.harness.overlay import load_profiles

    block = evaluate_target(skill_root, load_profiles("all", None))
    failing: list[str] = []
    lines: list[str] = []
    for rows in block.values():
        for row in rows:
            if row.get("artifact_type", "skill") != "skill" or row.get("status") != "not_loaded":
                continue
            harness = row.get("harness")
            if not isinstance(harness, str) or not harness or harness in failing:
                continue
            failing.append(harness)
            lines.append(f"{harness}  not loaded  {_not_loaded_row_message(row)}")
    return failing, lines


def assert_skill(path: str | Path, *, min_score: int = QUALITY_DEFAULT_MIN_SCORE) -> None:
    """Raise ``AssertionError`` when the skill at *path* fails offline checks.

    *path* may be a skill directory, its manifest, or a file inside the skill.
    Skill lookup is bounded by the current working directory (or the nearest
    ``.git`` ancestor when *path* is outside it, falling back to *path*'s own
    skill directory). *min_score* is the quality bar (default
    ``QUALITY_DEFAULT_MIN_SCORE``). The error text is the same lines the
    pre-commit hooks print. Script lint stays advisory. No report files are
    written. A *path* that does not exist fails before any skill lookup, so a
    misspelled or deleted target never checks its enclosing skill instead.
    """
    requested = Path(path)
    if not requested.is_absolute():
        requested = Path.cwd() / requested
    if not requested.exists():
        raise AssertionError(f"No skill found at {path}: path does not exist")
    skill_root = nearest_skill_root(path)
    if skill_root is None:
        raise AssertionError(f"No skill found at {path}")
    failing, lines = offline_check_lines(skill_root, min_score=min_score)
    if failing:
        raise AssertionError("\n".join(lines))
