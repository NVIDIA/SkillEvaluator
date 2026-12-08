# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Base validator class and result model.

This module provides the foundation for all SkillEvaluator validators with:
- Finding: Structured validation finding with full context for CI reporting
- ValidationResult: Dataclass for collecting validation outcomes
- ValidatorBase: Abstract base class with folder-level validation support

Note: The Finding and ValidationResult classes are now defined in skillevaluator.models.result
and re-exported here for backward compatibility. New code should import from
skillevaluator.models directly.
"""

from __future__ import annotations

import contextlib
import contextvars
import csv
import os
import posixpath
import re
import stat
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from skillevaluator.constants import (
    PII_DELIMITED_MAX_RECORD_CHARS,
    SCAN_EXCLUDED_DIRS,
    SCAN_EXCLUDED_FILES,
    SKILL_MANIFEST_VARIANTS,
)

# Import from the canonical location in models
from skillevaluator.models.result import (
    Finding,
    Severity,
    SuccessDetail,
    ValidationResult,
    ValidationSummary,
)
from skillevaluator.utils.path_security import matches_filesystem_name

# Re-export for backward compatibility
__all__ = [
    "DelimitedColumns",
    "Finding",
    "Severity",
    "SuccessDetail",
    "ValidationResult",
    "ValidationSummary",
    "ValidatorBase",
    "continue_on_failure_scope",
    "is_package_path_value",
    "iter_outside_symlinks",
    "iter_scannable_files",
    "path_resolves_inside",
    "script_suffix",
]

# When enabled (via ``run_validation`` honoring ``--continue-on-failure``),
# batch folder validation records every skill instead of stopping at the first
# CRITICAL finding. Defaults to SkillEvaluator's historical stop-on-critical behavior.
_CONTINUE_ON_FAILURE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "skillevaluator_continue_on_failure", default=False
)


@contextlib.contextmanager
def continue_on_failure_scope(enabled: bool) -> Iterator[None]:
    """Toggle continue-on-failure behavior for the duration of the scope.

    While *enabled* is True, :meth:`ValidatorBase._validate_folder_or_skill`
    keeps scanning and recording every skill in a folder even after a CRITICAL
    finding, rather than returning early (parity with SkillEvaluator
    ``--continue-on-failure``).
    """
    token = _CONTINUE_ON_FAILURE.set(enabled)
    try:
        yield
    finally:
        _CONTINUE_ON_FAILURE.reset(token)


_PYTHON_INTERPRETER = re.compile(r"python(?:\d+(?:\.\d+)*)?")
_SHEBANG_READ_BYTES = 256


def script_suffix(first_line: str) -> str:
    """Return ``.py`` or ``.sh`` when a ``#!`` first line runs Python, sh, bash or zsh, else an empty string.

    ``env``, its options and its ``NAME=value`` words are skipped, so ``#!/usr/bin/env -S python3 -u`` and
    ``#!/usr/bin/env LC_ALL=C python3`` give ``.py``.
    """
    if not first_line.startswith("#!"):
        return ""
    words = first_line[2:].split()
    if words and posixpath.basename(words[0]) == "env":
        words = [word for word in words[1:] if not word.startswith("-") and "=" not in word]
    name = posixpath.basename(words[0]) if words else ""
    if _PYTHON_INTERPRETER.fullmatch(name):
        return ".py"
    return ".sh" if name in {"sh", "bash", "zsh"} else ""


def _is_shebang_script(path: Path) -> bool:
    """True for a regular file without an extension whose first line is a Python or shell shebang.

    Reads at most 256 bytes, and never opens a pipe, socket or device.
    """
    if path.suffix:
        return False
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return False
        with path.open("rb") as handle:
            first_line = handle.read(_SHEBANG_READ_BYTES).decode("utf-8", errors="ignore").split("\n", 1)[0]
    except OSError:
        return False
    return bool(script_suffix(first_line))


def iter_scannable_files(
    root: Path,
    extensions: Iterable[str],
    excluded_dirs: Iterable[str] | None = None,
    excluded_files: Iterable[str] | None = None,
    *,
    include_shebang_scripts: bool = False,
    case_insensitive_extensions: Iterable[str] = (),
) -> list[Path]:
    """Walk ``root`` and return files matching any of ``extensions``.

    Skips files whose path traverses any directory listed in ``excluded_dirs``
    (defaults to :data:`SCAN_EXCLUDED_DIRS`). The exclusion matches at any
    depth so that ``evals/results/.../foo.txt`` and a re-occurrence under
    ``references/evals/foo.md`` are both filtered out. Excluded directories
    are pruned during the walk (never descended into), and symlinked
    directories are not followed.
    Skips generated publishing artifacts listed in ``excluded_files`` (defaults
    to :data:`SCAN_EXCLUDED_FILES`) by basename, case-insensitively.
    Skips symlinked files whose target resolves outside ``root`` (or does not
    exist), so that Tier 1 readers never open content that lives outside the
    skill being scanned. Symlinks that resolve inside ``root`` are returned
    like regular files. Windows directory junctions are never descended into,
    for the same reason symlinked directories are not followed. Use
    :func:`iter_outside_symlinks` to report the entries this filter left out.

    If ``root`` is itself a file, returns ``[root]`` when its suffix matches
    one of ``extensions`` and its basename is not excluded (no directory walk
    performed).

    With ``include_shebang_scripts``, a file without an extension is returned
    as well when its first line is a Python or shell shebang (see
    :func:`script_suffix`). The other rules apply to it unchanged, and a
    symlink that leaves ``root`` is not opened.

    Args:
        root: Directory or file path to scan.
        extensions: Iterable of file extensions including the leading dot
            (e.g. ``{".md", ".py"}``). Matching is case-sensitive on
            case-sensitive filesystems (Linux), preserving the prior
            ``rglob("*.md")`` behavior of every Tier 1 call site this
            helper replaced.
        case_insensitive_extensions: File extensions that should also match in other letter cases.
        excluded_dirs: Directory names to skip at any depth. Pass an empty
            iterable to disable exclusion entirely (e.g. for diagnostic
            scans). ``None`` uses :data:`SCAN_EXCLUDED_DIRS`.
        excluded_files: File basenames to skip. Pass an empty iterable to
            disable filename exclusion. ``None`` uses
            :data:`SCAN_EXCLUDED_FILES`.

    Returns:
        List of file paths in arbitrary order (callers that need a stable
        order should sort the result themselves).
    """
    excluded = SCAN_EXCLUDED_DIRS if excluded_dirs is None else frozenset(excluded_dirs)
    excluded_basenames = SCAN_EXCLUDED_FILES if excluded_files is None else frozenset(excluded_files)
    ext_set = set(extensions)
    insensitive_suffixes = tuple(ext.lower() for ext in case_insensitive_extensions)

    if root.is_file():
        if matches_filesystem_name(root, excluded_basenames):
            return []
        by_extension = root.suffix in ext_set or root.suffix.lower() in insensitive_suffixes
        return [root] if by_extension or (include_shebang_scripts and _is_shebang_script(root)) else []

    # Prune excluded dirs during traversal instead of filtering rglob
    # output: a skill that has been through Tier 3 can hold tens of
    # thousands of artifact files under evals/results/, and an
    # enumerate-then-filter walk still descends into all of them —
    # once per extension. One pruned walk covers every extension.
    suffixes = tuple(ext_set)
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        dirnames[:] = [
            d for d in dirnames if not matches_filesystem_name(base / d, excluded) and not os.path.isjunction(base / d)
        ]
        for name in filenames:
            by_extension = name.endswith(suffixes) or (
                bool(insensitive_suffixes) and name.lower().endswith(insensitive_suffixes)
            )
            if not by_extension and not (include_shebang_scripts and not Path(name).suffix):
                continue
            candidate = base / name
            if matches_filesystem_name(candidate, excluded_basenames):
                continue
            if _is_outside_link(candidate, root):
                continue
            if by_extension or _is_shebang_script(candidate):
                out.append(candidate)
    return out


def path_resolves_inside(path: Path, root: Path) -> bool:
    """Return True when ``path`` resolves to a location inside the resolved ``root``.

    Both paths are resolved strictly, so a dangling symlink or an unreadable
    target counts as outside. ``root`` itself counts as inside.
    """
    try:
        resolved = path.resolve(strict=True)
        boundary = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return resolved == boundary or resolved.is_relative_to(boundary)


def _is_outside_link(path: Path, root: Path) -> bool:
    """Return True for a symlink or Windows junction whose target is outside ``root`` or missing."""
    return (path.is_symlink() or os.path.isjunction(path)) and not path_resolves_inside(path, root)


def iter_outside_symlinks(root: Path, excluded_dirs: Iterable[str] | None = None) -> list[Path]:
    """Return symlinks and Windows junctions under ``root`` whose target is outside ``root`` or missing.

    Symlinked files, symlinked directories and directory junctions are
    reported, so a caller can tell users which entries the Tier 1 walkers left
    out. The walk never follows symlinked directories or junctions and prunes
    ``excluded_dirs`` (defaults to :data:`SCAN_EXCLUDED_DIRS`) the same way
    :func:`iter_scannable_files` does. The result is sorted and holds the link
    paths, never their targets.
    """
    excluded = SCAN_EXCLUDED_DIRS if excluded_dirs is None else frozenset(excluded_dirs)
    if not root.is_dir():
        return []

    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not matches_filesystem_name(base / d, excluded)]
        for name in (*dirnames, *filenames):
            candidate = base / name
            if _is_outside_link(candidate, root):
                out.append(candidate)
        # ``os.walk`` withholds symlinked directories but enters a junction as if
        # it were a plain directory, so drop junctions before the walk descends.
        dirnames[:] = [d for d in dirnames if not os.path.isjunction(base / d)]
    return sorted(out)


# The characters of a path to a package file (a file name and the directories before it), and a package suffix.
# Every suffix starts with a letter or 7, so the look-ahead passes over the dots between numbers quickly.
_PACKAGE_PATH = re.compile(r"(?i)[a-z0-9_./+\\-]*")
_PACKAGE_SUFFIX = re.compile(
    r"(?i)\.(?=[a-z7])(?:7z|apk|conda|crate|deb|egg|gem|jar|nupkg|rpm|tgz|tbz2|txz|whl|zip|"
    r"tar\.(?:bz2|gz|xz|zst))"
)
# Characters read after a value: a file name is at most 255 bytes, and 512 leaves room for directories between the
# value and the file name.
_PACKAGE_PATH_WINDOW = 512


def is_package_path_value(match: re.Match[str], line: str) -> bool:
    """Return whether a value sits in a package file name, as in ``pkg-1.2.3.4-py3-none-any.whl``.

    The name must end with a package suffix. The value may also sit in a directory before the file, as in
    ``dl/1.2.3.4/pkg-1.2.3.4.whl``, when the file name holds the same value. Only the run of path characters that
    follows the value is read, up to ``_PACKAGE_PATH_WINDOW`` characters.
    """
    value, start = match.group(), match.start()
    end = _PACKAGE_PATH.match(line, match.end(), match.end() + _PACKAGE_PATH_WINDOW).end()
    for suffix in _PACKAGE_SUFFIX.finditer(line, match.end(), end):
        # The file name follows the last "/": the value is in it, or a copy of the value is.
        slash = line.rfind("/", start, suffix.start())
        if slash < 0 or line.find(value, slash, suffix.start()) >= 0:
            return True
    return False


class DelimitedColumns:
    """The header of a delimited data file, to find which columns of a row hold a value.

    The first record is the header, and *accept* says which column headers are approved. A record is used for field
    matching only when it fills one physical line, has as many fields as the single-line header and is at most
    :data:`~skillevaluator.constants.PII_DELIMITED_MAX_RECORD_CHARS` characters long. Field matching is disabled for a
    file that the ``csv`` module rejects, such as one with a field over its size limit. A header can exempt a number only
    if it has at least two columns and no blank record separates it from the number's row. The most recently
    parsed line is reused for consecutive queries.
    """

    def __init__(self, lines: list[str], delimiter: str, accept: Callable[[str], bool]) -> None:
        self._lines = lines
        self._delimiter = delimiter
        self._accept = accept
        self._header: list[str] | None = None
        self._approved: list[bool] = []
        self._spanning_starts: list[int] = []
        self._spanning_ends: list[int] = []
        self._first_blank_line: int | None = None
        self._line_number = 0
        self._record: list[str] | None = None
        self._line_fields: tuple[str, str] | None = None

    def _read_structure(self) -> list[str]:
        """Find the header and the records that span lines, once."""
        self._header = []
        reader = csv.reader(self._lines, delimiter=self._delimiter)
        previous_end = 0
        try:
            for record_number, record in enumerate(reader):
                first, previous_end = previous_end + 1, reader.line_num
                if previous_end > first:
                    self._spanning_starts.append(first)
                    self._spanning_ends.append(previous_end)
                elif record_number == 0:
                    self._header = record
                elif not record and self._first_blank_line is None:
                    self._first_blank_line = first
        except csv.Error:
            self._header = []
        self._approved = [self._accept(name) for name in self._header]
        return self._header

    def _record_at(self, line_number: int) -> list[str] | None:
        """Return the bounded single-line record at *line_number*, using the last parsed record when possible."""
        if line_number == self._line_number:
            return self._record
        self._line_number, self._record, self._line_fields = line_number, None, None
        header = self._header if self._header is not None else self._read_structure()
        spanning = bisect_right(self._spanning_starts, line_number) - 1
        line = self._lines[line_number - 1]
        if not header or len(line) > PII_DELIMITED_MAX_RECORD_CHARS:
            return None
        if spanning >= 0 and line_number <= self._spanning_ends[spanning]:
            return None
        try:
            record = next(csv.reader([line], delimiter=self._delimiter))
        except csv.Error:
            return None
        if len(record) != len(header):
            return None
        self._record = record
        return record

    def matching_fields(self, line_number: int, value: str) -> list[str] | None:
        """Return fields that hold *value*, or None when the line cannot be attributed to fields."""
        record = self._record_at(line_number)
        return None if record is None else [field for field in record if value in field]

    def only_in_columns(self, line_number: int, value: str) -> bool:
        """Return whether *value* on line *line_number* sits only in columns whose header is approved.

        Every field of the record that contains *value* counts, so a value repeated in another column is judged by
        that column too. A value that no field contains, or a line without attribution, gives False.
        """
        record = self._record_at(line_number)
        if (
            record is None
            or len(record) < 2
            or (self._first_blank_line is not None and line_number >= self._first_blank_line)
        ):
            return False
        if self._line_fields is None:
            pairs = list(zip(self._approved, record, strict=True))
            self._line_fields = (
                "\n".join(field for approved, field in pairs if approved),
                "\n".join(field for approved, field in pairs if not approved),
            )
        approved, other = self._line_fields
        return value in approved and value not in other


def find_layout_folder(path: Path, general: str, team: str) -> int | None:
    """Return the index in ``path.parts`` of the folder that decides the layout, or None.

    The nearest ``general`` or ``team`` folder above ``path`` decides. A ``team``
    folder directly inside another one is a team named like the folder, unless the
    outer one is the Git checkout's own folder (or above it) and the inner one
    already holds ``<team>/<name>/``. A ``team`` folder above the checkout with
    ``path`` directly inside it decides nothing: ``path`` is then a standalone
    checkout in a nonstandard location.
    """
    parts = path.parts
    checkout = _checkout_index(path)
    idx = next((i for i in range(len(parts) - 2, -1, -1) if parts[i] in (general, team)), None)
    if idx is None:
        return None
    depth = len(parts) - idx - 1
    if idx > 0 and parts[idx - 1] == parts[idx] == team and (idx - 1 > checkout or depth < 2):
        return idx - 1
    if idx < checkout and parts[idx] == team and depth < 2:
        return None
    return idx


def _checkout_index(path: Path) -> int:
    """Return the index in ``path.parts`` of the nearest folder holding ``.git``, or -1."""
    resolved = path.resolve()
    for depth, folder in enumerate((resolved, *resolved.parents)):
        # A file for worktrees and submodules, a folder otherwise
        if (folder / ".git").exists():
            return max(len(path.parts) - 1 - depth, -1)
    return -1


class ValidatorBase(ABC):
    """Abstract base class for skill validators.

    Provides common functionality for:
    - Finding SKILL.md files in directories
    - Folder-level validation (validating multiple skills at once)
    - Template method for consistent validation patterns
    """

    # CRITICAL checks that judge one skill's own content, not the run's
    # configuration: they fail that skill but never stop a folder scan early.
    _FAIL_FAST_EXEMPT_CHECKS: frozenset[str] = frozenset()

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the validator name for display purposes."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Return a brief description of what this validator checks."""
        ...

    @abstractmethod
    def validate(self, skill_path: Path) -> ValidationResult:
        """Validate a skill or folder of skills.

        Args:
            skill_path: Path to skill directory or folder containing skills

        Returns:
            ValidationResult with pass/fail status and details
        """
        ...

    def _find_exact_child(self, directory: Path, filename: str) -> Path | None:
        """Return a child path whose on-disk basename exactly matches ``filename``."""
        try:
            for child in directory.iterdir():
                if child.is_file() and child.name == filename:
                    return child
        except OSError:
            return None
        return None

    def _find_skill_manifest(self, skill_path: Path) -> Path | None:
        """Locate the skill manifest, preferring canonical exact casing."""
        for name in SKILL_MANIFEST_VARIANTS:
            if manifest := self._find_exact_child(skill_path, name):
                return manifest
        return None

    def _is_lowercase_manifest(self, skill_path: Path) -> bool:
        """Check if the skill manifest uses non-canonical lowercase naming.

        Per agentskills.io spec, the canonical name is SKILL.md (uppercase).
        On case-sensitive filesystems (Linux), skill.md is a distinct file
        that won't be recognized by spec-compliant tooling.
        """
        canonical = self._find_exact_child(skill_path, "SKILL.md")
        lowercase = self._find_exact_child(skill_path, "skill.md")
        return lowercase is not None and canonical is None

    def _find_all_skills(self, root_path: Path) -> list[Path]:
        """Recursively find all skill directories containing SKILL.md files.

        Manifests beneath an excluded directory below ``root_path`` (e.g.
        ``evals/``, ``results/``, ``.versions/`` in :data:`SCAN_EXCLUDED_DIRS`)
        are skipped so that evaluation snapshots and version archives do not
        get scanned as live skills.
        """
        skill_dirs: set[Path] = set()
        for manifest_name in SKILL_MANIFEST_VARIANTS:
            for skill_md in root_path.rglob(manifest_name):
                if any(part in SCAN_EXCLUDED_DIRS for part in skill_md.relative_to(root_path).parts):
                    continue
                skill_dirs.add(skill_md.parent)
        return sorted(skill_dirs)

    def _is_skill_directory(self, path: Path) -> bool:
        """Check if path is a skill directory (contains SKILL.md)."""
        return self._find_skill_manifest(path) is not None

    @staticmethod
    def _member_labels(root: Path, members: list[Path]) -> dict[Path, str]:
        """Keep unique names short and qualify collisions consistently across checks."""
        counts = Counter(member.name for member in members)
        return {
            member: member.name if counts[member.name] == 1 else member.resolve().relative_to(root.resolve()).as_posix()
            for member in members
        }

    def _validate_folder_or_skill(
        self,
        skill_path: Path,
        single_skill_validator: Callable[[Path], ValidationResult],
        action_description: str,
        no_skills_fallback: bool = True,
    ) -> ValidationResult:
        """Template method for folder-level or single-skill validation.

        Eliminates duplicated folder detection logic across validators.

        Args:
            skill_path: Path to validate
            single_skill_validator: Function to validate a single skill
            action_description: Description for progress messages (e.g., "Scanning")
            no_skills_fallback: If True, validate folder directly when no skills found

        Returns:
            Aggregated ValidationResult for all skills
        """
        if self._is_skill_directory(skill_path):
            return single_skill_validator(skill_path)

        result = ValidationResult()
        skill_dirs = self._find_all_skills(skill_path)

        if not skill_dirs:
            if no_skills_fallback:
                result.add_warning(f"No skills found in {skill_path}. {action_description} folder directly.")
                return single_skill_validator(skill_path)
            result.add_error(f"No skills found in {skill_path}. Expected SKILL.md files in skill directories.")
            return result

        # Use structured success details
        result.add_success(
            check_name="skill_discovery",
            message=f"{action_description} {len(skill_dirs)} skill(s)",
            skill_count=len(skill_dirs),
        )

        labels = self._member_labels(skill_path, skill_dirs)
        for skill_dir in skill_dirs:
            skill_result = single_skill_validator(skill_dir)
            skill_name = labels[skill_dir]

            if skill_result.passed:
                result.summary.files_scanned += skill_result.summary.files_scanned
                # Collect detailed check information from the skill result
                check_details = [
                    {
                        "name": detail.check_name,
                        "description": detail.message,
                        "metadata": detail.metadata,
                    }
                    for detail in skill_result.success_details
                ]

                # A reviewed baseline suppressing findings must stay visible in
                # reports that show only this one-line summary.
                notes = [
                    detail.message
                    for detail in skill_result.success_details
                    if detail.check_name == "skillspector_baseline" or "suppressed_count" in detail.metadata
                ]
                # A policy that validate applies later can raise an advisory to
                # blocking, so a skill with advisories reports its pre-policy outcome.
                advisories = len(skill_result.findings)
                summary = (
                    f"No blocking findings before policy ({advisories} advisory finding(s) listed separately)"
                    if advisories
                    else "All checks passed"
                )
                result.add_success(
                    check_name=skill_name,
                    message=summary + (f"; {'; '.join(notes)}" if notes else ""),
                    checks=check_details,
                    total_checks=len(check_details),
                )
                # Advisories of a passing skill stay in the folder report,
                # named after the skill and located by its path under the
                # folder. Its successes are summarized above.
                skill_rel = skill_dir.relative_to(skill_path).as_posix()
                result.merge_advisories_with_prefix(skill_result, skill_name, skill_rel)
            else:
                result.merge_with_prefix(skill_result, skill_name)

            # Fail fast on CRITICAL findings (e.g., missing API keys). These are
            # typically configuration errors that affect all skills, so by
            # default we stop early. --continue-on-failure suppresses this so
            # every skill is still scanned and recorded.
            critical_findings = [
                f
                for f in skill_result.findings
                if f.severity == Severity.CRITICAL and f.check_name not in self._FAIL_FAST_EXEMPT_CHECKS
            ]
            if critical_findings and not _CONTINUE_ON_FAILURE.get():
                # Return early with just this critical finding
                return result

        return result
