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
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from skillevaluator.constants import SCAN_EXCLUDED_DIRS, SCAN_EXCLUDED_FILES, SKILL_MANIFEST_VARIANTS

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
    "shebang_suffix",
]

# When enabled (via ``run_validation`` honoring ``--continue-on-failure``),
# batch folder validation records every skill instead of stopping at the first
# CRITICAL finding. Defaults to SkillEvaluator's historical stop-on-critical behavior.
# ``None`` means no scope was entered: the command, such as ``pii-scan``, offers no
# ``--continue-on-failure``, so a stop does not suggest it.
_CONTINUE_ON_FAILURE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "skillevaluator_continue_on_failure", default=None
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


def shebang_suffix(path: Path) -> str:
    """Return ``.py`` or ``.sh`` for a regular file without an extension whose first line is a Python or shell
    shebang (see :func:`script_suffix`), else an empty string.

    Reads at most 256 bytes, and never opens a pipe, socket or device.
    """
    if path.suffix:
        return ""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return ""
        with path.open("rb") as handle:
            first_line = handle.read(_SHEBANG_READ_BYTES).decode("utf-8", errors="ignore").split("\n", 1)[0]
    except OSError:
        return ""
    return script_suffix(first_line)


def iter_scannable_files(
    root: Path,
    extensions: Iterable[str],
    excluded_dirs: Iterable[str] | None = None,
    excluded_files: Iterable[str] | None = None,
    *,
    include_shebang_scripts: bool = False,
    ignore_case_for: Iterable[str] = (),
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
        ignore_case_for: Extensions that match in any letter case (``.CSV`` for ``.csv``), unlike the others.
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
    any_case = tuple(ext.lower() for ext in ignore_case_for)

    if root.is_file():
        if matches_filesystem_name(root, excluded_basenames):
            return []
        by_extension = root.suffix in ext_set or root.suffix.lower() in any_case
        return [root] if by_extension or (include_shebang_scripts and shebang_suffix(root)) else []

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
            by_extension = name.endswith(suffixes) or name.lower().endswith(any_case)
            if not by_extension and not (include_shebang_scripts and not Path(name).suffix):
                continue
            candidate = base / name
            if matches_filesystem_name(candidate, excluded_basenames):
                continue
            if _is_outside_link(candidate, root):
                continue
            if by_extension or shebang_suffix(candidate):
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

    The first record is the header, and *accept* says which column headers are approved. A value is attributed to
    columns only on a record that fills one line, has as many fields as the header and is at most
    :attr:`MAX_RECORD_CHARS` characters long, and only when the header fills one line too and the ``csv`` module
    reads the file (it rejects a field over its size limit). A table in another delimiter can read as one column, or
    as several when a cell holds the file's own delimiter (``Last, First;Timestamp;Account`` in a ``.csv``). So a file
    of one column approves a header only as a single word, and no file approves a header cell that holds ``;``, ``|``
    or a tab, or a comma in a ``.tsv``, once its blanks are trimmed, even when it is quoted. Only those characters are
    recognized. A table split on another one (a colon, spaces) reads as one column, unless a name in its header
    holds a comma in a ``.csv``: the header then reads as several columns, and the cell that holds a timestamp or
    digest word is approved (``Last, First:Timestamp:Account``). So is a label that the comma of a table split on
    ``;``, ``|`` or a tab leaves in a cell of its own (``Account;Name, Timestamp``), because only a cell that holds a
    refused character is refused. In a ``.tsv`` these headers are one column, so they approve nothing. The first blank
    record ends the table: a later one has its own header, so no column approves a value after it, but its rows are
    still read cell by cell.
    """

    # Each question about a record searches it, so the cap keeps a row with many values from costing its width squared.
    MAX_RECORD_CHARS = 65_536

    def __init__(self, lines: list[str], delimiter: str, accept: Callable[[str], bool]) -> None:
        self._lines = lines
        self._delimiter = delimiter
        self._accept = accept
        self._header: list[str] | None = None
        self._approved: list[bool] = []
        self._spanning: set[int] = set()
        self._blank_from = 0

    def _read_structure(self) -> list[str]:
        """Find the header, the first blank record and the records that span lines."""
        self._header = []
        reader = csv.reader(self._lines, delimiter=self._delimiter)
        previous_end = 0
        try:
            for record_number, record in enumerate(reader):
                first, previous_end = previous_end + 1, reader.line_num
                if not "".join(record).strip():
                    self._blank_from = self._blank_from or first
                elif previous_end > first:
                    self._spanning.update(range(first, previous_end + 1))
                elif record_number == 0:
                    self._header = record
        except csv.Error:
            self._header = []
        # A header cell with one of these is not one label. A comma is refused only in a file that does not split on it,
        # where it shows a table split on a comma; in a .csv a quoted comma is a name (``"Timestamp, UTC"``).
        refused = ";|\t" if self._delimiter == "," else ",;|\t"
        self._approved = [
            self._accept(name)
            and not any(char in name.strip() for char in refused)
            and (len(self._header) > 1 or re.fullmatch(r"\w+", name.strip()) is not None)
            for name in self._header
        ]
        return self._header

    def _fields_of(self, line_number: int) -> tuple[str, str] | None:
        """Return the fields of line *line_number* under approved headers and under the others, or None.

        Each part joins its fields with a line break, which no field holds because a line has none. None means the
        line has no attribution.
        """
        header = self._header if self._header is not None else self._read_structure()
        line = self._lines[line_number - 1]
        if not header or len(line) > self.MAX_RECORD_CHARS or line_number in self._spanning:
            return None
        try:
            record = next(csv.reader([line], delimiter=self._delimiter))
        except csv.Error:
            return None
        if len(record) != len(header):
            return None
        after_blank = self._blank_from and line_number >= self._blank_from
        pairs = [(ok and not after_blank, f) for ok, f in zip(self._approved, record, strict=True)]
        return "\n".join(f for ok, f in pairs if ok), "\n".join(f for ok, f in pairs if not ok)

    def fields_without(self, line_number: int, phrases: list[str]) -> str | None:
        """Return the fields of line *line_number* with none of *phrases*, one per line, or None without attribution."""
        fields = self._fields_of(line_number)
        return fields and "\n".join(f for part in fields for f in part.split("\n") if not any(p in f for p in phrases))

    def cell_matches(
        self, regex: re.Pattern[str], line_number: int, line: str, matches: list[re.Match[str]]
    ) -> list[re.Match[str]]:
        """Return the card or phone *matches* on line *line_number* that are not left out of the report.

        Left out: a match whose fields all have approved headers, and a signed fraction such as ``+0.3741`` (no
        country calling code starts with 0). In an attributed row a match that spans cells (the phone pattern reads
        ``+14155550123``, a tab and ``42`` as one number) is replaced by what the pattern finds in each cell up to its
        last one. A row without attribution keeps its matches whole.
        """
        fields = self._fields_of(line_number)
        approved, other = fields or ("", "")
        found, resume = [], 0
        for match in matches:
            value, start = match.group(), max(match.start(), resume)
            if match.end() <= resume:
                continue
            if fields and self._delimiter in value and not any(value in part for part in fields):
                resume = (line + self._delimiter).find(self._delimiter, match.end())
                for cell in line[start:resume].split(self._delimiter):
                    found.extend(regex.finditer(line, start, start + len(cell)))
                    start += len(cell) + len(self._delimiter)
            else:
                found.append(match)
        return [
            m
            for m in found
            if not (re.fullmatch(r"\+0\.\d+", m.group()) or (m.group() in approved and m.group() not in other))
        ]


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
        for index, skill_dir in enumerate(skill_dirs):
            skill_result = single_skill_validator(skill_dir)
            skill_name = labels[skill_dir]
            skill_rel = skill_dir.relative_to(skill_path).as_posix()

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
                result.merge_advisories_with_prefix(skill_result, skill_name, skill_rel)
            else:
                result.merge_with_prefix(skill_result, skill_name, skill_path=skill_rel)

            # Fail fast on CRITICAL findings (e.g., missing API keys). These are
            # typically configuration errors that affect all skills, so by
            # default we stop early. --continue-on-failure suppresses this so
            # every skill is still scanned and recorded.
            critical_findings = [
                f
                for f in skill_result.findings
                if f.severity == Severity.CRITICAL and f.check_name not in self._FAIL_FAST_EXEMPT_CHECKS
            ]
            if critical_findings and index + 1 < len(skill_dirs) and not _CONTINUE_ON_FAILURE.get():
                # The stop reads severities before a policy or LLM verification
                # changes them. The skills it leaves unchecked make the scan
                # incomplete, which still fails the result when that finding is
                # later lowered, and the error that names them is kept. It starts
                # with the scan's name, which reporters match to attach it.
                result.mark_scan_incomplete("catalog traversal")
                unchecked = [labels[later] for later in skill_dirs[index + 1 :]]
                shown = ", ".join(unchecked[:5]) + (f" and {len(unchecked) - 5} more" if len(unchecked) > 5 else "")
                offers_flag = _CONTINUE_ON_FAILURE.get() is False
                hint = " Use --continue-on-failure to check every skill." if offers_flag else ""
                result.add_error(
                    f"Catalog traversal stopped at a finding the check raised as CRITICAL in {skill_name}; "
                    f"{len(unchecked)} more skill(s) not checked: {shown}.{hint}"
                )
                return result

        return result
