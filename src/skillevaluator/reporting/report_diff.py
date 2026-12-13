# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two SkillEvaluator JSON reports by stable finding identity.

A finding is the same finding when its ``finding_id`` matches. A location is
the same location when its ``occurrence_id`` matches too, so a check that
spreads to another file is new at that location and unchanged where it
already was. Locations left over after that pair by file within the same
finding, first on the same line and then in line order, so a finding whose
line moved stays unchanged and an extra location in that file is new. Absolute paths written from two
different checkout directories pair after the checkout prefix is removed;
that prefix comes from the reports' absolute ``target_path`` values, from
where a shared relative ``target_path`` sits in each report's paths, or else
from where ``SKILL.md`` sits in each report, and paths stay as written when
neither establishes it. A catalog member label such as ``[alpha] `` is kept
and only the path after it is rewritten. A member whose label is qualified
because another member now shares its folder name still pairs by that path,
when the qualified label's folders hold the path the other report wrote.
Severity on a location comes from the report's covered per-validator findings
(falling back to the group severity when per-validator findings are absent), so
an uncovered validator cannot raise a comparable location's severity. Severity
is not part of finding identity, so a matched location whose severity rose
stays unchanged and is also recorded in ``changed``. Findings
whose validators did not run (or were cleanly skipped) in the other report are
excluded from comparison with a coverage warning. When no validator ran in both
reports, nothing is comparable and ``comparable`` is false. When both reports
list skill names in their top-level ``skills`` array and share no name,
``skills_warning`` is set and ``same_skills`` is false. Skill names are display
names taken from folder or file names, so this only warns: a skill renamed or
checked out under another folder name, or a plain folder whose findings moved
to another file, still compares.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from skillevaluator.models.result import Finding
from skillevaluator.reporting.finding_summary import _SEVERITY_ORDER
from skillevaluator.skillspector_provenance import sanitize_skillspector_llm_provenance
from skillevaluator.utils.rich_markup import strip_terminal_controls
from skillevaluator.utils.structured_data import load_bounded_json, read_bounded_file

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.console import Console

# Same byte cap as the dashboard's JSON reader. The parse limits follow that
# cap rather than the 64 KiB manifest defaults: a Tier 3 report can carry a
# longer string (its text budget is 2 MiB). Nesting depth stays at the default.
_MAX_REPORT_BYTES = 16 * 1024 * 1024
# Maximum skill names shown per report side in the different-skills warning.
_MAX_SKILL_NAMES_IN_WARNING = 5
# POSIX root or a Windows drive, after backslashes become "/".
_ABSOLUTE_PATH_RE = re.compile(r"^(?:/|[A-Za-z]:/)")
# Evidence that a path is Windows syntax: a drive (``C:\`` or ``C:/``) or a UNC
# share (``\\server``). Only those paths have backslashes read as separators;
# on POSIX a backslash is a legal filename character.
_WINDOWS_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\)")


class ReportDiffError(ValueError):
    """The path is not a readable SkillEvaluator JSON report."""


@dataclass(frozen=True, slots=True)
class DiffOccurrence:
    """One finding location that was added or removed between two reports."""

    finding_id: str
    occurrence_id: str
    severity: str
    category: str
    check_name: str
    message: str
    file_path: str | None
    line_number: int | None
    suggestion: str | None
    member_location: tuple[str, str | None] | None = None
    windows_paths: bool = False
    legacy_member_location: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class SeverityChange:
    """One unchanged finding location whose severity rose in the new report."""

    finding_id: str
    occurrence_id: str
    base_severity: str
    new_severity: str
    category: str
    check_name: str
    message: str
    file_path: str | None
    line_number: int | None
    suggestion: str | None


@dataclass(frozen=True, slots=True)
class SkillScoreDelta:
    """One skill's quality score in the base report and the new report."""

    name: str
    base_score: float | None
    new_score: float | None


@dataclass(frozen=True, slots=True)
class ReportDiff:
    """New, fixed, and severity-raised locations, plus per-skill quality movement."""

    new: tuple[DiffOccurrence, ...]
    fixed: tuple[DiffOccurrence, ...]
    unchanged_count: int
    skills: tuple[SkillScoreDelta, ...]
    version_warning: str | None
    score_warning: str | None = None
    coverage_warning: str | None = None
    skills_warning: str | None = None
    # False when both reports list the validators they ran and none ran in
    # both, so every finding was excluded and nothing was compared.
    comparable: bool = True
    # False when both reports list skill names and none appears in both.
    same_skills: bool = True
    changed: tuple[SeverityChange, ...] = ()
    quality_config_warning: str | None = None

    @property
    def warnings(self) -> tuple[str, ...]:
        """Warnings shown in both report formats."""
        return tuple(
            warning
            for warning in (
                self.version_warning,
                self.score_warning,
                self.coverage_warning,
                self.skills_warning,
                self.quality_config_warning,
            )
            if warning
        )


def load_report(path: Path | str) -> dict[str, Any]:
    """Read one JSON report, or raise ``ReportDiffError`` with a one-line reason."""
    source = Path(path)
    try:
        raw = read_bounded_file(source, max_bytes=_MAX_REPORT_BYTES)
    except OSError as exc:
        raise ReportDiffError(f"cannot read report {source}: {_one_line(exc.strerror or str(exc))}") from exc
    except ValueError as exc:
        raise ReportDiffError(f"cannot read report {source}: {_one_line(str(exc))}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ReportDiffError(f"cannot read report {source}: not UTF-8") from exc
    try:
        data = load_bounded_json(
            text,
            max_tokens=_MAX_REPORT_BYTES,
            max_collection_items=_MAX_REPORT_BYTES,
            max_nodes=_MAX_REPORT_BYTES,
            max_string_chars=_MAX_REPORT_BYTES,
            unique_keys=True,
        )
    except ValueError as exc:
        raise ReportDiffError(f"cannot read report {source}: {_one_line(str(exc))}") from exc
    if not isinstance(data, dict) or "version" not in data or not isinstance(data.get("finding_groups"), list):
        raise ReportDiffError(f"not a SkillEvaluator JSON report: {source}")
    reason = _incomplete_reason(data)
    if reason:
        raise ReportDiffError(f"report {source} is incomplete: {reason}")
    return data


def _incomplete_reason(report: dict[str, Any]) -> str | None:
    """Why the report cannot stand for a finished scan, or ``None``.

    A scan that did not finish lists fewer findings than the skill has, so
    diffing it would show findings as fixed. That is any scan in
    ``incomplete_scans``, a rubric run whose judging failed, a Tier 3 run
    that did not succeed, a report or result whose status is ``incomplete``
    (an inconclusive Tier 3 verdict, for one), a quality result that ran
    but has no score, or a catalog quality result with members it could not
    score (``quality_unscored``).
    """
    scans = [str(item) for item in _list(report.get("incomplete_scans"))]
    rows = [row for row in _list(report.get("results")) if isinstance(row, dict)]
    for row in rows:
        scans.extend(str(item) for item in _list(row.get("incomplete_scans")))
    if scans:
        return "scan did not finish: " + ", ".join(_one_line(item) for item in dict.fromkeys(scans))
    # A failed rubric run, including a catalog run where any member failed,
    # replaces its criterion findings with one failure finding.
    if any(_rubric_failed(item) for item in (report, *rows)):
        return "rubric evaluation did not finish"
    # A Tier 3 run that failed need not list itself in ``incomplete_scans``,
    # and its findings are missing all the same.
    if any(_tier3_failed(item) for item in (report, *rows)):
        return "Tier 3 evaluation did not finish"
    # An inconclusive Tier 3 verdict, or any result the run itself rated
    # incomplete, lacks evidence without naming a scan in incomplete_scans.
    if report.get("overall_status") == "incomplete" or any(row.get("status") == "incomplete" for row in rows):
        return "a result is incomplete"
    for row in rows:
        validator = row.get("validator")
        if validator is not None and not isinstance(validator, str):
            raise ReportDiffError("not a SkillEvaluator JSON report: result validator must be a string")
        if validator in _QUALITY_VALIDATORS and not _is_skipped_result(row) and not _has_score(row.get("quality")):
            return "quality scoring did not produce a score"
        if "quality_unscored" in row:
            unscored = row["quality_unscored"]
            if not isinstance(unscored, list) or not unscored or any(not isinstance(item, str) for item in unscored):
                raise ReportDiffError(
                    "not a SkillEvaluator JSON report: quality_unscored must be a non-empty list of strings"
                )
            return "quality scoring did not produce a score for: " + ", ".join(_one_line(item) for item in unscored)
    return None


def _rubric_failed(item: dict[str, Any]) -> bool:
    rubric = item.get("rubric_eval")
    return isinstance(rubric, dict) and rubric.get("execution_status") == "failed"


# ``QualityScoreValidator`` names its results ``QUALITY``; plugin validation
# renames them to the validator's display name.
_QUALITY_VALIDATORS = frozenset({"QUALITY", "Quality Score (4-Dimension Analysis)"})


def _validator_key(name: str) -> str:
    """One coverage key per validator, so both quality result names compare equal."""
    return "QUALITY" if name in _QUALITY_VALIDATORS else name


_TIER3_FINISHED_STATUSES = frozenset({"succeeded", "skipped", "not_applicable"})
# A missing or unusable task source is a deterministic finding: the same skill
# gives the same finding on every run, so it is a complete result whatever the
# status says.
_TIER3_DETERMINISTIC_REASONS = frozenset({"eval_dataset_required"})


def _tier3_failed(item: dict[str, Any]) -> bool:
    """Whether ``item`` carries a Tier 3 payload whose live run did not finish.

    A run that succeeded, whatever its verdict, a skip, a not-applicable run
    and a task-source finding are complete; ``failed``, ``incomplete``,
    ``unknown``, any other value and a missing status are not. A status or
    reason that is not a string is malformed input, so it raises
    ``ReportDiffError`` instead of a ``TypeError`` from set membership.
    """
    tier3 = item.get("tier3")
    if not isinstance(tier3, dict):
        return False
    reason, status = tier3.get("reason_code"), tier3.get("execution_status")
    for key, value in (("reason_code", reason), ("execution_status", status)):
        if value is not None and not isinstance(value, str):
            raise ReportDiffError(f"not a SkillEvaluator JSON report: tier3 {key} must be a string")
    if reason in _TIER3_DETERMINISTIC_REASONS:
        return False
    return status not in _TIER3_FINISHED_STATUSES


def _has_score(quality: object) -> bool:
    return isinstance(quality, dict) and _finite_number(quality.get("overall_score")) is not None


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def diff_reports(base: dict[str, Any], new: dict[str, Any]) -> ReportDiff:
    """Return locations added or removed, and quality scores paired per skill."""
    split_llm = not (_has_legacy_llm(base) or _has_legacy_llm(new))
    base_coverage = _covered_validators(base, split_llm)
    new_coverage = _covered_validators(new, split_llm)
    base_locations, base_validators = _index_occurrences(base, "base", new_coverage, split_llm)
    new_locations, new_validators = _index_occurrences(new, "new", base_coverage, split_llm)
    covered_base = {
        key: item for key, item in base_locations.items() if _is_covered(base_validators[key], new_coverage)
    }
    covered_new = {key: item for key, item in new_locations.items() if _is_covered(new_validators[key], base_coverage)}
    exact = {
        key
        for key in covered_base.keys() & covered_new.keys()
        if _location_key(covered_base[key]) == _location_key(covered_new[key])
    }
    added, removed, moved_pairs = _pair_by_file(
        [covered_base[key] for key in covered_base.keys() - exact],
        [covered_new[key] for key in covered_new.keys() - exact],
        _checkout_rewrite(base, new, list(base_locations.values()), list(new_locations.values())),
    )
    matched_pairs = [(covered_base[key], covered_new[key]) for key in exact] + moved_pairs
    changed = [
        _severity_change(base_item, new_item)
        for base_item, new_item in matched_pairs
        if _severity_rank(new_item.severity) > _severity_rank(base_item.severity)
    ]
    skills, ambiguous = _pair_scores(_skill_scores(base), _skill_scores(new))
    score_warning = None
    if ambiguous:
        names = ", ".join(_one_line(name) for name in sorted(ambiguous))
        score_warning = f"warning: more than one skill is named {names}; their quality scores are not compared"
    skills_warning = _skills_warning(_report_skill_names(base), _report_skill_names(new))
    return ReportDiff(
        new=tuple(sorted(added, key=_sort_key)),
        fixed=tuple(sorted(removed, key=_sort_key)),
        changed=tuple(sorted(changed, key=_changed_sort_key)),
        unchanged_count=len(matched_pairs),
        skills=skills,
        version_warning=_version_warning(base, new),
        score_warning=score_warning,
        coverage_warning=_coverage_warning(base_coverage, new_coverage),
        skills_warning=skills_warning,
        quality_config_warning=_quality_config_warning(base, new),
        comparable=base_coverage is None or new_coverage is None or bool(base_coverage & new_coverage),
        same_skills=skills_warning is None,
    )


def _pair_by_file(
    base: list[DiffOccurrence],
    new: list[DiffOccurrence],
    rewrite: tuple[tuple[str, ...], tuple[str, ...]] | None,
) -> tuple[list[DiffOccurrence], list[DiffOccurrence], list[tuple[DiffOccurrence, DiffOccurrence]]]:
    """Pair locations that did not match by ID on finding and file, in line order.

    ``rewrite`` maps the base checkout prefix onto the new one. Locations pair
    first with their catalog member label, then by the label's short name and
    path: a catalog qualifies a member's label (``[helper]`` becomes
    ``[team-a/helper]``) once another member shares its folder name, and the
    absolute path after the label still names the same member. That fallback
    only pairs a label with one that ends in it when the longer label's folders
    hold the other report's path as written (see ``_relabelled``), so a
    ``SKILL.md`` vote that maps ``team-a`` onto ``team-b`` cannot pair
    ``[team-a/helper]`` with ``[team-b/helper]``. A different member's label
    never pairs. Returns the new locations, the fixed locations, and the
    matched ``(base, new)`` pairs.
    """
    left_base, left_new, paired = _pair_on(
        base, new, lambda item: _location_key(item, rewrite), _location_key
    )
    legacy_base = [item for item in left_base if item.member_location is None]
    legacy_new = [item for item in left_new if item.member_location is None]
    known_base = [item for item in left_base if item.member_location is not None]
    known_new = [item for item in left_new if item.member_location is not None]
    legacy_base, legacy_new, relabelled = _pair_by_label(legacy_base, legacy_new, rewrite)
    paired.extend(relabelled)
    # When only one report retains member identity, its absolute labeled
    # paths can still pair with older reports using the display labels.
    known_base, legacy_new, relabelled = _pair_by_label(known_base, legacy_new, rewrite)
    paired.extend(relabelled)
    legacy_base, known_new, relabelled = _pair_by_label(legacy_base, known_new, rewrite)
    paired.extend(relabelled)
    legacy_base, known_new, relative = _pair_legacy_relative_members(legacy_base, known_new)
    paired.extend(relative)
    legacy_new, known_base, relative = _pair_legacy_relative_members(legacy_new, known_base)
    paired.extend((old, new) for new, old in relative)
    return legacy_new + known_new, legacy_base + known_base, paired


def _pair_by_label(
    base: list[DiffOccurrence],
    new: list[DiffOccurrence],
    rewrite: tuple[tuple[str, ...], tuple[str, ...]] | None,
) -> tuple[list[DiffOccurrence], list[DiffOccurrence], list[tuple[DiffOccurrence, DiffOccurrence]]]:
    """Pair a catalog artifact using its absolute path and compatible display labels."""
    if not base or not new:
        return base, new, []

    base_keys: dict[int, tuple[Any, ...]] = {}
    new_keys: dict[int, tuple[Any, ...]] = {}
    for items, keys, path_rewrite in ((base, base_keys, rewrite), (new, new_keys, None)):
        for item in items:
            label, path = _split_label(item.file_path)
            keys[id(item)] = (item.finding_id, label, _rewritten(path, path_rewrite))

    # Each leftover new label, under its short-name key, so a base location
    # can take the one new label it is a relabelling of.
    new_labels: defaultdict[tuple[Any, ...], set[str]] = defaultdict(set)
    for item in new:
        key = new_keys[id(item)]
        if key[1]:
            new_labels[_unlabelled(key)].add(key[1])

    def relabelled_key(item: DiffOccurrence) -> tuple[Any, ...]:
        finding_id, label, path = base_keys[id(item)]
        if not label:
            return (id(item),)
        written = _split_label(item.file_path)[1]
        matches = [
            other
            for other in new_labels.get(_unlabelled(base_keys[id(item)]), ())
            if _relabelled(label, written, other, path)
        ]
        # No match, or more than one, leaves the location unpaired.
        if label in matches:
            return (finding_id, label, path)
        return (finding_id, matches[0], path) if len(matches) == 1 else (id(item),)

    return _pair_on(base, new, relabelled_key, lambda item: new_keys[id(item)])


def _pair_legacy_relative_members(
    legacy: list[DiffOccurrence], known: list[DiffOccurrence]
) -> tuple[list[DiffOccurrence], list[DiffOccurrence], list[tuple[DiffOccurrence, DiffOccurrence]]]:
    """Pair an older relative catalog artifact when its label selects one known member."""
    if not legacy or not known:
        return legacy, known, []

    members: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)
    for item in known:
        finding_id, member, artifact, _ = _location_key(item)
        if artifact is None or _is_absolute(artifact):
            continue
        for label in {member, member.rsplit("/", 1)[-1]}:
            members[(finding_id, label, artifact)].add(member)

    def legacy_key(item: DiffOccurrence) -> tuple[Any, ...]:
        if item.legacy_member_location is not None:
            finding_id, prefix, artifact, _ = _location_key(item)
            if artifact is not None:
                label = "/".join(_label_names(prefix))
                candidates = members.get((finding_id, label, artifact))
                if candidates and len(candidates) == 1:
                    return (finding_id, next(iter(candidates)), artifact, True)
        return (id(item),)

    return _pair_on(legacy, known, legacy_key, _location_key)


def _location_key(
    item: DiffOccurrence, rewrite: tuple[tuple[str, ...], tuple[str, ...]] | None = None
) -> tuple[str, str, str | None, bool]:
    """Identify an artifact independently of occurrence-ID spelling and catalog display text."""
    label, path = item.member_location or item.legacy_member_location or _split_label(item.file_path)
    path = _slashed(path, windows_paths=item.windows_paths)
    return (item.finding_id, label, _rewritten(path, rewrite), item.member_location is not None)


def _unlabelled(key: tuple[str, str, str | None]) -> tuple[Any, ...]:
    """The pairing key with each member label cut to its short name.

    A qualified label (``[team-a/helper]``) and the short label it replaced
    (``[helper]``) share the short name, so they pair on the same path, while
    an unrelated label (``[beta]`` against ``[alpha]``) stays distinct.
    """
    finding_id, label, path = key
    if not label:
        return key
    names = tuple(part.rsplit("/", 1)[-1] for part in _label_names(label))
    return (finding_id, *names, path)


def _label_names(label: str) -> list[str]:
    """The member names in a label run such as ``[alpha] [team-a/helper] ``."""
    return label[1:-2].split("] [")


def _relabelled(base_label: str, base_path: str | None, new_label: str, new_path: str | None) -> bool:
    """Whether two different labels on one member are its short and qualified forms.

    Each stacked name must match, or one must be the trailing folders of the
    other (``helper`` and ``team-a/helper``) with the longer one's folders
    holding the path written in the report that carries the shorter name. A
    checkout rewrite can make two members' paths equal, so the path as written
    is what shows the shorter label really names that member.
    """
    if not base_label or not new_label:
        return False
    base_names, new_names = _label_names(base_label), _label_names(new_label)
    if len(base_names) != len(new_names):
        return False
    for old, current in zip(base_names, new_names, strict=True):
        if old == current:
            continue
        old_parts, new_parts = tuple(old.split("/")), tuple(current.split("/"))
        if len(old_parts) < len(new_parts):
            short, long, path = old_parts, new_parts, base_path
        elif len(new_parts) < len(old_parts):
            short, long, path = new_parts, old_parts, new_path
        else:
            return False
        if long[-len(short) :] != short or not _sits_in(long, path):
            return False
    return True


def _sits_in(folders: tuple[str, ...], path: str | None) -> bool:
    """Whether ``folders`` appear in order as consecutive folders of ``path``."""
    if path is None:
        return False
    parts = PurePosixPath(path).parts[:-1]
    size = len(folders)
    return any(parts[start : start + size] == folders for start in range(len(parts) - size + 1))


def _pair_on(
    base: list[DiffOccurrence],
    new: list[DiffOccurrence],
    base_key: Callable[[DiffOccurrence], tuple[Any, ...]],
    new_key: Callable[[DiffOccurrence], tuple[Any, ...]],
) -> tuple[list[DiffOccurrence], list[DiffOccurrence], list[tuple[DiffOccurrence, DiffOccurrence]]]:
    """Pair locations sharing a key, same line first and then in line order.

    Returns the unpaired base locations, the unpaired new locations, and the
    matched ``(base, new)`` pairs.
    """
    base_by_file: dict[tuple[Any, ...], list[DiffOccurrence]] = defaultdict(list)
    new_by_file: dict[tuple[Any, ...], list[DiffOccurrence]] = defaultdict(list)
    for item in base:
        base_by_file[base_key(item)].append(item)
    for item in new:
        new_by_file[new_key(item)].append(item)
    left_base: list[DiffOccurrence] = []
    left_new: list[DiffOccurrence] = []
    pairs: list[tuple[DiffOccurrence, DiffOccurrence]] = []
    for key in base_by_file.keys() | new_by_file.keys():
        old_rows, new_rows, same_line = _pair_same_line(base_by_file.get(key, []), new_by_file.get(key, []))
        pairs.extend(same_line)
        count = min(len(old_rows), len(new_rows))
        pairs.extend(zip(old_rows[:count], new_rows[:count], strict=True))
        left_base.extend(old_rows[count:])
        left_new.extend(new_rows[count:])
    return left_base, left_new, pairs


def _pair_same_line(
    base: list[DiffOccurrence], new: list[DiffOccurrence]
) -> tuple[list[DiffOccurrence], list[DiffOccurrence], list[tuple[DiffOccurrence, DiffOccurrence]]]:
    """Pair locations on the same line first, so a checkout change keeps exact matches.

    Returns the unpaired base and new locations in line order, and the matched
    ``(base, new)`` pairs. Locations without a line number are left for the
    line-order pass.
    """
    old_rows = sorted(base, key=_line_key)
    new_rows = sorted(new, key=_line_key)
    waiting: dict[int, list[DiffOccurrence]] = defaultdict(list)
    for item in old_rows:
        if item.line_number is not None:
            waiting[item.line_number].append(item)
    matched: set[int] = set()
    pairs: list[tuple[DiffOccurrence, DiffOccurrence]] = []
    left_new: list[DiffOccurrence] = []
    for item in new_rows:
        candidates = waiting.get(item.line_number) if item.line_number is not None else None
        if candidates:
            base_item = candidates.pop(0)
            matched.add(id(base_item))
            pairs.append((base_item, item))
        else:
            left_new.append(item)
    left_old = [item for item in old_rows if id(item) not in matched]
    return left_old, left_new, pairs


def _checkout_rewrite(
    base_report: dict[str, Any],
    new_report: dict[str, Any],
    base: list[DiffOccurrence],
    new: list[DiffOccurrence],
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The checkout prefix change between two reports with absolute paths.

    ``quality-check`` writes absolute paths, so the same skill scanned from
    ``/work/base`` and ``/work/new`` shares no path. When both reports record
    an absolute ``target_path``, those are the two scan roots. When both record
    the same relative path or URL, it is located in the finding paths (see
    ``_located_roots``); a root located at the same place in both means no
    rewrite. Otherwise the change is read from ``SKILL.md`` paths only: ``SKILL.md`` marks a skill
    root, while any other file can move inside the skill between two scans.
    When the two reports share no absolute path, each base ``SKILL.md`` path
    votes for the one new ``SKILL.md`` path that shares its longest trailing
    parts (at least the skill folder and ``SKILL.md``, never the whole path);
    ambiguous or unmatched paths cast no vote. The prefix pair with the most
    votes wins; a tie, or no votes, means no rewrite, so a finding that moved
    between two other files stays new in one and fixed in the other.
    """
    base_root = _report_target(base_report)
    new_root = _report_target(new_report)
    base_paths = {path for path in (_split_label(item.file_path)[1] for item in base) if _is_absolute(path)}
    new_paths = {path for path in (_split_label(item.file_path)[1] for item in new) if _is_absolute(path)}
    if _is_absolute(base_root) and _is_absolute(new_root):
        base_kind = _target_kind(base_report, base_root, base_paths)
        new_kind = _target_kind(new_report, new_root, new_paths)
        if (
            (base_kind is None or new_kind is None)
            and "directory" in (base_kind, new_kind)
            and _target_findings(base_root, base) & _target_findings(new_root, new)
        ):
            # Legacy reports may have lost their last descendant finding. An
            # unchanged finding at both targets links the ambiguous side to
            # the one for which directory evidence is available.
            base_kind = new_kind = "directory"
        old_root = _scan_root_parts(base_root, base_paths, base_kind)
        current_root = _scan_root_parts(new_root, new_paths, new_kind)
        return None if old_root == current_root else (old_root, current_root)
    if not base_paths or not new_paths or base_paths & new_paths:
        return None
    located = _located_roots(base_root, new_root, base_paths, new_paths)
    if located is not None:
        return None if located[0] == located[1] else located
    # A trie over reversed path parts: the node ``shared`` levels down holds
    # every new SKILL.md path ending in those parts, so the index and each
    # lookup cost one step per part instead of one tuple per suffix.
    trie = _SuffixNode()
    for path in new_paths:
        if not _is_skill_file(path):
            continue
        candidate = PurePosixPath(path).parts
        node = trie
        for shared in range(1, len(candidate)):
            node = node.children.setdefault(candidate[-shared], _SuffixNode())
            if shared >= 2:
                node.count += 1
                if node.candidate is None:
                    node.candidate = candidate
    votes: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
    for path in base_paths:
        if not _is_skill_file(path):
            continue
        old = PurePosixPath(path).parts
        node, deepest, deepest_shared = trie, None, 0
        for shared in range(1, len(old)):
            child = node.children.get(old[-shared])
            if child is None:
                break
            node = child
            if shared >= 2 and node.count:
                deepest, deepest_shared = node, shared
        if deepest is not None and deepest.count == 1 and deepest.candidate is not None:
            votes[(old[:-deepest_shared], deepest.candidate[:-deepest_shared])] += 1
    ranked = votes.most_common(2)
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


_SELF_PATHS = frozenset({".", "./"})


def _target_kind(report: dict[str, Any], target: str, paths: set[str]) -> str | None:
    kind = report.get("target_kind")
    if isinstance(kind, str) and kind in {"file", "directory"}:
        return kind
    prefix = target.rstrip("/") + "/"
    return "directory" if any(path.startswith(prefix) for path in paths) else None


def _target_findings(target: str, findings: list[DiffOccurrence]) -> set[str]:
    return {item.finding_id for item in findings if _split_label(item.file_path)[1] == target}


def _scan_root_parts(target: str, paths: set[str], kind: str | None) -> tuple[str, ...]:
    """The directory a scan's absolute ``target_path`` roots its findings in.

    A standalone scan can target one file. Its parent directory is then the
    root, so the filename stays part of each finding path and a finding that
    moved to another file is not paired back. For a legacy report without
    directory evidence, a finding at the target or a filename suffix is
    treated as a file.
    """
    parts = PurePosixPath(target).parts
    if len(parts) > 1 and (kind == "file" or (kind is None and (target in paths or PurePosixPath(target).suffix))):
        return parts[:-1]
    return parts


class _SuffixNode:
    """One level of the reversed-part trie that pairs SKILL.md paths."""

    __slots__ = ("candidate", "children", "count")

    def __init__(self) -> None:
        self.children: dict[str, _SuffixNode] = {}
        self.count = 0
        self.candidate: tuple[str, ...] | None = None


def _located_roots(
    base_target: str, new_target: str, base_paths: set[str], new_paths: set[str]
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Scan roots found by locating a shared relative ``target_path`` in finding paths.

    ``validate`` in a Git clone records a remote URL, and ``tier1`` and
    ``tier2`` record the path as typed, so two scans of one skill from two
    directories carry the same non-absolute ``target_path``. Its trailing parts
    (the decoded URL path for a URL) name the scanned folder. The longest trailing run
    that every finding path of a report contains at exactly one shared prefix
    gives that report's root, returned even when the two are equal; with no
    such run in either report, no root.
    Runs longer than the shallowest finding path less two are skipped, so a
    deep ``target_path`` costs no more than the finding paths allow, and the
    whole search is linear in the total number of path parts (see
    ``_RootSearch``).
    """
    base_parts, new_parts = _target_parts(base_target), _target_parts(new_target)
    if ".." in base_parts or ".." in new_parts or not base_paths or not new_paths:
        return None
    shared: list[str] = []
    for old, current in zip(reversed(base_parts), reversed(new_parts), strict=False):
        if old != current:
            break
        shared.append(old)
    if not shared:
        return None
    # A match needs a part before and after the suffix in every finding path,
    # so a suffix longer than the shallowest path less two can never match.
    longest = min(len(PurePosixPath(path).parts) for path in base_paths | new_paths) - 2
    largest = min(len(shared), longest)
    if largest < 1:
        return None
    suffix = tuple(reversed(shared[:largest]))
    prefixes: dict[tuple[int, str], int] = {}
    old, new = _RootSearch(suffix, base_paths, prefixes), _RootSearch(suffix, new_paths, prefixes)
    for size in range(largest, 0, -1):
        old.grow(size)
        new.grow(size)
        old_root, new_root = old.root(), new.root()
        if old_root is not None and new_root is not None:
            return old_root, new_root
    return None


def _target_parts(target: str) -> tuple[str, ...]:
    """Path components of a target, including those recorded in Git report URLs."""
    if "://" in target:
        try:
            target = unquote(urlsplit(target).path)
        except ValueError:
            return ()
    return tuple(part for part in PurePosixPath(target).parts if part not in ("/", ".", "//"))


class _RootSearch:
    """The roots that every path of one report shares for a shrinking suffix.

    A root for a suffix of ``size`` parts is the prefix of a path that ends
    where the suffix does, with at least one part before the suffix and one
    after it. ``ends[e]``, from a Z-function over the reversed parts, is how
    many trailing parts of ``suffix`` the path matches ending at part ``e``, so
    that end serves every size up to ``min(ends[e], e - 1)``. Prefixes are
    numbered through ``prefixes``, a trie shared by both reports, so equal
    roots compare as equal numbers and none is copied until one is returned.
    Each ``grow`` to a smaller size adds only the ends that size opens.
    """

    def __init__(self, suffix: tuple[str, ...], paths: set[str], prefixes: dict[tuple[int, str], int]) -> None:
        self._parts = [PurePosixPath(path).parts for path in paths]
        self._by_size: dict[int, list[tuple[int, int, int]]] = {}
        for index, parts in enumerate(self._parts):
            node, ids = 0, [0]
            for part in parts:
                node = prefixes.setdefault((node, part), len(prefixes) + 1)
                ids.append(node)
            matched = _suffix_matches(suffix, parts)
            for end in range(2, len(parts)):
                size = min(matched[end], end - 1)
                if size:
                    self._by_size.setdefault(size, []).append((index, end, ids[end]))
        self._seen: list[set[int]] = [set() for _ in self._parts]
        self._count: dict[int, int] = {}
        self._where: dict[int, tuple[int, int]] = {}
        self._full: set[int] = set()

    def grow(self, size: int) -> None:
        for index, end, node in self._by_size.get(size, ()):
            if node in self._seen[index]:
                continue
            self._seen[index].add(node)
            self._where.setdefault(node, (index, end))
            self._count[node] = self._count.get(node, 0) + 1
            if self._count[node] == len(self._parts):
                self._full.add(node)

    def root(self) -> tuple[str, ...] | None:
        if len(self._full) != 1:
            return None
        index, end = self._where[next(iter(self._full))]
        return self._parts[index][:end]


def _suffix_matches(suffix: tuple[str, ...], parts: tuple[str, ...]) -> list[int]:
    """``result[e]``: how many trailing parts of ``suffix`` ``parts[:e]`` ends with.

    A Z-function over the reversed suffix, a separator and the reversed parts,
    so the cost is linear in both lengths.
    """
    text: list[object] = [*reversed(suffix), None, *reversed(parts)]
    z = [0] * len(text)
    left = right = 0
    for i in range(1, len(text)):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < len(text) and text[z[i]] == text[i + z[i]] and text[z[i]] is not None:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    offset, count = len(suffix) + 1, len(parts)
    return [0] + [z[offset + count - end] for end in range(1, count + 1)]


def _is_skill_file(path: str) -> bool:
    return PurePosixPath(path).name.lower() == "skill.md"


def _split_label(path: str | None) -> tuple[str, str | None]:
    """Split a catalog member label off an absolute path, with ``/`` separators.

    A catalog scan writes ``[alpha] /work/alpha/SKILL.md`` (nested members
    stack labels). Returns the label text and the path after it, or an empty
    label and the whole path when no absolute path follows a label. Backslashes
    become ``/`` only in a Windows path (see ``_slashed``).
    """
    if path is None:
        return "", None
    end = _label_end(path)
    rest = _slashed(path[end:])
    if end and _is_absolute(rest):
        return path[:end], rest
    return "", _slashed(path)


def _rewritten(path: str | None, rewrite: tuple[tuple[str, ...], tuple[str, ...]] | None) -> str | None:
    if path is None or rewrite is None or not _is_absolute(path):
        return path
    old_prefix, new_prefix = rewrite
    parts = PurePosixPath(path).parts
    if parts[: len(old_prefix)] != old_prefix:
        return path
    return str(PurePosixPath(*new_prefix, *parts[len(old_prefix) :]))


def _slashed(path: str | None, *, windows_paths: bool = False) -> str | None:
    """Use ``/`` separators in absolute Windows paths and Windows-relative paths."""
    if path is not None and (_WINDOWS_PATH_RE.match(path) or (windows_paths and not path.startswith("/"))):
        return path.replace("\\", "/")
    return path


def _report_target(report: dict[str, Any]) -> str:
    """A report's ``target_path`` with ``/`` separators when it is Windows syntax.

    An absolute Windows target carries a drive or share. A relative one such as
    ``skills\\alpha`` (``tier1`` records ``str(skill_path)``) does not, so it is
    read as Windows syntax when any finding path of the same report is.
    """
    target = _text(report.get("target_path"))
    if not target:
        return ""
    if _WINDOWS_PATH_RE.match(target) or (
        not target.startswith("/") and "\\" in target and _has_windows_path(report)
    ):
        return target.replace("\\", "/")
    return target


def _has_windows_path(report: dict[str, Any]) -> bool:
    """Whether any finding path in the report, after its labels, is a Windows path."""
    for group in _list(report.get("finding_groups")):
        if not isinstance(group, dict):
            continue
        for raw in _list(group.get("occurrences")):
            path = raw.get("file_path") if isinstance(raw, dict) else None
            if isinstance(path, str) and _WINDOWS_PATH_RE.match(path[_label_end(path) :]):
                return True
    return False


def _label_end(path: str) -> int:
    """Where the text after any leading catalog member labels starts.

    Walks the labels with an index so a path with many labels stays linear.
    """
    end = 0
    while path.startswith("[", end):
        close = path.find("] ", end)
        if close < 0:
            break
        end = close + 2
    return end


def _is_absolute(path: str | None) -> bool:
    return path is not None and _ABSOLUTE_PATH_RE.match(path) is not None


def _line_key(item: DiffOccurrence) -> tuple[int, str]:
    return (item.line_number if item.line_number is not None else -1, item.occurrence_id)


def reaches_threshold(severity: str, threshold: str) -> bool:
    """Whether ``severity`` is at or above ``threshold``.

    An unrecognized severity fails closed. ``info`` is below ``low``, so
    ``--fail-on-new`` with the default ``--min-severity low`` ignores
    informational findings.
    """
    floor = _SEVERITY_ORDER.get(threshold.strip().lower())
    if floor is None:
        raise ReportDiffError(f"unknown severity threshold: {threshold}")
    rank = _SEVERITY_ORDER.get(severity.strip().lower())
    if rank is None:
        return True
    return rank >= floor


def render_text(diff: ReportDiff, console: Console) -> None:
    """Print the human summary. Empty new, fixed, and changed sections are omitted."""
    for warning in diff.warnings:
        _print_line(console, warning, style="yellow")
    summary = f"Findings: {len(diff.new)} new, {len(diff.fixed)} fixed, {diff.unchanged_count} unchanged"
    if diff.changed:
        summary += f" ({len(diff.changed)} severity raised)"
    _print_line(console, summary)
    for skill in diff.skills:
        if skill.base_score is None or skill.new_score is None:
            continue
        delta = skill.new_score - skill.base_score
        _print_line(
            console,
            f"Quality: {skill.name} {_format_score(skill.base_score)} -> {_format_score(skill.new_score)} "
            f"({_format_score(delta, signed=True)})",
        )
    _print_section(console, "New", diff.new)
    _print_section(console, "Fixed", diff.fixed)
    _print_changed_section(console, diff.changed)


def render_json(diff: ReportDiff) -> str:
    """Serialize the diff. One-sided scores are JSON null."""
    payload = {
        "new": [_occurrence_dict(item) for item in diff.new],
        "fixed": [_occurrence_dict(item) for item in diff.fixed],
        "changed": [_changed_dict(item) for item in diff.changed],
        "unchanged_count": diff.unchanged_count,
        "warnings": diff.warnings,
        "skills": [
            {"name": skill.name, "base_score": skill.base_score, "new_score": skill.new_score} for skill in diff.skills
        ],
    }
    return json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _print_section(console: Console, title: str, items: tuple[DiffOccurrence, ...]) -> None:
    if not items:
        return
    _print_line(console, title)
    for item in items:
        _print_line(console, f"  {item.severity.upper():<8}  {_occurrence_tail(item)}")


def _print_changed_section(console: Console, items: tuple[SeverityChange, ...]) -> None:
    if not items:
        return
    _print_line(console, "Severity raised")
    for item in items:
        severities = f"{item.base_severity.upper()} -> {item.new_severity.upper()}"
        _print_line(console, f"  {severities}  {_occurrence_tail(item)}")


def _occurrence_tail(item: DiffOccurrence | SeverityChange) -> str:
    label = "/".join(part for part in (item.category, item.check_name) if part)
    where = item.file_path or ""
    if item.line_number is not None:
        where = f"{where}:{item.line_number}" if where else str(item.line_number)
    message = " ".join(item.message.split())
    return "  ".join(part for part in (label, where, message) if part)


def _print_line(console: Console, text: str, *, style: str | None = None) -> None:
    """Print one line of report-controlled text with terminal controls removed.

    ``markup=False`` stops Rich markup only; escape sequences in a message,
    path, skill name, or version string would still reach the terminal.
    """
    safe = strip_terminal_controls(text).replace("\r", " ").replace("\n", " ")
    console.print(safe, style=style, highlight=False, markup=False, soft_wrap=True)


def _occurrence_dict(item: DiffOccurrence) -> dict[str, Any]:
    return {
        "finding_id": item.finding_id,
        "occurrence_id": item.occurrence_id,
        "severity": item.severity,
        "category": item.category,
        "check_name": item.check_name,
        "message": item.message,
        "file_path": item.file_path,
        "line_number": item.line_number,
        "suggestion": item.suggestion,
    }


def _changed_dict(item: SeverityChange) -> dict[str, Any]:
    return {
        "finding_id": item.finding_id,
        "occurrence_id": item.occurrence_id,
        "base_severity": item.base_severity,
        "new_severity": item.new_severity,
        "category": item.category,
        "check_name": item.check_name,
        "message": item.message,
        "file_path": item.file_path,
        "line_number": item.line_number,
        "suggestion": item.suggestion,
    }


def _severity_change(base_item: DiffOccurrence, new_item: DiffOccurrence) -> SeverityChange:
    return SeverityChange(
        finding_id=new_item.finding_id,
        occurrence_id=new_item.occurrence_id,
        base_severity=base_item.severity,
        new_severity=new_item.severity,
        category=new_item.category,
        check_name=new_item.check_name,
        message=new_item.message,
        file_path=new_item.file_path,
        line_number=new_item.line_number,
        suggestion=new_item.suggestion,
    )


def _index_occurrences(
    report: dict[str, Any],
    label: str,
    other_coverage: frozenset[str] | None,
    split_llm: bool,
) -> tuple[dict[tuple[str, str], DiffOccurrence], dict[tuple[str, str], frozenset[str]]]:
    if not isinstance(report, dict) or "version" not in report or not isinstance(report.get("finding_groups"), list):
        raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}")
    (
        covered_severities,
        result_group_severities,
        result_contributors,
        member_locations,
        legacy_member_locations,
    ) = _result_severities(report, other_coverage, split_llm)
    stages = _stage_names(report)
    target = _report_target(report)
    windows_paths = bool(_WINDOWS_PATH_RE.match(_text(report.get("target_path")))) or (
        not target.startswith("/") and _has_windows_path(report)
    )
    indexed: dict[tuple[str, str], DiffOccurrence] = {}
    validators_by_key: dict[tuple[str, str], frozenset[str]] = {}
    for group in report["finding_groups"]:
        if not isinstance(group, dict):
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding group must be an object")
        finding_id = group.get("finding_id")
        if not isinstance(finding_id, str) or not finding_id.strip():
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding group is missing finding_id")
        occurrences = group.get("occurrences") or []
        if not isinstance(occurrences, list):
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding occurrences must be a list")
        group_validators = _validator_names(group.get("validators"))
        rows = occurrences or [{"occurrence_id": finding_id}]
        for raw in rows:
            if not isinstance(raw, dict):
                raise ReportDiffError(
                    f"not a SkillEvaluator JSON report: {label}: finding occurrence must be an object"
                )
            occurrence_id = raw.get("occurrence_id")
            if not isinstance(occurrence_id, str) or not occurrence_id:
                raise ReportDiffError(
                    f"not a SkillEvaluator JSON report: {label}: finding occurrence is missing occurrence_id"
                )
            raw_path = raw.get("file_path")
            if raw_path is not None and not isinstance(raw_path, str):
                raise ReportDiffError(
                    f"not a SkillEvaluator JSON report: {label}: finding occurrence file_path must be a string or null"
                )
            severity = _resolve_occurrence_severity(
                group,
                raw,
                covered_severities.get((finding_id, occurrence_id)),
                result_group_severities.get(finding_id),
            )
            key = (finding_id, occurrence_id)
            item = _occurrence(
                group,
                finding_id,
                raw,
                occurrence_id,
                severity,
                target,
                member_locations.get(key),
                windows_paths=windows_paths,
                legacy_member_location=legacy_member_locations.get(key),
            )
            current = indexed.get(key)
            if current is None or _severity_rank(item.severity) > _severity_rank(current.severity):
                indexed[key] = item
            contributors = result_contributors.get(key, frozenset())
            reported = _occurrence_validators(raw, group_validators)
            if split_llm:
                # The grouped row cannot distinguish stages. Prefer the raw
                # result for each stage-aware validator that reported it.
                reported = frozenset(
                    name for name in reported if name not in stages or not ({name, stages[name]} & contributors)
                )
            row_validators = _staged(reported, stages) | contributors
            validators_by_key[key] = validators_by_key.get(key, frozenset()) | row_validators
    return indexed, validators_by_key


def _result_severities(
    report: dict[str, Any],
    other_coverage: frozenset[str] | None,
    split_llm: bool,
) -> tuple[
    dict[tuple[str, str], str],
    dict[str, str],
    dict[tuple[str, str], frozenset[str]],
    dict[tuple[str, str], tuple[str, str | None]],
    dict[tuple[str, str], tuple[str, str]],
]:
    """Collect per-occurrence severities and contributors from ``results[].findings[]``.

    ``covered_occurrence_severities`` keeps only
    validators covered by ``other_coverage`` so an uncovered validator cannot
    raise a comparable occurrence's severity through a shared group maximum.
    ``occurrence_contributors`` names every validator that ran and reported
    each occurrence; older reports keep only the first validator on a shared
    occurrence, so the summary alone can miss a covered contributor. Catalog
    member identity also comes from the per-validator finding.
    """
    covered_severities: dict[tuple[str, str], str] = {}
    group_severities: dict[str, str] = {}
    contributors: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    member_locations: dict[tuple[str, str], tuple[str, str | None]] = {}
    legacy_member_locations: dict[tuple[str, str], tuple[str, str]] = {}
    for row in _list(report.get("results")):
        if not isinstance(row, dict):
            continue
        validator = _validator_key(_text(row.get("validator")).strip())
        coverage_name = _coverage_name(row, validator)
        skipped = _is_skipped_result(row)
        for finding in _list(row.get("findings")):
            if not isinstance(finding, dict):
                continue
            finding_id = _text(finding.get("finding_id")).strip()
            severity = _text(finding.get("severity")).strip().lower()
            if not finding_id or not severity:
                continue
            _keep_higher_severity(group_severities, finding_id, severity)
            if skipped:
                continue
            metadata = finding.get("metadata")
            skill_path = metadata.get("collection_skill_path") if isinstance(metadata, dict) else None
            name = coverage_name
            if (
                split_llm
                and row.get("skillspector_finding_stages") is True
                and (not isinstance(metadata, dict) or metadata.get("skillspector_stage") != "llm")
            ):
                name = validator
            covered = _is_covered(frozenset({name}) if name else frozenset(), other_coverage)
            for occurrence_id, path in _finding_occurrences(finding, finding_id):
                key = (finding_id, occurrence_id)
                if name:
                    contributors[key].add(name)
                if covered:
                    _keep_higher_severity(covered_severities, key, severity)
                if isinstance(skill_path, str) and skill_path:
                    member_locations[key] = (skill_path, _member_artifact(finding, path))
                elif isinstance(metadata, dict) and (legacy := _legacy_relative_member(finding, metadata, path)):
                    legacy_member_locations[key] = legacy
    return (
        covered_severities,
        group_severities,
        {key: frozenset(names) for key, names in contributors.items()},
        member_locations,
        legacy_member_locations,
    )


def _finding_occurrences(finding: dict[str, Any], finding_id: str) -> list[tuple[str, object]]:
    """Return the ID and path of every occurrence one raw finding contributes."""
    occurrences: list[tuple[str, object]] = []
    occurrence_id = finding.get("occurrence_id")
    file_path = finding.get("file_path")
    if isinstance(occurrence_id, str) and occurrence_id:
        occurrences.append((occurrence_id, file_path))
    metadata = finding.get("metadata")
    listed = metadata.get("occurrences") if isinstance(metadata, dict) else None
    if not isinstance(listed, list):
        return occurrences
    line_number = finding.get("line_number")
    skill_path = metadata.get("collection_skill_path")
    for item in listed:
        if not isinstance(item, dict) or "file" not in item:
            continue
        item_file, item_line = item.get("file"), item.get("line")
        if item_file == file_path and item_line == line_number:
            continue
        occurrence_id = Finding.occurrence_id_for(finding_id, item_file, item_line, collection_skill_path=skill_path)
        occurrences.append((occurrence_id, item_file))
    return occurrences


def _member_artifact(finding: dict[str, Any], path: object) -> str | None:
    """Remove the same display prefix from the primary location and any folded locations."""
    if not isinstance(path, str):
        return None
    primary = finding.get("file_path")
    artifact = finding["metadata"].get("artifact_path")
    if isinstance(primary, str) and isinstance(artifact, str) and artifact and primary.endswith(artifact):
        prefix = primary[: -len(artifact)]
        if path.startswith(prefix):
            return _slashed(path[len(prefix) :])
    return _split_label(path)[1]


def _legacy_relative_member(finding: dict[str, Any], metadata: dict[str, Any], path: object) -> tuple[str, str] | None:
    """Recognize a genuine relative catalog label from an older result's metadata."""
    primary = finding.get("file_path")
    artifact = metadata.get("artifact_path")
    member = metadata.get("member_label")
    if (
        not isinstance(primary, str)
        or not isinstance(path, str)
        or not isinstance(artifact, str)
        or not artifact
        or _is_absolute(artifact)
        or not isinstance(member, str)
        or not member
        or not primary.endswith(artifact)
    ):
        return None
    prefix = primary[: -len(artifact)]
    if not prefix or _label_end(prefix) != len(prefix) or "/".join(_label_names(prefix)) != member:
        return None
    relative = path.removeprefix(prefix) if path.startswith(prefix) else ""
    return (prefix, relative) if relative and not _is_absolute(relative) else None


def _keep_higher_severity(mapping: dict[Any, str], key: Any, severity: str) -> None:
    current = mapping.get(key)
    if current is None or _severity_rank(severity) > _severity_rank(current):
        mapping[key] = severity


def _resolve_occurrence_severity(
    group: dict[str, Any],
    raw: dict[str, Any],
    covered_severity: str | None,
    result_group_severity: str | None,
) -> str:
    group_severity = _text(group.get("severity")).strip().lower()
    raw_severity = _text(raw.get("severity")).strip().lower()
    if covered_severity is not None:
        if (
            group_severity
            and result_group_severity is not None
            and _severity_rank(group_severity) > _severity_rank(result_group_severity)
        ):
            return group_severity
        return covered_severity
    return raw_severity or group_severity


def _validator_names(values: object) -> frozenset[str]:
    return frozenset(_validator_key(name.strip()) for name in _list(values) if isinstance(name, str) and name.strip())


def _occurrence_validators(raw: dict[str, Any], group_validators: frozenset[str]) -> frozenset[str]:
    validators = set(_validator_names(raw.get("validators")))
    raw_validator = raw.get("validator")
    if isinstance(raw_validator, str) and raw_validator.strip():
        validators.add(_validator_key(raw_validator.strip()))
    return frozenset(validators) if validators else group_validators


def _covered_validators(report: dict[str, Any], split_llm: bool) -> frozenset[str] | None:
    """Validators that ran in ``report``, or ``None`` when ``results`` is absent.

    A cleanly skipped result does not count as coverage.
    """
    rows = report.get("results") if isinstance(report, dict) else None
    if not isinstance(rows, list):
        return None
    covered: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if _is_skipped_result(row):
            continue
        validator = row.get("validator")
        if isinstance(validator, str) and validator.strip():
            validator = _validator_key(validator.strip())
            covered.add(_coverage_name(row, validator))
            if split_llm and row.get("skillspector_finding_stages") is True:
                covered.add(validator)
    return frozenset(covered)


def _coverage_name(row: dict[str, Any], validator: str) -> str:
    """The coverage key for the LLM stage, or the validator name for a static row."""
    if validator and (
        row.get("skillspector_llm_stage") is True
        or sanitize_skillspector_llm_provenance(row.get("skillspector_llm_provenance")) is not None
    ):
        return f"{validator}+llm"
    return validator


def _has_legacy_llm(report: dict[str, Any]) -> bool:
    """Whether an enriched row predates per-finding stage attribution."""
    for row in _list(report.get("results")):
        if not isinstance(row, dict) or _is_skipped_result(row):
            continue
        validator = _validator_key(_text(row.get("validator")).strip())
        if row.get("skillspector_finding_stages") is not True and _coverage_name(row, validator) != validator:
            return True
    return False


def _stage_names(report: dict[str, Any]) -> dict[str, str]:
    """Map each validator name to its coverage key for the rows that ran it."""
    stages: dict[str, str] = {}
    for row in _list(report.get("results")):
        if not isinstance(row, dict) or _is_skipped_result(row):
            continue
        validator = _validator_key(_text(row.get("validator")).strip())
        name = _coverage_name(row, validator)
        if name != validator:
            stages[validator] = name
    return stages


def _staged(validators: frozenset[str], stages: dict[str, str]) -> frozenset[str]:
    return frozenset(stages.get(name, name) for name in validators) if stages else validators


def _is_skipped_result(row: dict[str, Any]) -> bool:
    """Whether one ``results[]`` row was cleanly skipped.

    A non-string ``status`` (for example a list) is malformed input, so it
    raises ``ReportDiffError`` instead of a ``TypeError`` from set membership.
    """
    status = row.get("status")
    if status is not None and not isinstance(status, str):
        raise ReportDiffError("not a SkillEvaluator JSON report: result status must be a string")
    return bool(row.get("skipped") or status in {"skipped", "not_run"})


def _is_covered(validators: frozenset[str], coverage: frozenset[str] | None) -> bool:
    if coverage is None or not validators:
        return True
    return bool(validators & coverage)


def _coverage_warning(
    base_coverage: frozenset[str] | None,
    new_coverage: frozenset[str] | None,
) -> str | None:
    if base_coverage is None or new_coverage is None:
        return None
    missing_in_base = sorted(new_coverage - base_coverage)
    missing_in_new = sorted(base_coverage - new_coverage)
    parts: list[str] = []
    if missing_in_base:
        names = ", ".join(_one_line(name) for name in missing_in_base)
        parts.append(f"base report did not run {names}")
    if missing_in_new:
        names = ", ".join(_one_line(name) for name in missing_in_new)
        parts.append(f"new report did not run {names}")
    if not parts:
        return None
    detail = "; ".join(parts)
    return f"warning: validator coverage differs ({detail}); findings from uncovered validators are excluded"


def _report_skill_names(report: dict[str, Any]) -> frozenset[str]:
    """Non-empty skill names listed in a ``-r json`` report's top-level ``skills``."""
    names: set[str] = set()
    for item in _list(report.get("skills")):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return frozenset(names)


def _join_skill_names(names: frozenset[str], *, limit: int = _MAX_SKILL_NAMES_IN_WARNING) -> str:
    ordered = sorted(_one_line(name) for name in names)
    shown = ", ".join(ordered[:limit])
    extra = len(ordered) - limit
    return f"{shown} (+{extra} more)" if extra > 0 else shown


def _skills_warning(base_skills: frozenset[str], new_skills: frozenset[str]) -> str | None:
    if not base_skills or not new_skills or not base_skills.isdisjoint(new_skills):
        return None
    return (
        "warning: reports describe different skills "
        f"({_join_skill_names(base_skills)} and {_join_skill_names(new_skills)}); "
        "findings paired across them are not the same skill"
    )


def _occurrence(
    group: dict[str, Any],
    finding_id: str,
    raw: dict[str, Any],
    occurrence_id: str,
    severity: str,
    target: str = "",
    member_location: tuple[str, str | None] | None = None,
    *,
    windows_paths: bool = False,
    legacy_member_location: tuple[str, str] | None = None,
) -> DiffOccurrence:
    line_number = raw.get("line_number")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        line_number = None
    file_path = raw.get("file_path")
    if file_path in _SELF_PATHS and _is_absolute(target):
        file_path = target.rstrip("/") or target
    suggestion = group.get("suggestion")
    return DiffOccurrence(
        finding_id=finding_id,
        occurrence_id=occurrence_id,
        severity=severity,
        category=_text(group.get("category")),
        check_name=_text(group.get("check_name")),
        message=_text(group.get("message")),
        file_path=file_path if isinstance(file_path, str) and file_path else None,
        line_number=line_number,
        suggestion=suggestion if isinstance(suggestion, str) else None,
        member_location=member_location,
        windows_paths=windows_paths,
        legacy_member_location=legacy_member_location,
    )


@dataclass(frozen=True, slots=True)
class _SkillScore:
    """One score record: the skill's display name, its catalog path if known, and the score."""

    name: str
    path: str | None
    score: float


def _skill_scores(report: dict[str, Any]) -> list[_SkillScore]:
    """Per-skill score records from a ``-r json`` report.

    A single skill is ``results[].quality`` and the same dict in
    ``quality_summary``, both with ``skill_name``. A catalog stores the
    collection average there (no ``skill_name``) and one dict per skill on
    ``results[].quality_all``, each with the member's ``collection_skill_path``
    in reports that record it. A plugin writes one ``results[].quality`` per
    member skill. ``quality_summary`` mirrors the ``results[].quality`` dicts,
    so it only adds names ``results`` lacks.
    """
    records: list[_SkillScore] = []
    for row in _list(report.get("results")):
        if not isinstance(row, dict):
            continue
        for item in [row.get("quality"), *_list(row.get("quality_all"))]:
            record = _score_record(item)
            if record is not None:
                records.append(record)
    named = {record.name for record in records}
    for item in _list(report.get("quality_summary")):
        record = _score_record(item)
        if record is not None and record.name not in named:
            records.append(record)
    return records


def _pair_scores(base: list[_SkillScore], new: list[_SkillScore]) -> tuple[tuple[SkillScoreDelta, ...], set[str]]:
    """Pair score records across two reports, and the names left ambiguous.

    A catalog names each member by its folder name, and qualifies that name
    (``helper`` becomes ``team-a/helper``) once another member shares it, so
    the name can change while the skill did not. When every record in both
    reports carries its catalog path, records pair on that path and show the
    new report's name, falling back to the untrimmed catalog path when two
    paired records would share a display label. Otherwise they pair on name.
    A key carried by more than one record in a report is not compared.
    """
    by_path = bool(base) and bool(new) and all(record.path for record in (*base, *new))

    def index(records: list[_SkillScore]) -> tuple[dict[str, _SkillScore], set[str]]:
        counts = Counter((record.path if by_path else record.name) or "" for record in records)
        keyed = {(record.path if by_path else record.name) or "": record for record in records}
        return keyed, {key for key, count in counts.items() if count > 1}

    base_keyed, base_ambiguous = index(base)
    new_keyed, new_ambiguous = index(new)
    ambiguous_keys = base_ambiguous | new_ambiguous
    ambiguous = {keyed[key].name for keyed in (base_keyed, new_keyed) for key in ambiguous_keys if key in keyed}
    entries: list[tuple[str, str | None, float | None, float | None]] = []
    for key in (base_keyed.keys() | new_keyed.keys()) - ambiguous_keys:
        old, current = base_keyed.get(key), new_keyed.get(key)
        shown = current if current is not None else base_keyed[key]
        entries.append((shown.name, shown.path, old.score if old else None, current.score if current else None))
    labels = [name for name, _, _, _ in entries]
    if by_path:
        while True:
            counts = Counter(labels)
            updated = [
                path if counts[label] > 1 and path is not None else label
                for label, (_, path, _, _) in zip(labels, entries, strict=True)
            ]
            if updated == labels:
                break
            labels = updated
    pairs = [
        SkillScoreDelta(label, base_score, new_score)
        for label, (_, _, base_score, new_score) in zip(labels, entries, strict=True)
    ]
    return tuple(sorted(pairs, key=lambda item: item.name)), ambiguous


def _score_record(payload: object) -> _SkillScore | None:
    if not isinstance(payload, dict):
        return None
    name = payload.get("skill_name")
    score = _finite_number(payload.get("overall_score"))
    if not isinstance(name, str) or not name.strip() or score is None:
        return None
    path = payload.get("collection_skill_path")
    return _SkillScore(name.strip(), path if isinstance(path, str) and path.strip() else None, score)


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _version_warning(base: dict[str, Any], new: dict[str, Any]) -> str | None:
    if base.get("version") == new.get("version"):
        return None
    base_version = _version_text(base.get("version"))
    new_version = _version_text(new.get("version"))
    return (
        "warning: reports were produced by different SkillEvaluator versions "
        f"({base_version} and {new_version}); "
        "finding IDs are stable within a release line but rule wording can change"
    )


def _quality_config_warning(base: dict[str, Any], new: dict[str, Any]) -> str | None:
    base_config, new_config = base.get("quality_config"), new.get("quality_config")
    if not isinstance(base_config, dict) or not isinstance(new_config, dict):
        return None
    old, current = base_config.get("digest"), new_config.get("digest")
    if isinstance(old, str) and isinstance(current, str) and old and current and old != current:
        return "warning: quality configuration differs between reports; quality findings and scores may reflect policy changes"
    return None


def _version_text(value: object) -> str:
    if isinstance(value, str):
        return _one_line(value)
    return _one_line(json.dumps(value, default=str, ensure_ascii=False))


def _severity_rank(severity: str) -> int:
    return _SEVERITY_ORDER.get(severity, len(_SEVERITY_ORDER))


def _sort_key(item: DiffOccurrence) -> tuple[int, str, int, str, str]:
    line = item.line_number if item.line_number is not None else -1
    return (-_severity_rank(item.severity), item.file_path or "", line, item.finding_id, item.occurrence_id)


def _changed_sort_key(item: SeverityChange) -> tuple[int, int, str, int, str, str]:
    line = item.line_number if item.line_number is not None else -1
    return (
        -_severity_rank(item.new_severity),
        -_severity_rank(item.base_severity),
        item.file_path or "",
        line,
        item.finding_id,
        item.occurrence_id,
    )


def _format_score(value: float, *, signed: bool = False) -> str:
    rounded = round(value, 1)
    text = str(int(rounded)) if rounded == int(rounded) else f"{rounded:.1f}"
    if signed and not text.startswith("-"):
        return f"+{text}"
    return text


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _one_line(text: str) -> str:
    """Collapse whitespace and drop terminal controls from report-controlled text."""
    return " ".join(strip_terminal_controls(text).split())
