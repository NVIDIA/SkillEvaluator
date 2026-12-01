# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two SkillEvaluator JSON reports by stable finding identity.

A finding is the same finding when its ``finding_id`` matches. A location is
the same location when its ``occurrence_id`` matches too, so a check that
spreads to another file is new at that location and unchanged where it
already was. Severity on a new location comes from the report that contains
it (the newer report, for anything still present).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillevaluator.reporting.finding_summary import _SEVERITY_ORDER
from skillevaluator.utils.structured_data import load_bounded_json, read_bounded_file

if TYPE_CHECKING:
    from rich.console import Console

# Same byte cap as the dashboard's JSON reader. The parse limits follow that
# cap rather than the 64 KiB manifest defaults: a Tier 3 report can carry a
# longer string (its text budget is 2 MiB). Nesting depth stays at the default.
_MAX_REPORT_BYTES = 16 * 1024 * 1024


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


@dataclass(frozen=True, slots=True)
class SkillScoreDelta:
    """One skill's quality score in the base report and the new report."""

    name: str
    base_score: float | None
    new_score: float | None


@dataclass(frozen=True, slots=True)
class ReportDiff:
    """New and fixed locations, plus per-skill quality movement."""

    new: tuple[DiffOccurrence, ...]
    fixed: tuple[DiffOccurrence, ...]
    unchanged_count: int
    skills: tuple[SkillScoreDelta, ...]
    version_warning: str | None


def load_report(path: Path | str) -> dict[str, Any]:
    """Read one JSON report, or raise ``ReportDiffError`` with a one-line reason."""
    source = Path(path)
    try:
        raw = read_bounded_file(source, max_bytes=_MAX_REPORT_BYTES)
    except OSError as exc:
        raise ReportDiffError(f"cannot read report {source}: {_one_line(exc.strerror or str(exc))}") from exc
    except ValueError as exc:
        raise ReportDiffError(f"cannot read report {source}: {exc}") from exc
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
    return data


def diff_reports(base: dict[str, Any], new: dict[str, Any]) -> ReportDiff:
    """Return locations added or removed, and quality scores paired by skill name."""
    base_locations = _index_occurrences(base, "base")
    new_locations = _index_occurrences(new, "new")
    added = tuple(sorted((new_locations[key] for key in new_locations.keys() - base_locations.keys()), key=_sort_key))
    removed = tuple(
        sorted((base_locations[key] for key in base_locations.keys() - new_locations.keys()), key=_sort_key)
    )
    base_scores = _skill_scores(base)
    new_scores = _skill_scores(new)
    skills = tuple(
        SkillScoreDelta(name, base_scores.get(name), new_scores.get(name))
        for name in sorted(base_scores.keys() | new_scores.keys())
    )
    return ReportDiff(
        new=added,
        fixed=removed,
        unchanged_count=len(base_locations.keys() & new_locations.keys()),
        skills=skills,
        version_warning=_version_warning(base, new),
    )


def reaches_threshold(severity: str, threshold: str) -> bool:
    """Whether ``severity`` is at or above ``threshold``.

    An unrecognized severity fails closed. ``info`` is below ``low``, so a
    bare ``--fail-on-new`` (threshold ``low``) ignores informational findings.
    """
    floor = _SEVERITY_ORDER.get(threshold.strip().lower())
    if floor is None:
        raise ReportDiffError(f"unknown severity threshold: {threshold}")
    rank = _SEVERITY_ORDER.get(severity.strip().lower())
    if rank is None:
        return True
    return rank >= floor


def render_text(diff: ReportDiff, console: Console) -> None:
    """Print the human summary. Empty new and fixed sections are omitted."""
    if diff.version_warning:
        console.print(diff.version_warning, style="yellow", highlight=False, markup=False, soft_wrap=True)
    console.print(
        f"Findings: {len(diff.new)} new, {len(diff.fixed)} fixed, {diff.unchanged_count} unchanged",
        highlight=False,
        markup=False,
        soft_wrap=True,
    )
    for skill in diff.skills:
        if skill.base_score is None or skill.new_score is None:
            continue
        delta = skill.new_score - skill.base_score
        console.print(
            f"Quality: {skill.name} {_format_score(skill.base_score)} -> {_format_score(skill.new_score)} "
            f"({_format_score(delta, signed=True)})",
            highlight=False,
            markup=False,
            soft_wrap=True,
        )
    _print_section(console, "New", diff.new)
    _print_section(console, "Fixed", diff.fixed)


def render_json(diff: ReportDiff) -> str:
    """Serialize the diff. One-sided scores are JSON null."""
    payload = {
        "new": [_occurrence_dict(item) for item in diff.new],
        "fixed": [_occurrence_dict(item) for item in diff.fixed],
        "unchanged_count": diff.unchanged_count,
        "skills": [
            {"name": skill.name, "base_score": skill.base_score, "new_score": skill.new_score} for skill in diff.skills
        ],
    }
    return json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def _print_section(console: Console, title: str, items: tuple[DiffOccurrence, ...]) -> None:
    if not items:
        return
    console.print(title, highlight=False, markup=False)
    for item in items:
        label = "/".join(part for part in (item.category, item.check_name) if part)
        where = item.file_path or ""
        if item.line_number is not None:
            where = f"{where}:{item.line_number}" if where else str(item.line_number)
        message = " ".join(item.message.split())
        tail = "  ".join(part for part in (label, where, message) if part)
        console.print(
            f"  {item.severity.upper():<8}  {tail}",
            highlight=False,
            markup=False,
            soft_wrap=True,
        )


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


def _index_occurrences(report: dict[str, Any], label: str) -> dict[tuple[str, str], DiffOccurrence]:
    if not isinstance(report, dict) or "version" not in report or not isinstance(report.get("finding_groups"), list):
        raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}")
    indexed: dict[tuple[str, str], DiffOccurrence] = {}
    for group in report["finding_groups"]:
        if not isinstance(group, dict):
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding group must be an object")
        finding_id = group.get("finding_id")
        if not isinstance(finding_id, str) or not finding_id.strip():
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding group is missing finding_id")
        occurrences = group.get("occurrences") or []
        if not isinstance(occurrences, list):
            raise ReportDiffError(f"not a SkillEvaluator JSON report: {label}: finding occurrences must be a list")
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
            item = _occurrence(group, finding_id, raw, occurrence_id)
            key = (item.finding_id, item.occurrence_id)
            current = indexed.get(key)
            if current is None or _severity_rank(item.severity) > _severity_rank(current.severity):
                indexed[key] = item
    return indexed


def _occurrence(group: dict[str, Any], finding_id: str, raw: dict[str, Any], occurrence_id: str) -> DiffOccurrence:
    line_number = raw.get("line_number")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        line_number = None
    file_path = raw.get("file_path")
    suggestion = group.get("suggestion")
    return DiffOccurrence(
        finding_id=finding_id,
        occurrence_id=occurrence_id,
        severity=_text(group.get("severity")).lower(),
        category=_text(group.get("category")),
        check_name=_text(group.get("check_name")),
        message=_text(group.get("message")),
        file_path=file_path if isinstance(file_path, str) and file_path else None,
        line_number=line_number,
        suggestion=suggestion if isinstance(suggestion, str) else None,
    )


def _skill_scores(report: dict[str, Any]) -> dict[str, float]:
    """Per-skill scores from a ``-r json`` report.

    A single skill is ``results[].quality`` and the same dict in
    ``quality_summary``, both with ``skill_name``. A catalog stores the
    collection average there (no ``skill_name``) and one dict per skill on
    ``results[].quality_scores_all``.
    """
    scores: dict[str, float] = {}
    rows = report.get("results")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            _record_score(scores, row.get("quality"))
            many = row.get("quality_scores_all")
            if isinstance(many, list):
                for item in many:
                    _record_score(scores, item)
    summary = report.get("quality_summary")
    if isinstance(summary, list):
        for item in summary:
            _record_score(scores, item)
    return scores


def _record_score(scores: dict[str, float], payload: object) -> None:
    if not isinstance(payload, dict):
        return
    name = payload.get("skill_name")
    score = _finite_number(payload.get("overall_score"))
    if isinstance(name, str) and name.strip() and score is not None:
        scores[name.strip()] = score


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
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


def _version_text(value: object) -> str:
    if isinstance(value, str):
        return _one_line(value)
    return _one_line(json.dumps(value, default=str, ensure_ascii=False))


def _severity_rank(severity: str) -> int:
    return _SEVERITY_ORDER.get(severity, len(_SEVERITY_ORDER))


def _sort_key(item: DiffOccurrence) -> tuple[int, str, int, str, str]:
    line = item.line_number if item.line_number is not None else -1
    return (-_severity_rank(item.severity), item.file_path or "", line, item.finding_id, item.occurrence_id)


def _format_score(value: float, *, signed: bool = False) -> str:
    rounded = round(value, 1)
    text = str(int(rounded)) if rounded == int(rounded) else f"{rounded:.1f}"
    if signed and not text.startswith("-"):
        return f"+{text}"
    return text


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _one_line(text: str) -> str:
    return " ".join(text.split())
