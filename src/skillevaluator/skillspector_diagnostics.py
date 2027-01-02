# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded projections of scanner evidence, never scan verdicts."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Mapping

# Per-result and per-record caps keep the JSON report bounded against a hostile
# or runaway scanner payload. Real libraries stay well below them: a 227-skill
# library with 521 ledger rows was cut to 268 under the old 20-row cap, which
# hid half of the incomplete scope (#861). Each record states how many rows it
# retains out of the total, so any truncation that does occur is visible.
_MAX_RECORDS = 512
_MAX_ROWS = 500
# A per-skill hosted report can include the static and LLM records. With
# 100 skills, this leaves space in the 64 MiB archive for findings and
# other report fields, even when Unicode paths expand as JSON escapes.
_MAX_LEDGER_ROW_BYTES = 128 * 1024
# Reserve up to eight two-space indentation levels for each pretty-printed
# ledger row. The hosted per-skill report uses seven.
_JSON_LEDGER_ROW_INDENT = 16
_MAX_LIMITATIONS = 8


def _text(value: object) -> str:
    # Result models use the merge helper during import-sensitive CLI paths.
    # Loading utils at module scope would re-import the partially defined models.
    from skillevaluator.utils.redaction import redact_printable_text

    if not isinstance(value, str):
        return "unknown"
    safe = redact_printable_text(value, max_input_chars=4096, max_len=240)
    return " ".join("".join(" " if unicodedata.category(c).startswith("C") else c for c in safe).split()) or "unknown"


def _count(value: object) -> int:
    return value if type(value) is int and 0 <= value <= 1_000_000_000 else 0


def _line_number(value: object) -> int | None:
    return value if type(value) is int and 0 < value <= 1_000_000_000 else None


def _tp4_location(record: object) -> tuple[str, int, int | None] | None:
    """Read either start-line spelling, rejecting contradictory or ill-typed records."""
    if not isinstance(record, dict) or not isinstance(record.get("file"), str):
        return None
    lines = [_line_number(record[k]) for k in ("start_line", "line") if record.get(k) is not None]
    if not lines or lines[0] is None or len(set(lines)) != 1:
        return None
    end = _line_number(record.get("end_line"))
    if record.get("end_line") is not None and end is None:
        return None
    return record["file"], lines[0], end


def location_end_line(location: object, start_line: object) -> int | None:
    """Return a valid ``end_line`` greater than ``start_line`` from a location dict."""
    if not isinstance(location, dict):
        return None
    start = _line_number(start_line)
    end = _line_number(location.get("end_line"))
    if start is None or end is None or end <= start:
        return None
    return end


def tp4_code_span(issue: Mapping[str, object]) -> tuple[str, int, int] | None:
    """Recover the scanned fragment from a TP4 report without guessing a culprit line.

    Older scanners anchor every mismatch to SKILL.md:1. Keep any more specific
    location authoritative and never move a group of occurrences to one helper.
    """
    from skillevaluator.skillspector_references import report_path

    evidence = issue.get("evidence")
    if issue.get("id") != "TP4" or not isinstance(evidence, dict):
        return None
    location = _tp4_location(issue.get("location"))
    if location is None:
        return None
    path = evidence.get("code_path")
    start = _line_number(evidence.get("code_start_line"))
    end = _line_number(evidence.get("code_end_line"))
    if start is None or end is None or end < start:
        return None
    # Only promote a canonical relative path. Never turn redacted or normalized
    # evidence into a link to a different file.
    if not isinstance(path, str) or len(path) > 4096 or not path.isprintable() or report_path(path) != path:
        return None
    file, line, last = location
    legacy = file == "SKILL.md" and line == 1 and last in (None, 1)
    if not legacy and (file != path or line != start or last not in (None, end)):
        return None
    occurrences = issue.get("occurrences")
    if (
        occurrences is not None
        and occurrences != []
        and (not isinstance(occurrences, list) or len(occurrences) != 1 or _tp4_location(occurrences[0]) != location)
    ):
        return None
    return path, start, end


def parser_diagnostic_record(value: object) -> dict | None:
    """Project ``parser_diagnostic`` without source text or byte offsets."""
    if not isinstance(value, dict):
        return None
    item: dict = {}
    for key in ("cause", "check", "unchecked_scope"):
        raw = value.get(key)
        if isinstance(raw, str) and raw.strip():
            item[key] = _text(raw)
    start = _line_number(value.get("start_line"))
    end = _line_number(value.get("end_line"))
    if start is not None and end is not None and end >= start:
        item["start_line"] = start
        item["end_line"] = end
    checked = value.get("full_input_checked")
    if type(checked) is bool:
        item["full_input_checked"] = checked
    return item or None


def completeness_record(completeness: dict, stage: str) -> dict:
    """Project only diagnostic fields; do not copy arbitrary scanner payloads."""
    rows = completeness.get("ledger_exceptions")
    rows = rows if isinstance(rows, list) else []
    limits = completeness.get("limitations")
    limits = limits if isinstance(limits, list) else []
    exceptions = []
    bytes_left = _MAX_LEDGER_ROW_BYTES
    omitted_exceptions = max(0, len(rows) - _MAX_ROWS)
    for index, row in enumerate(rows[:_MAX_ROWS]):
        if not isinstance(row, dict):
            continue
        item = {key: _text(row.get(key)) for key in ("path", "phase", "reason_code")}
        for key in ("start_line", "end_line"):
            if _count(row.get(key)):
                item[key] = _count(row[key])
        analyzers = row.get("analyzers")
        if isinstance(analyzers, list):
            item["analyzers"] = [_text(value) for value in analyzers[:8]]
            item["omitted_analyzers"] = max(0, len(analyzers) - 8) + _count(row.get("omitted_analyzers"))
        diagnostic = parser_diagnostic_record(row.get("parser_diagnostic"))
        if diagnostic is not None:
            item["parser_diagnostic"] = diagnostic
        document = json.dumps(item, ensure_ascii=True, indent=2)
        row_bytes = len(document) + _JSON_LEDGER_ROW_INDENT * (document.count("\n") + 1) + 2
        if row_bytes > bytes_left:
            omitted_exceptions = len(rows) - index
            break
        bytes_left -= row_bytes
        exceptions.append(item)
    return {
        "stage": stage if isinstance(stage, str) and stage in {"skillspector", "skillspector-llm"} else "unknown",
        "reported_status": "partial",
        "ledger_exceptions": exceptions,
        "limitations": [_text(value) for value in limits[:_MAX_LIMITATIONS]],
        "omitted_exceptions": omitted_exceptions,
        # Retained and total rows for these gaps, before any folder-level record cap.
        "ledger_rows_retained": len(exceptions),
        "ledger_rows_total": len(exceptions) + omitted_exceptions,
        "omitted_limitations": max(0, len(limits) - _MAX_LIMITATIONS),
    }


def sanitize_completeness(value: object) -> dict:
    """Re-project saved metadata at report boundaries and preserve omission counts."""
    if not isinstance(value, dict) or not isinstance(value.get("records"), list):
        return {}
    records = []
    for source in value["records"][:_MAX_RECORDS]:
        if not isinstance(source, dict):
            continue
        record = completeness_record(source, source.get("stage"))
        for key in ("omitted_exceptions", "omitted_limitations"):
            record[key] += _count(source.get(key))
        record["ledger_rows_total"] = record["ledger_rows_retained"] + record["omitted_exceptions"]
        if "skill" in source:
            record["skill"] = _text(source["skill"])
        records.append(record)
    return {
        "records": records,
        "omitted_records": _count(value.get("omitted_records")) + max(0, len(value["records"]) - _MAX_RECORDS),
    }


class _MergedCompleteness(dict):
    """In-memory aggregate whose existing records have already been projected."""

    __slots__ = ()


def merge_completeness(
    left: object, right: object, *, prefix: str | None = None, reuse_projected_left: bool = False
) -> dict:
    """Merge scan stages, retaining left records only for an owned folder aggregate."""
    a = left if reuse_projected_left and isinstance(left, _MergedCompleteness) else sanitize_completeness(left)
    b = sanitize_completeness(right)
    if not a and not b:
        return {}
    incoming = b.get("records", [])
    if prefix is not None and incoming:
        skill = _text(prefix)
        incoming = [{**record, "skill": skill} for record in incoming]
    existing = a.get("records", [])
    remaining = max(0, _MAX_RECORDS - len(existing))
    omitted = _count(_count(a.get("omitted_records", 0)) + b.get("omitted_records", 0))
    combined = {
        "records": existing[:_MAX_RECORDS] + incoming[:remaining],
        "omitted_records": omitted + max(0, len(existing) + len(incoming) - _MAX_RECORDS),
    }
    return _MergedCompleteness(combined) if reuse_projected_left else combined
