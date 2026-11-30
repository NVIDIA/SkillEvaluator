# SPDX-License-Identifier: Apache-2.0
"""Retain the bounded static evidence captured during a bundle run's preflight."""

from __future__ import annotations

import json
from pathlib import Path

from skillevaluator.reporting.plugin_evidence import _snapshot
from skillevaluator.reporting.plugin_runtime_io import _settle
from skillevaluator.reporting.plugin_static import MAX_OUTPUT_BYTES, StaticPluginReport
from skillevaluator.utils.secure_fs import SecureRoot
from skillevaluator.utils.structured_data import load_bounded_json

STATIC_REPORT_FILENAME = "plugin_static_report.json"


def static_report_from_payload(value: object) -> StaticPluginReport:
    """Validate and sanitize a display snapshot without rebuilding component attribution."""
    payload = _snapshot(value, "static")
    if payload is None:
        raise ValueError("Missing plugin static snapshot")

    def clean(text: object) -> object:
        if not isinstance(text, str):
            return text
        cleaned, truncated = _settle(text)
        payload["truncated"] |= truncated
        return cleaned

    payload["name"] = clean(payload["name"])
    for section in payload["sections"]:
        section["title"] = clean(section["title"])
        section["columns"] = [clean(label) for label in section["columns"]]
        section["rows"] = [[clean(cell) for cell in row] for row in section["rows"]]
        section["notes"] = [clean(note) for note in section["notes"]]
    serialized = json.dumps(payload, ensure_ascii=True, allow_nan=False)
    if len(serialized) > MAX_OUTPUT_BYTES:
        raise ValueError("Plugin static report exceeds its publication bound")
    return StaticPluginReport(serialized, "", ())


def save_plugin_static_report(report: StaticPluginReport, run_dir: Path) -> None:
    """Atomically save the display snapshot without retaining raw inventory metadata."""
    from skillevaluator.tier3.output_provenance import write_output_file_atomically

    checked = static_report_from_payload(report.payload())
    write_output_file_atomically(run_dir / STATIC_REPORT_FILENAME, checked._serialized.encode("utf-8"))


def load_plugin_static_report(run_dir: Path) -> StaticPluginReport | None:
    """Read retained static evidence without following links or looking at the bundle source."""
    try:
        (run_dir / STATIC_REPORT_FILENAME).lstat()
    except FileNotFoundError:
        return None
    with SecureRoot(run_dir) as root:
        raw, _ = root.read_bytes(Path(STATIC_REPORT_FILENAME), MAX_OUTPUT_BYTES)
    payload = load_bounded_json(raw.decode("utf-8"), max_nodes=50_000, max_tokens=50_000, max_collection_items=4096)
    return static_report_from_payload(payload)
