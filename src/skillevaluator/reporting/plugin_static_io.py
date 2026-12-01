# SPDX-License-Identifier: Apache-2.0
"""Retain the bounded static evidence captured during a bundle run's preflight."""

from __future__ import annotations

import json
import re
from pathlib import Path

from skillevaluator.reporting.plugin_evidence import _snapshot
from skillevaluator.reporting.plugin_runtime_io import _settle
from skillevaluator.reporting.plugin_static import MAX_OUTPUT_BYTES, StaticPluginReport
from skillevaluator.utils.secure_fs import SecureRoot
from skillevaluator.utils.structured_data import load_bounded_json

STATIC_REPORT_FILENAME = "plugin_static_report.json"
_SOURCE_FIELDS = {"manifest", "manifest_sha256", "source_tree_sha256"}


def _binding(run_dir: Path, runtime: dict) -> dict:
    source = runtime.get("source")
    if (
        runtime.get("run_id") != run_dir.name
        or not isinstance(source, dict)
        or source.keys() != _SOURCE_FIELDS
        or not all(isinstance(value, str) and value for value in source.values())
        or any(re.fullmatch(r"[0-9a-f]{64}", source[key]) is None for key in ("manifest_sha256", "source_tree_sha256"))
    ):
        raise ValueError("Plugin static evidence needs this run's runtime source identity")
    return {"run_id": run_dir.name, "source": source}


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


def save_plugin_static_report(report: StaticPluginReport, run_dir: Path, runtime: dict) -> None:
    """Atomically save the display snapshot bound to the run and its source."""
    from skillevaluator.tier3.output_provenance import write_output_file_atomically

    checked = static_report_from_payload(report.payload())
    record = {"binding": _binding(run_dir, runtime), "snapshot": checked.payload()}
    payload = json.dumps(record, ensure_ascii=True, allow_nan=False).encode("utf-8")
    if len(payload) > MAX_OUTPUT_BYTES:
        raise ValueError("Plugin static report exceeds its publication bound")
    write_output_file_atomically(run_dir / STATIC_REPORT_FILENAME, payload)


def load_plugin_static_report(run_dir: Path, runtime: dict) -> StaticPluginReport | None:
    """Read static evidence for a validated runtime snapshot without following links."""
    try:
        (run_dir / STATIC_REPORT_FILENAME).lstat()
    except FileNotFoundError:
        return None
    with SecureRoot(run_dir) as root:
        raw, _ = root.read_bytes(Path(STATIC_REPORT_FILENAME), MAX_OUTPUT_BYTES)
    record = load_bounded_json(raw.decode("utf-8"), max_nodes=50_000, max_tokens=50_000, max_collection_items=4096)
    if (
        not isinstance(record, dict)
        or record.keys() != {"binding", "snapshot"}
        or record["binding"] != _binding(run_dir, runtime)
    ):
        raise ValueError("Saved plugin static report does not match the run and source")
    return static_report_from_payload(record["snapshot"])
