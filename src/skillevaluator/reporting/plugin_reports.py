# SPDX-License-Identifier: Apache-2.0
"""Public reporting hooks over the shared passive plugin projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from skillevaluator.reporting.plugin_runtime_io import runtime_report_from_payload
from skillevaluator.reporting.plugin_runtime_render import _augment as _augment_runtime
from skillevaluator.reporting.plugin_static import project_plugin_static
from skillevaluator.reporting.plugin_static_io import load_plugin_static_report, static_report_from_payload
from skillevaluator.reporting.plugin_static_render import _augment as _augment_static
from skillevaluator.subject_wording import is_bundle_result

if TYPE_CHECKING:
    from pathlib import Path

    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.base import ReporterBase
    from skillevaluator.reporting.plugin_runtime import RuntimePluginReport
    from skillevaluator.reporting.plugin_static import StaticPluginReport


def mark_incomplete_plugin_package(result: ValidationResult, engine_result: object) -> None:
    """Mark the result incomplete when the prepared plugin package was incomplete.

    The package's incomplete reasons, such as skill or rule references that were
    not staged, keep this from being a complete plugin evaluation. Scores stay visible.
    """
    provenance = engine_result.get("plugin_provenance") if isinstance(engine_result, dict) else None
    if isinstance(provenance, dict) and provenance.get("complete") is False:
        result.mark_scan_incomplete("plugin-components")


def _snapshot_records_incomplete_package(payload: dict) -> bool:
    # The runtime projection writes a "preparation" limitation exactly when the
    # prepared package was incomplete. The saved result.json has no package
    # provenance, so a report rebuilt from the run directory reads it here.
    return any(
        section["key"] == "diagnostics" and any(row[0] == "preparation" for row in section["rows"])
        for section in payload["sections"]
    )


def attach_saved_plugin_evidence(result: ValidationResult, run_dir: Path | None, engine_result: dict | None) -> None:
    """Attach passive evidence without changing the canonical score payload.

    The result is also marked incomplete when the prepared plugin package was
    incomplete, as recorded by the live run or by its saved snapshot. Without a
    run directory the live run's own snapshot is the only evidence.
    """
    from skillevaluator.reporting.plugin_runtime_io import RUNTIME_REPORT_FILENAME, load_plugin_runtime_report

    mark_incomplete_plugin_package(result, engine_result)
    engine_result = engine_result if isinstance(engine_result, dict) else {}
    live = engine_result.get("plugin_runtime_report")
    runtime = None
    try:
        try:
            if run_dir is None:
                raise FileNotFoundError
            (run_dir / RUNTIME_REPORT_FILENAME).lstat()
        except FileNotFoundError:
            # Without a run directory (a run that failed before one was kept) the live snapshot has no run to match.
            expected = run_dir.name if run_dir is not None else None
            report = runtime_report_from_payload(live, expected_run_id=expected) if live is not None else None
        else:
            report = load_plugin_runtime_report(run_dir, expected_run_id=run_dir.name)
        if report is not None:
            runtime = report.payload()
            result.metadata["plugin_runtime_report"] = runtime
            if _snapshot_records_incomplete_package(runtime):
                result.mark_scan_incomplete("plugin-components")
    except (OSError, ValueError):
        result.metadata["plugin_runtime_report_error"] = "Saved plugin runtime evidence is unavailable"
        result.add_warning("Saved plugin runtime evidence is unavailable")

    try:
        live_static = engine_result.get("plugin_static_report")
        static = None
        if live_static is not None and is_bundle_result(engine_result):
            static = static_report_from_payload(live_static)
        elif runtime is not None and run_dir is not None:
            static = load_plugin_static_report(run_dir, runtime)
        if static is not None:
            result.metadata["plugin_static_report"] = static.payload()
        elif isinstance(inventory := engine_result.get("plugin_inventory"), dict):
            result.metadata["plugin"] = inventory
    except (OSError, ValueError):
        message = "Saved plugin static evidence is unavailable"
        result.metadata["plugin_static_report_error"] = message
        result.add_warning(message)


def runtime_report_for_results(results: list[ValidationResult]) -> RuntimePluginReport | None:
    """Read a validated display snapshot without opening a source or run directory."""
    snapshots = [
        result.metadata["plugin_runtime_report"] for result in results if "plugin_runtime_report" in result.metadata
    ]
    if not snapshots:
        return None
    report = runtime_report_from_payload(snapshots[0])
    # A combined report must never silently choose between conflicting runs.
    for payload in snapshots[1:]:
        if runtime_report_from_payload(payload) != report:
            raise ValueError("Conflicting plugin runtime report snapshots")
    return report


def _retained_static_report(results: list[ValidationResult]) -> StaticPluginReport | None:
    snapshots = [
        result.metadata["plugin_static_report"] for result in results if "plugin_static_report" in result.metadata
    ]
    if not snapshots:
        return None
    report = static_report_from_payload(snapshots[0])
    for payload in snapshots[1:]:
        if static_report_from_payload(payload) != report:
            raise ValueError("Conflicting plugin static report snapshots")
    return report


def render_plugin_report(reporter: ReporterBase, results: list[ValidationResult]) -> str:
    """Compose the existing format with bounded static and retained runtime views."""
    return augment_plugin_report(reporter, None, results)


def augment_plugin_report(reporter: ReporterBase, document: str | None, results: list[ValidationResult]) -> str:
    """Compose passive evidence with a document or CLI stream.

    HTML needs both snapshots before its single native template render. Other
    formats retain their existing document augmentation; ``None`` asks this
    hook to render the base document after validating the retained snapshot.
    """
    projection = project_plugin_static(results) or _retained_static_report(results)
    report = runtime_report_for_results(results)
    if reporter.name == "html" and (document is None or projection is not None or report is not None):
        return reporter.render_all(
            results,
            plugin_static=projection.payload() if projection is not None else None,
            plugin_runtime=report.payload() if report is not None else None,
        )
    if document is None:
        document = reporter.render_all(results)
    if projection is not None:
        document = _augment_static(reporter, document, results, projection, projection.payload())
    if reporter.name == "benchmark" and (projection is not None or report is not None):
        document = document.replace("# Skill Benchmark:", "# Plugin Benchmark:", 1)
    return _augment_runtime(reporter, document, report.payload()) if report is not None else document
