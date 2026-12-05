# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command for comparing two saved JSON reports."""

from __future__ import annotations

from pathlib import Path

import click

_SEVERITIES = ("info", "low", "medium", "high", "critical")


class _ReportInputError(click.ClickException):
    """Unreadable input or an unwritable diff. One line, exit 2."""

    exit_code = 2


def build_report_diff_command(
    command_class: type[click.Command] = click.Command,
    context_settings: dict | None = None,
) -> click.Command:
    """Build ``report-diff BASE NEW``."""

    @click.command("report-diff", context_settings=context_settings, cls=command_class)
    @click.argument("base", metavar="BASE", type=click.Path(path_type=Path))
    @click.argument("new", metavar="NEW", type=click.Path(path_type=Path))
    @click.option(
        "--fail-on-new",
        is_flag=False,
        flag_value="low",
        default=None,
        type=click.Choice(_SEVERITIES, case_sensitive=False),
        help=(
            "Exit 1 when a new finding is at or above this severity. "
            "With no value, the threshold is low, so info does not fail. "
            "Pass it after the report paths, or as --fail-on-new=high."
        ),
    )
    @click.option(
        "--json",
        "json_path",
        type=click.Path(dir_okay=False, path_type=Path),
        help="Write the machine-readable diff to this path.",
    )
    def report_diff(base: Path, new: Path, fail_on_new: str | None, json_path: Path | None) -> None:
        """Compare two JSON reports and list new and fixed findings.

        BASE is the earlier ``-r json`` report and NEW is the report to review.
        Findings match on stable finding ID and per-location occurrence ID,
        then by file in line order, so a moved line stays unchanged. Findings
        from validators that only one report ran are excluded with a warning.
        Exit 0 unless ``--fail-on-new`` matches. Exit 2 when an input is
        unreadable, not a SkillEvaluator JSON report, or incomplete, or with
        ``--fail-on-new`` when no validator ran in both reports. A version
        mismatch warns and still compares.
        """
        from skillevaluator.reporting.console_ui import make_view_console
        from skillevaluator.reporting.report_diff import (
            ReportDiffError,
            diff_reports,
            load_report,
            reaches_threshold,
            render_json,
            render_text,
        )

        try:
            compared = diff_reports(load_report(base), load_report(new))
        except ReportDiffError as exc:
            raise _ReportInputError(str(exc)) from exc
        render_text(compared, make_view_console())
        if json_path is not None:
            _write_diff(json_path, render_json(compared))
        if fail_on_new is not None and not compared.comparable:
            raise _ReportInputError(
                "no validator ran in both reports, so no finding was compared; "
                "--fail-on-new needs at least one validator in common"
            )
        if fail_on_new is not None and any(reaches_threshold(item.severity, fail_on_new) for item in compared.new):
            raise SystemExit(1)

    return report_diff


def _write_diff(path: Path, text: str) -> None:
    """Write the diff with the report writer, which refuses symlinked parents."""
    from skillevaluator.reporting.base import UnsafeReportPathError, _write_report_atomically

    # An undecodable file name reaches a saved report as a lone surrogate;
    # write it as a JSON escape, as ReporterBase.save does, instead of failing.
    payload = text.encode("utf-8", "backslashreplace")
    try:
        _write_report_atomically(path, payload)
    except UnsafeReportPathError as exc:
        raise _ReportInputError(" ".join(f"cannot write diff {path}: {exc.message}".split())) from exc
    except OSError as exc:
        detail = " ".join((exc.strerror or str(exc)).split())
        raise _ReportInputError(" ".join(f"cannot write diff {path}: {detail}".split())) from exc
