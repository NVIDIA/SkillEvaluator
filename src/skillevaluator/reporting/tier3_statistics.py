# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Table rows for the advisory Tier 3 run statistics, shared by every report.

The terminal, the Markdown report and the HTML report render the same cells
from these tables. The statistics are the per-agent ``lift_uncertainty``,
``power_planning`` and ``reliability`` blocks. They are advisory: nothing here
changes a score, verdict or exit code. Every value is read defensively, since a
saved run's ``statistics.json`` is untrusted input; a value that is missing or
out of range shows as ``N/A``, except that a withheld minimum detectable lift
is described by the block's ``reason``. Each renderer escapes agent names for
its own format.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

from rich.table import Table
from rich.text import Text

from skillevaluator.constants import LIFT_BOOTSTRAP_CONFIDENCE, LIFT_CI_MIN_PAIRED_CASES
from skillevaluator.subject_wording import reword
from skillevaluator.tier3.harbor.metrics import finite_number

if TYPE_CHECKING:
    from rich.console import Console

#: Title of the terminal, Markdown and HTML tables for the paired-case lift interval.
LIFT_TITLE = "Lift Uncertainty (advisory)"
#: The same for the advisory power plan derived from the same paired differences.
POWER_TITLE = "Power Analysis (advisory)"
#: The same for pass^k beside pass@k.
RELIABILITY_TITLE = "Reliability (advisory)"
#: The explanation printed with the statistics tables.
STATISTICS_NOTE = (
    "Advisory statistics. Intervals resample whole cases and describe this run only. "
    "The paired-case lift estimate can differ from the scored Skill Lift when cases are scored on different metrics."
)
#: The extra caveat printed only when the power plan has a row.
POWER_NOTE = (
    "The power plan is an approximation from this run's own spread and is rough at small case counts. "
    "The minimum detectable lift describes the design: do not compare it with the observed lift to decide "
    "whether that lift is real; the interval above answers that question."
)
LIFT_HEADERS = (
    "Agent",
    "Paired-case lift estimate",
    f"{round(LIFT_BOOTSTRAP_CONFIDENCE * 100)}% interval",
    "Precision",
    "Paired cases",
)
POWER_HEADERS = ("Agent", "Paired cases", "Minimum detectable lift", "Cases for target lift")
RELIABILITY_HEADERS = ("Agent", "Arm", "pass@k", "pass^k", "Attempts (k)")
_ARMS = (("with_skill", "With skill"), ("without_skill", "Baseline"))
_PRECISIONS = frozenset({"insufficient", "low", "adequate"})
_MAX_AGENTS = 64
_NA = "N/A"


@dataclass(frozen=True)
class StatisticsRow:
    """One agent's cells after its name; ``note`` is shown under the table."""

    agent: str
    cells: tuple[str, ...]
    note: str | None = None


@dataclass(frozen=True)
class StatisticsTable:
    """A titled table; the first ``left_columns`` columns, the agent name included, are left-aligned."""

    title: str
    headers: tuple[str, ...]
    rows: list[StatisticsRow]
    left_columns: int


def statistics_note(tables: Sequence[StatisticsTable]) -> str:
    """The advisory note, with the power-plan caveat only when that table has rows."""
    if any(table.title == POWER_TITLE for table in tables):
        return f"{STATISTICS_NOTE} {POWER_NOTE}"
    return STATISTICS_NOTE


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: object, low: float, high: float) -> float | None:
    """Return *value* as a finite number within ``[low, high]``, else ``None``; booleans are not numbers."""
    number = finite_number(value)
    return number if number is not None and low <= number <= high else None


def _count(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 1_000_000_000 else None


def _percent(value: object) -> str:
    number = _number(value, 0.0, 1.0)
    return _NA if number is None else f"{number * 100:.0f}%"


def _agent_items(agents: object) -> list[tuple[str, Mapping[str, Any]]]:
    return [
        (name, agent)
        for name, agent in islice(_mapping(agents).items(), _MAX_AGENTS)
        if isinstance(name, str) and isinstance(agent, Mapping)
    ]


def _lift_row(name: str, agent: Mapping[str, Any]) -> StatisticsRow | None:
    interval = _mapping(_mapping(agent.get("lift_uncertainty")).get("effectiveness"))
    estimate = _number(interval.get("estimate"), -1.0, 1.0)
    if estimate is None:
        return None
    low, high = _number(interval.get("ci_low"), -1.0, 1.0), _number(interval.get("ci_high"), -1.0, 1.0)
    text = _NA if low is None or high is None else f"[{low:+.2f}, {high:+.2f}]"
    if text != _NA and interval.get("ci_includes_zero") is True:
        text += " includes zero"
    cases, expected = _count(interval.get("n_cases")), _count(interval.get("expected_cases"))
    note = None
    if interval.get("partial") is True:
        note = f"partial: {cases} of {expected} expected cases" if cases is not None and expected else "partial"
    precision = interval.get("precision")
    cells = (
        f"{estimate:+.2f}",
        text,
        precision if isinstance(precision, str) and precision in _PRECISIONS else _NA,
        _NA if cases is None else str(cases),
    )
    return StatisticsRow(name, cells, note)


def _power_row(name: str, agent: Mapping[str, Any]) -> StatisticsRow | None:
    """The advisory power plan: its paired cases, minimum detectable lift and target-lift case count."""
    block = _mapping(agent.get("power_planning"))
    if not block:
        return None
    cases = _count(block.get("n_cases"))
    if cases is None:
        # Only unknown keys: no row, as for a lift block without an estimate.
        return None
    reason = block.get("reason")
    detectable = _number(block.get("minimum_detectable_lift"), 0.0, 10.0)
    if reason == "too_few_pairs":
        detectable_text = f"too few paired cases (n<{LIFT_CI_MIN_PAIRED_CASES})"
    elif detectable is not None:
        if detectable > 1.0:
            detectable_text = "> 1.00 (not detectable at this size)"
        elif detectable < 0.005:
            detectable_text = "< 0.01"
        else:
            detectable_text = f"{detectable:.2f}"
    elif "minimum_detectable_lift" in block and block["minimum_detectable_lift"] is None and reason == "no_spread":
        detectable_text = "no spread in paired differences"
    else:
        detectable_text = _NA
    required = _mapping(block.get("required_cases"))
    target = _number(required.get("target_lift"), 0.0, 1.0)
    needed = _count(required.get("n"))
    planned = _count(required.get("n_unfloored"))
    if needed is None:
        needed_text = _NA
    elif target is None:
        needed_text = str(needed)
    elif planned is not None and planned != needed:
        needed_text = f"{needed} (unfloored {planned}, target {target:+.2f})"
    else:
        needed_text = f"{needed} (target {target:+.2f})"
    expected = _count(block.get("expected_cases"))
    note = None
    if block.get("partial") is True:
        note = f"partial: {cases} of {expected} expected cases" if expected else "partial"
    return StatisticsRow(name, (str(cases), detectable_text, needed_text), note)


def _reliability_rows(name: str, agent: Mapping[str, Any]) -> list[StatisticsRow]:
    """One row per arm that made more than one attempt per case and has a pass^k.

    With a single attempt pass^k equals pass@k, and an early stop leaves pass^k
    unknown, so the row would repeat what the report already shows.
    """
    reliability = _mapping(agent.get("reliability"))
    rows = []
    for arm, label in _ARMS:
        summary = _mapping(reliability.get(arm))
        k = _count(summary.get("k"))
        if not k or k < 2 or _number(summary.get("pass_hat_k"), 0.0, 1.0) is None:
            continue
        cells = (reword(label), _percent(summary.get("pass_at_k")), _percent(summary.get("pass_hat_k")), str(k))
        rows.append(StatisticsRow(name, cells))
    return rows


def statistics_tables(agents: object) -> list[StatisticsTable]:
    """Return the paired-case lift, power plan and reliability tables for agents with usable rows."""
    lift: list[StatisticsRow] = []
    power: list[StatisticsRow] = []
    reliability: list[StatisticsRow] = []
    for name, agent in _agent_items(agents):
        if row := _lift_row(name, agent):
            lift.append(row)
        if row := _power_row(name, agent):
            power.append(row)
        reliability.extend(_reliability_rows(name, agent))
    return [
        StatisticsTable(title, headers, rows, left_columns)
        for title, headers, rows, left_columns in (
            (LIFT_TITLE, LIFT_HEADERS, lift, 1),
            (POWER_TITLE, POWER_HEADERS, power, 1),
            (RELIABILITY_TITLE, RELIABILITY_HEADERS, reliability, 2),
        )
        if rows
    ]


def render_statistics_tables(console: Console, agents: object, *, text: Callable[[str], str] = str) -> bool:
    """Print the paired-case lift interval and reliability tables and the note.

    Returns whether anything printed. ``text`` makes agent names safe for the
    console, for example by redacting secrets. Cells are plain text, never
    console markup.
    """
    tables = statistics_tables(agents)
    if not tables:
        return False
    for statistics in tables:
        table = Table(title=statistics.title, show_header=True, header_style="bold")
        for index, header in enumerate(statistics.headers):
            table.add_column(
                header,
                justify="left" if index < statistics.left_columns else "right",
                style="bold" if index == 0 else "",
            )
        for row in statistics.rows:
            table.add_row(Text(text(row.agent)), *(Text(cell) for cell in row.cells))
        console.print(table)
        for row in statistics.rows:
            if row.note:
                console.print(Text(f"  {text(row.agent)}: {row.note}", style="dim"))
    console.print(Text(f"  {reword(statistics_note(tables))}", style="dim"))
    return True


def statistics_markdown_lines(
    agents: object,
    *,
    heading: str,
    agent_label: Callable[[str], str],
) -> list[str]:
    """Return a Markdown statistics section, or ``[]`` when there is nothing to show.

    ``agent_label`` escapes an agent name for a table cell.
    """
    tables = statistics_tables(agents)
    if not tables:
        return []
    out = [heading, "", reword(statistics_note(tables)), ""]
    for table in tables:
        rule = (
            "|" + "|".join("---" if index < table.left_columns else "---:" for index in range(len(table.headers))) + "|"
        )
        out.extend([f"**{table.title}**", "", _row(table.headers), rule])
        out.extend(_row((agent_label(row.agent), *row.cells)) for row in table.rows)
        out.append("")
        notes = [f"- {agent_label(row.agent)}: {row.note}" for row in table.rows if row.note]
        if notes:
            out.extend([*notes, ""])
    return out


def _row(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(cells) + " |"


def statistics_section(agents: object) -> dict[str, Any] | None:
    """Return the HTML report's statistics tables and note, or ``None`` without anything to show."""
    tables = statistics_tables(agents)
    return {"tables": tables, "note": reword(statistics_note(tables))} if tables else None
