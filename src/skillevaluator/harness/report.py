# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the advisory harness-compatibility panel and JSON block."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from skillevaluator.harness.evaluation import artifact_identity, evaluate_target
from skillevaluator.harness.overlay import PROFILES_DIR, ProfileError, load_profiles, profile_names
from skillevaluator.reporting.console_ui import AMBER, BRIGHT, FAINT, GREEN, MUTED, RED, SPIN, TEXT, WIDTH
from skillevaluator.utils.rich_markup import single_line_text, strip_terminal_controls
from skillevaluator.validators.harness import HARNESS_METADATA_KEY

if TYPE_CHECKING:
    from skillevaluator.models.result import ValidationResult

FOOTER = "Advisory by default; policy can change finding severities."
VERBOSE_HINT = "  Details and fixes: "
_STATUS = {
    "loads": ("✓", GREEN, "loads", TEXT),
    "degraded": ("!", AMBER, "degraded", f"bold {AMBER}"),
    "not_loaded": ("✗", RED, "NOT LOADED", f"bold {RED}"),
    "pending": ("○", FAINT, "", FAINT),
}
_EFFECT = {
    "not_loaded": ("✗", RED, "NOT LOADED"),
    "degraded": ("!", AMBER, "degraded"),
    "advisory": ("·", MUTED, "note"),
}
_RANK = {"advisory": 0, "degraded": 1, "not_loaded": 2}

Block = dict[str, list[dict[str, Any]]]


def harness_block(results: Iterable[ValidationResult]) -> Block:
    """Collect the per-skill harness rows recorded by the ``harness`` check."""
    block: Block = {}
    for result in results:
        block.update((result.metadata or {}).get(HARNESS_METADATA_KEY) or {})
    return block


def harness_note(block: Block) -> str | None:
    """Summarize affected artifacts and harnesses by verdict."""
    parts = []
    for status, limited, verb in (
        ("not_loaded", None, "won't load in"),
        ("degraded", False, "loads degraded in"),
        ("degraded", True, "needs further assessment in"),
    ):
        matched = [
            (source, row)
            for source, rows in block.items()
            for row in rows
            if row["status"] == status
            and (
                limited is None
                or (row.get("coverage", "assessed") != "assessed" or row.get("delivery_status") == "conditional")
                == limited
            )
        ]
        artifacts = {artifact_identity(source, row) for source, row in matched}
        names = sorted({row["harness"] for _, row in matched})
        if names:
            kinds = {kind for kind, _ in artifacts}
            noun = "skill" if kinds == {"skill"} else "plugin" if kinds == {"plugin"} else "artifact"
            subject = noun if len(artifacts) == 1 else f"{len(artifacts)} {noun}s"
            if limited and len(artifacts) > 1:
                verb = "need further assessment in"
            parts.append(f"{subject} {verb} {', '.join(names)}")
    return " · ".join(parts) or None


def _printable(value: Any) -> Any:
    """Copy block rows with terminal escape sequences and control characters removed from every string."""
    if isinstance(value, str):
        return strip_terminal_controls(value)
    if isinstance(value, dict):
        return {key: _printable(item) for key, item in value.items()}
    return [_printable(item) for item in value] if isinstance(value, list) else value


def _glyph(row: dict[str, Any]) -> tuple[str, str]:
    if row["status"] == "checking":
        return SPIN[int(time.time() * 8) % len(SPIN)], f"bold {BRIGHT}"
    glyph, color, _, _ = _STATUS[row["status"]]
    return glyph, f"bold {color}"


def _summary_line(rows: list[dict[str, Any]], prefix: str = "") -> Text:
    line = Text(prefix, style=f"bold {TEXT}")
    for index, row in enumerate(rows):
        glyph, style = _glyph(row)
        line.append("   " if index else "", style="")
        line.append(f"{glyph}\u00a0", style=style)
        line.append(row["harness"], style=TEXT if row["status"] not in ("pending", "checking") else MUTED)
    return line


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'s' if count != 1 else ''}"


def _compact_grid(rows: list[dict[str, Any]]) -> Table | None:
    """Summarize each flagged harness and surface incomplete MCP discovery."""
    grid = Table.grid(padding=(0, 2), expand=True)
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1, style=TEXT)
    grid.add_column(no_wrap=True, style=MUTED, justify="right")
    for row in rows:
        findings = row.get("findings") or []
        if row["status"] in ("pending", "checking") or not findings:
            continue
        worst = max(findings, key=lambda finding: _RANK[finding["effect"]])
        mcp_warning = next(
            (
                finding
                for finding in findings
                if finding["effect"] == "advisory" and finding.get("id") == "CC-PLUGIN-MCP-LIMITS"
            ),
            None,
        )
        problems = sum(finding["effect"] != "advisory" for finding in findings)
        notes = len(findings) - problems - (mcp_warning is not None)
        glyph, color, label, _ = _STATUS[row["status"]]
        more = [f"+{problems - 1} more"] if problems > 1 else []
        more += [_plural(notes, "note")] if notes else []
        if worst["effect"] == "advisory":
            summary = Text(label, TEXT)
        else:
            summary = Text.assemble(
                (worst.get("outcome") or label, f"bold {color}"), ("  ", ""), (worst["message"], TEXT)
            )
        if mcp_warning is not None:
            summary.append(f"\n{mcp_warning['message']}", style=AMBER)
        grid.add_row(Text(f"{glyph} {row['harness']}", f"bold {color}"), summary, ", ".join(more))
    return grid if grid.row_count else None


def _catalog_line(rows: list[dict[str, Any]]) -> Text | None:
    catalog = next((row["catalog"] for row in rows if row.get("catalog")), None)
    if not catalog or catalog.get("size", 0) < 2:
        return None
    folder = catalog["folder"].replace(str(Path.home()), "~", 1) if catalog["folder"] else "this folder"
    return Text.assemble(
        ("catalog  ", MUTED), (f"{catalog['size']} skills in {folder} ({catalog['desc_chars']:,} desc chars)", TEXT)
    )


def _detail_grid(rows: list[dict[str, Any]], verbose: bool) -> Table | None:
    """Every finding with its fix, under a line naming the harness, its status and verified version."""
    grid = Table.grid(padding=(0, 2), expand=True)
    grid.add_column(no_wrap=True)
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1)
    for row in rows:
        if row["status"] in ("pending", "checking"):
            continue
        glyph, color, label, _ = _STATUS[row["status"]]
        version = f"verified {row.get('verified_version', '')}, {row.get('verified_date', '')}"
        grid.add_row(
            Text(f"{glyph} {row['harness']}", f"bold {color}"), Text(label, f"bold {color}"), Text(version, MUTED)
        )
        for finding in row.get("findings") or []:
            glyph, color, label = _EFFECT[finding["effect"]]
            grid.add_row(
                "",
                Text(f"{glyph} {label}", f"bold {color}" if finding["effect"] != "advisory" else MUTED),
                Text.assemble(
                    (finding["message"], TEXT),
                    (f"  [{finding['id']}]", MUTED),
                    *([("\n→ ", GREEN), (finding["fix"], MUTED)] if finding.get("fix") else []),
                    *([("\n  applies: ", MUTED), (finding["versions"], MUTED)] if finding.get("versions") else []),
                    *(
                        [("\n  confidence: ", MUTED), (finding["confidence"], MUTED)]
                        if verbose and finding.get("confidence")
                        else []
                    ),
                ),
            )
    return grid if grid.row_count else None


_LISTING = {
    "cut": "cut to {limit} chars",
    "name_only": "name only",
    "dropped": "not listed",
    "hidden": "hidden (not in the model list)",
    "shortened": "shortened (over list budget)",
}


def _listing_grid(rows: list[dict[str, Any]]) -> Table | None:
    grid = Table.grid(padding=(0, 2), expand=True)
    grid.add_column(no_wrap=True, style=TEXT)
    grid.add_column(no_wrap=True, style=MUTED)
    grid.add_column(ratio=1, style=MUTED)
    for row in rows:
        listed = row.get("listed") or {}
        if listed.get("mode", "full") == "full":
            continue
        text = listed.get("text", "")
        shown = f"“{text[:57]}…”" if len(text) > 57 else f"“{text}”" if text else "-"
        # Rich parses a plain string cell as markup: "[/bold]" in a description would raise
        # MarkupError and "[link=...]" would become a terminal hyperlink. A Text cell prints as it is.
        mode = _LISTING[listed["mode"]].format(limit=listed.get("limit", ""))
        grid.add_row(Text(row["harness"]), Text(mode), Text(shown))
    return grid if grid.row_count else None


def _subtitle(rows: list[dict[str, Any]]) -> tuple[Text, str]:
    done = [row for row in rows if row["status"] not in ("pending", "checking")]
    if len(done) < len(rows):
        return Text(f"checking {len(done)}/{len(rows)}", MUTED), FAINT
    total = len(rows)
    for status, label, color in (("not_loaded", "not loaded", RED), ("degraded", "degraded", AMBER)):
        count = sum(row["status"] == status for row in rows)
        if count:
            glyph = _STATUS[status][0]
            return Text(f"{glyph} {count} of {total} {label}", f"bold {color}"), color
    return Text(f"✓ {total} of {total} load", f"bold {GREEN}"), GREEN


def harness_panel(
    block: Block,
    *,
    title: str = "Harness compatibility",
    footer: str | None = FOOTER,
    verbose: bool = False,
    width: int = WIDTH,
    verbose_flag: str = "--verbose",
) -> Panel:
    """One panel: a ✓/!/✗ line per skill, then its worst finding per harness (every finding with ``verbose``).

    Names, descriptions, paths and messages come from the target and its profiles, so they are printed
    as literal text without terminal control characters. ``verbose_flag`` is how the running command
    spells its verbose option.
    """
    parts: list[Any] = []
    many = len(block) > 1
    # Keys stay as they are, so two folders that differ only in control characters keep separate rows.
    block = {skill: _printable(rows) for skill, rows in block.items()}
    all_rows = [row for rows in block.values() for row in rows]
    for skill, rows in block.items():
        if parts:
            parts.append(Text())
        catalog = _catalog_line(rows)
        if catalog is not None:
            parts.extend([catalog, Text()])
        parts.append(_summary_line(rows, f"{strip_terminal_controls(Path(skill).name)}   " if many else ""))
        if rows and rows[0].get("parent_plugin"):
            parts.append(Text("Skill content; delivery requires the parent plugin to load.", MUTED))
        coverage = sorted({row["coverage"] for row in rows if row.get("coverage", "assessed") != "assessed"})
        if coverage:
            parts.append(Text(f"Coverage: {', '.join(coverage)}", AMBER))
        grid = _detail_grid(rows, verbose) if verbose else _compact_grid(rows)
        if grid is not None:
            parts.extend([Text(), grid])
        listing = _listing_grid(rows) if verbose else None
        if listing is not None:
            parts.extend([Text(), Text("Description in the model's skill list (from the profile):", MUTED), listing])
    flagged = any(row.get("findings") for row in all_rows)
    if footer and (flagged or verbose):
        parts.extend([Text(), Text(footer + ("" if verbose else VERBOSE_HINT + verbose_flag), MUTED)])
    subtitle, border = _subtitle(all_rows)
    return Panel(
        Group(*parts),
        box=box.ROUNDED,
        border_style=border,
        width=width,
        padding=(0, 2),
        title=Text(strip_terminal_controls(title), f"bold {TEXT}"),
        title_align="left",
        subtitle=subtitle,
        subtitle_align="right",
    )


def harness_version_names(profiles_dir: Path | None) -> set[str]:
    """Harness names a version may name in a profile folder; a folder with no profile files is a ``ProfileError``."""
    names = profile_names(profiles_dir)
    if not names:
        directory = profiles_dir or PROFILES_DIR
        raise ProfileError(f"No harness profiles (*.yaml) found in {directory}")
    return set(names)


def write_json_block(json_report: Path, block: Block) -> None:
    """Add the ``harness_compatibility`` block to an existing JSON report."""
    if json_report.exists():
        data = json.loads(json_report.read_text(encoding="utf-8"))
        data[HARNESS_METADATA_KEY] = block
        json_report.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_harness_json(json_path: Path, block: Block) -> None:
    """Write the standalone ``harness_compatibility`` JSON file, reporting an unwritable path cleanly."""
    try:
        json_path.write_text(json.dumps({"harness_compatibility": block}, indent=2), encoding="utf-8")
    except OSError as exc:
        detail = " ".join((exc.strerror or str(exc)).split())
        raise click.ClickException(
            f"Cannot write harness compatibility JSON to {single_line_text(str(json_path))}: {detail}"
        ) from exc


def plugin_key(root: Path) -> str:
    """Block key of a plugin's own rows. It is a label, not a path: no folder has this name under the plugin."""
    return f"{root} (plugin)"


def schema_hints(block: Block, target: Path, skill_manifest: Path | None) -> Iterable[str]:
    """Report Tier 1 schema issues for the skills in a harness compatibility block.

    The lines name folders and quote schema errors, and the caller prints them as they are. Terminal
    escape sequences and control characters are removed. So is a carriage return, which Rich drops
    from the panels and which would let the rest of a name overwrite the start of the line. Each hint
    is one line: a line break in a name becomes a space, so the name cannot start a line of its own.
    """
    for hint in _schema_hints(block, target, skill_manifest):
        yield " ".join(strip_terminal_controls(hint).replace("\r", "").splitlines())


def _schema_hints(block: Block, target: Path, skill_manifest: Path | None) -> Iterable[str]:
    from skillevaluator.validators.schema import SchemaValidator

    validator = SchemaValidator()
    for skill, rows in block.items():
        # Bundled children were assessed from a bounded snapshot. Do not open
        # their original trees again just to produce an optional schema hint.
        if not rows or rows[0].get("artifact_type") != "skill" or rows[0].get("parent_plugin"):
            continue
        skill_path = Path(skill)
        names = [p.name for p in skill_path.iterdir()] if skill_path.is_dir() else []
        # The selected file keeps its identity when a differently cased sibling exists.
        selected = skill_manifest if skill_path == target else None
        if "SKILL.md" not in names and any(n.casefold() == "skill.md" for n in names):
            yield (
                f"Tier 1 schema also fails for {skill_path.name}: no canonical SKILL.md "
                "(pi additionally loads Skill.md and skill.md at some depths). "
                "Run `skillevaluator validate --tiers 1` for details."
            )
            if selected is None:
                continue
        schema = validator.validate(skill_path, manifest=selected)
        if not schema.passed and schema.errors:
            name = selected.name if selected else skill_path.name
            yield (
                f"Tier 1 schema also fails for {name}: {schema.errors[0].split(' in /', 1)[0]}. "
                "Run `skillevaluator validate --tiers 1` for details."
            )


def run_harness_check(
    target: Path,
    harness: str,
    profiles_dir: Path | None,
    *,
    console: Console,
    verbose: bool = False,
    config: dict[str, Any] | None = None,
    skill_manifest: Path | None = None,
) -> Block:
    """Render the typed skill/plugin assessment used by the Tier 1 validator."""
    profiles = load_profiles(harness, profiles_dir)
    width = max(60, min(WIDTH, console.width))
    block = evaluate_target(target, profiles, config, skill_manifest=skill_manifest)
    for source, rows in block.items():
        plugin = rows[0].get("artifact_type") == "plugin"
        title = (
            f"Plugin compatibility · {rows[0].get('plugin_name', Path(source).name)}"
            if plugin
            else f"Harness compatibility · {Path(source).name}"
        )
        console.print(harness_panel({source: rows}, title=title, verbose=verbose, width=width, verbose_flag="-v"))
        console.print()
    return block
