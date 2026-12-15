# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep ``docs/cli-reference.mdx`` in step with the live Click command tree.

The page claims to list every command and flag. These tests walk the real tree,
so a new visible command or long option fails until the page names it. Hidden
commands and hidden options stay undocumented on purpose and are skipped.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import click
from tests.changelog_entries import changelog_entry, newer_than_0_9_0

from skillevaluator.cli import cli
from skillevaluator.cli_plugin_evaluation import BUNDLE_RUN_OPTION_NAMES

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "cli-reference.mdx"
TIER_GROUPS = {"tier1", "tier2", "tier3"}


def _runnable_commands(group: click.Group, prefix: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], click.Command]]:
    """Yield every visible command that does work, with its full path.

    A pure group such as ``ci`` is skipped. A tier group also runs a direct
    ``tierN PATH`` workflow, so that workflow's options count under the tier's name.
    """
    context = click.Context(group)
    workflow = getattr(group, "workflow", None)
    if prefix and workflow is not None and not workflow.hidden:
        yield prefix, workflow
    for name in group.list_commands(context):
        command = group.get_command(context, name)
        if command is None or command.hidden:
            continue
        if isinstance(command, click.Group):
            yield from _runnable_commands(command, (*prefix, name))
        else:
            yield (*prefix, name), command


def _long_options(command: click.Command) -> list[str]:
    """Return every visible long option name, including secondary names such as ``--no-llm``."""
    names: list[str] = []
    for parameter in command.params:
        if not isinstance(parameter, click.Option) or parameter.hidden:
            continue
        names.extend(name for name in (*parameter.opts, *parameter.secondary_opts) if name.startswith("--"))
    return names


def _mentioned(text: str, token: str) -> bool:
    """Match ``token`` as a whole word, so ``--tiers`` is not satisfied by ``--tiers-extra``."""
    return re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", text) is not None


def missing_commands(root: click.Group, page: str) -> list[str]:
    """Return visible commands that the page never names."""
    missing = []
    for path, _command in _runnable_commands(root):
        full = " ".join(path)
        leaf = path[-1]
        names = [full] if path[0] not in TIER_GROUPS or len(path) == 1 else [full, leaf]
        if not any(_mentioned(page, name) for name in names):
            missing.append(full)
    return missing


def missing_options(root: click.Group, page: str) -> list[str]:
    """Return ``command --flag`` strings for visible long options the page never names."""
    missing = []
    for path, command in _runnable_commands(root):
        for name in _long_options(command):
            if not _mentioned(page, name):
                missing.append(f"{' '.join(path)} {name}")
    return missing


def test_every_visible_command_is_named_in_the_cli_reference() -> None:
    missing = missing_commands(cli, REFERENCE.read_text(encoding="utf-8"))
    assert not missing, (
        "These commands are visible in `skillevaluator --help` but missing from docs/cli-reference.mdx. "
        f"Add them to the command map and give each a section: {missing}"
    )


def test_every_visible_long_option_is_documented_in_the_cli_reference() -> None:
    missing = missing_options(cli, REFERENCE.read_text(encoding="utf-8"))
    assert not missing, (
        "These visible options are missing from docs/cli-reference.mdx. Edit that page to add a row "
        "for each, or mark the option hidden if it is a compatibility alias: " + ", ".join(missing)
    )


def test_guard_ignores_hidden_commands_and_options() -> None:
    @click.group()
    def root() -> None:
        pass

    @root.command("shown")
    @click.option("--known", is_flag=True)
    @click.option("--flip/--no-flip", default=False)
    @click.option("--legacy", is_flag=True, hidden=True)
    @click.option("-s", "--short-and-long")
    def shown(known: bool, flip: bool, legacy: bool, short_and_long: str) -> None:
        pass

    @root.command("secret", hidden=True)
    @click.option("--never-documented", is_flag=True)
    def secret(never_documented: bool) -> None:
        pass

    @root.group("team")
    def team() -> None:
        pass

    @team.command("sync")
    @click.option("--force", is_flag=True)
    def sync(force: bool) -> None:
        pass

    page = "`shown` `team sync` --known --flip --no-flip --short-and-long --force"
    assert missing_commands(root, page) == []
    assert missing_options(root, page) == []
    assert missing_options(root, "`shown` `team sync` --known --flip --short-and-long --force") == ["shown --no-flip"]
    assert missing_commands(root, "`shown` --known --flip --no-flip --short-and-long --force") == ["team sync"]
    # A flag that only appears as a prefix of another does not count.
    assert missing_options(root, "`shown` `team sync` --known --flip --no-flip --short-and-long --force-all") == [
        "team sync --force"
    ]


def _section(page: str, heading: str) -> str:
    """The text of one level-two section: from its heading to the next level-two heading."""
    start = page.find(f"\n## {heading}\n")
    assert start != -1, f"docs/cli-reference.mdx has no '## {heading}' section"
    end = page.find("\n## ", start + 1)
    return page[start:] if end == -1 else page[start:end]


def _flag_cells(section: str) -> list[str]:
    """The first cell of each table row, where the page names a flag (``\\|`` in a cell is not a separator)."""
    return [re.split(r"(?<!\\)\|", line)[1] for line in section.splitlines() if line.startswith("| `")]


def _undocumented_bundle_run_options(command: click.Command, section: str) -> list[str]:
    cells = _flag_cells(section)
    parameters = {parameter.name: parameter for parameter in command.params}
    options = [
        option
        for name in BUNDLE_RUN_OPTION_NAMES
        for option in (*parameters[name].opts, *parameters[name].secondary_opts)
    ]
    return [option for option in options if not any(_mentioned(cell, option) for cell in cells)]


def test_validate_section_documents_the_bundle_run_options() -> None:
    section = _section(REFERENCE.read_text(encoding="utf-8"), "validate")

    missing = _undocumented_bundle_run_options(cli.commands["validate"], section)

    assert not missing, f"The validate section has no flag row for: {missing}"


def test_evaluate_plugin_section_documents_the_bundle_run_options() -> None:
    # The whole-page check is met by any row, so the command's own section is checked too: --trial-retries is new.
    section = _section(REFERENCE.read_text(encoding="utf-8"), "tier3 evaluate-plugin")

    missing = _undocumented_bundle_run_options(cli.commands["tier3"].commands["evaluate-plugin"], section)

    assert not missing, f"The tier3 evaluate-plugin section has no flag row for: {missing}"


def _flag_row(section: str, option: str) -> str:
    """The one table row of a section whose first cell names ``option``."""
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    (row,) = [line for cell, line in zip(_flag_cells(section), rows, strict=True) if _mentioned(cell, option)]
    return row


def test_validate_section_documents_the_report_only_plugin_quality_score() -> None:
    # The quality rows were written for skills. A plugin target also gets a score of its own parts.
    section = _section(REFERENCE.read_text(encoding="utf-8"), "validate")

    checks = _flag_row(section, "--checks")
    assert "report-only [score for the plugin's own parts]" in checks
    assert "`plugin_quality`" in checks
    assert "A plugin's own quality score is report-only" in _flag_row(section, "--min-score")
    assert "is not gated by it" in _flag_row(section, "--min-score")
    config = _flag_row(section, "--plugin-quality-config")
    assert "counts the plugin's own always-on text, not its bundled skills" in config
    assert "Plugin targets only: for any other target the option is a usage error (exit code 2)" in config


def test_tier3_evaluate_agents_row_follows_the_help_on_the_nemo_gym_backend() -> None:
    # Hermes is tied to Docker and NVIDIA Build on Harbor only; --backend nemo-gym runs it, and Pi, on Gym's endpoint.
    agents = _flag_row(_section(REFERENCE.read_text(encoding="utf-8"), "tier3 evaluate"), "--agents")

    assert "Comma-separated Tier 3 agents." in agents
    assert "`hermes` (on Harbor, Docker with NVIDIA Build only;" in agents
    assert "With `--backend nemo-gym`, every agent, `hermes` and `pi` included, uses" in agents
    assert "the model endpoint configured for NeMo Gym" in agents


def test_changelog_announces_the_plugin_quality_score_and_its_option() -> None:
    # Found by its opening words in any section, so a release that moves Unreleased into a dated section keeps it valid.
    release, subsection, entry = changelog_entry("- Tier 1 plugin validation reports a quality score")

    assert subsection == "### Added"
    assert newer_than_0_9_0(release), release
    assert "The JSON report has a new `plugin_quality` object" in entry
    assert "`validate --plugin-quality-config FILE` overlays the packaged `plugin-quality-default.yaml`" in entry
    assert "leaves out bundled skills and their hooks" in entry
    assert "as is the option on a target that is not a plugin" in entry
