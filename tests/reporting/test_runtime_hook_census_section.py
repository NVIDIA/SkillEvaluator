# SPDX-License-Identifier: Apache-2.0
"""The hook census section and the loading notes of the retained runtime evidence."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest
from test_private_runtime_projection import api, sample, sections

from skillevaluator.reporting.plugin_runtime import SECTIONS
from skillevaluator.reporting.plugin_runtime_io import (
    load_plugin_runtime_report,
    runtime_report_from_payload,
    save_plugin_runtime_report,
)
from skillevaluator.tier3.eval_core.runtime_evidence import parse_hook_census, summarize_hook_census

PRE = "hooks/hooks.json#PreToolUse[0].hooks[0]"
STOP = "hooks/hooks.json#Stop[0].hooks[0]"


def _census(*, lines: list[dict], staged: list[str], trials: int = 5, silent: int = 0) -> dict:
    """The per-arm block the observer stores: what the census wrapper wrote, plus the staged hook ids."""
    blocks = [parse_hook_census("\n".join(json.dumps(line) for line in lines)) for _ in range(trials - silent)]
    blocks += [parse_hook_census("")] * silent
    # A silent trial wrote no file: its block is the empty one, which is not a recorded census.
    blocks = [block if block["hooks"] else {**block, "status": "absent"} for block in blocks]
    return summarize_hook_census(blocks, staged=staged)


def _with_census(census: dict | None, *, mutate=None) -> dict:
    result = sample()
    summary = result["agents"]["claude-code"]["plugin_signals_summary"]["with_skill"]
    if census is not None:
        summary["hook_census"] = census
    if mutate:
        mutate(result)
    return result


def _line(hook_id: str, event: str, code: int = 0) -> dict:
    return {"hook_id": hook_id, "event": event, "exit_code": code, "duration_ms": 3}


def _payload(result: dict) -> dict:
    return api().project_plugin_runtime(result, provenance={"plugin": "fixture", "complete": True}).payload()


def _render_every_format(report) -> dict[str, str]:
    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting import (
        BenchmarkReporter,
        CLIReporter,
        HTMLReporter,
        JSONReporter,
        MarkdownReporter,
        SARIFReporter,
    )
    from skillevaluator.reporting.plugin_runtime_render import render_plugin_runtime_reports

    return render_plugin_runtime_reports(
        [ValidationResult(validator_name="retained")],
        report=report,
        reporters=[
            CLIReporter(),
            JSONReporter(include_timestamp=False),
            HTMLReporter(include_timestamp=False),
            MarkdownReporter(include_timestamp=False),
            SARIFReporter(include_timestamp=False),
            BenchmarkReporter(include_timestamp=False),
        ],
    )


# The section ----------------------------------------------------------------------------------------


def test_the_section_lists_each_staged_hook_with_what_the_census_recorded():
    census = _census(
        lines=[_line(PRE, "PreToolUse"), _line(PRE, "PreToolUse", 2), _line(PRE, "PreToolUse", 127)],
        staged=[PRE, STOP],
    )

    payload = _payload(_with_census(census))

    section = sections(payload)["hook_census"]
    assert section["title"] == "Hook census"
    assert section["columns"] == [
        "Agent",
        "Arm",
        "Hook",
        "Event",
        "Runs",
        "Failures",
        "Blocked",
        "Not started",
        "Trials",
    ]
    # Five trials each ran the hook three times: one allowed, one denied (exit 2), one that could not start.
    assert section["rows"] == [
        ["claude-code", "with_skill", PRE, "PreToolUse", 15, 5, 5, 5, 5],
        ["claude-code", "with_skill", STOP, None, 0, 0, 0, 0, 0],
    ]
    assert section["total"] == 2 and section["omitted"] == 0


def test_the_section_follows_the_loading_section_and_says_how_much_ran_and_that_it_is_best_effort():
    census = _census(lines=[_line(PRE, "PreToolUse")], staged=[PRE, STOP], trials=5, silent=2)

    payload = _payload(_with_census(census))

    keys = [section["key"] for section in payload["sections"]]
    assert keys.index("hook_census") == keys.index("loading") + 1
    notes = sections(payload)["hook_census"]["notes"]
    assert notes[0] == "claude-code/with_skill: 1 of 2 staged hooks ran; census recorded in 3 of 5 trials"
    assert "Best effort, not tamper-proof" in notes[-1]
    assert "0 runs means no record was found in inspected trials" in notes[-1]


def test_a_run_that_staged_no_hook_has_no_section():
    payload = _payload(_with_census(None))

    assert "hook_census" not in sections(payload)
    assert {section["key"] for section in payload["sections"]} == set(SECTIONS) - {"hook_census"}


def test_the_census_is_advisory_it_changes_neither_status_nor_evidence_completeness():
    with_census = _payload(_with_census(_census(lines=[], staged=[PRE])))
    without = _payload(_with_census(None))

    assert (
        with_census["status"] == without["status"] and with_census["evidence_complete"] is without["evidence_complete"]
    )
    complete = deepcopy(sample())
    complete["native_evidence"]["claude-code"].pop("listed")
    complete["native_evidence"]["claude-code"].pop("staged")
    complete["agents"]["claude-code"]["plugin_signals_summary"]["with_skill"]["hook_census"] = _census(
        lines=[], staged=[PRE]
    )
    assert _payload(complete)["status"] == "complete"
    assert sections(_payload(complete))["diagnostics"]["rows"] == []


def test_unreadable_census_files_invalid_lines_and_truncation_are_said_plainly():
    census = _census(lines=[_line(PRE, "PreToolUse")], staged=[PRE])
    census.update(n_trials_unreadable=2, invalid_lines=3, truncated=True)

    payload = _payload(_with_census(census))

    assert sections(payload)["hook_census"]["notes"][0] == (
        "claude-code/with_skill: 1 of 1 staged hook ran; census recorded in 5 of 5 trials; "
        "2 trials unreadable; 3 invalid lines; truncated"
    )
    assert payload["truncated"] is True


def test_census_values_are_sanitized_and_bounded_like_every_other_cell():
    hostile = _census(lines=[], staged=["\x1b[31m<script>token=fixture-not-a-real-secret</script>"])
    hostile["hooks"][0]["runs"] = float("nan")
    hostile["hooks"].extend([{"hook_id": f"h{index}", "event": "Stop", "runs": 1} for index in range(100)])

    payload = _payload(_with_census(hostile))

    text = json.dumps(payload, allow_nan=False)
    assert "fixture-not-a-real-secret" not in text and "\\u001b" not in text
    section = sections(payload)["hook_census"]
    assert section["rows"][0][4] is None
    assert len(section["rows"]) == 64 and section["omitted"] == 37


# Saved snapshots ----------------------------------------------------------------------------------------


def test_a_saved_snapshot_with_the_section_round_trips(tmp_path):
    report = api().project_plugin_runtime(
        _with_census(_census(lines=[_line(PRE, "PreToolUse")], staged=[PRE])), provenance={"plugin": "fixture"}
    )

    save_plugin_runtime_report(report, tmp_path)

    assert load_plugin_runtime_report(tmp_path).payload() == report.payload()


def test_a_snapshot_saved_before_the_section_existed_still_replays_in_every_format():
    payload = _payload(_with_census(None))
    # The thirteen sections every earlier snapshot has, and nothing else.
    assert len(payload["sections"]) == len(SECTIONS) - 1 == 13
    assert payload["schema_version"] == 1

    report = runtime_report_from_payload(deepcopy(payload))

    assert report.payload() == payload
    rendered = _render_every_format(report)
    assert set(rendered) == {"cli", "json", "html", "markdown", "sarif", "benchmark"}
    assert all("Hook census" not in document for document in rendered.values())


@pytest.mark.parametrize(
    "damage",
    [
        lambda sections_: sections_.pop(0),  # a required section missing
        lambda sections_: sections_.append(deepcopy(sections_[0])),  # a repeated section
        lambda sections_: sections_.__setitem__(
            0, {**sections_[0], "key": "other"}
        ),  # a section the page does not know
    ],
    ids=["required-section-missing", "section-repeated", "unknown-section"],
)
def test_the_optional_section_does_not_loosen_the_other_checks(damage):
    payload = _payload(_with_census(_census(lines=[_line(PRE, "PreToolUse")], staged=[PRE])))
    damage(payload["sections"])

    with pytest.raises(ValueError, match="Invalid runtime report section"):
        runtime_report_from_payload(payload)


# Every format ---------------------------------------------------------------------------------------------


def test_the_section_reaches_every_report_format_and_the_native_html_tab():
    from skillevaluator.reporting.plugin_evidence import build_plugin_evidence

    payload = _payload(_with_census(_census(lines=[_line(PRE, "PreToolUse")], staged=[PRE, STOP])))

    rendered = _render_every_format(payload)

    for name, document in rendered.items():
        assert "Hook census" in document and "1 of 2 staged hooks ran" in document, name
    assert json.loads(rendered["json"])["plugin_runtime"] == payload
    assert json.loads(rendered["sarif"])["runs"][0]["properties"]["pluginRuntime"] == payload
    assert 'id="plugin-runtime-hook_census"' in rendered["html"]
    agents_tab = build_plugin_evidence(runtime=payload)["agents"]
    assert "hook_census" in [section["key"] for section in agents_tab]


# What the observer stores -------------------------------------------------------------------------------


def test_a_staged_hook_that_no_trial_recorded_gets_a_row_with_no_runs():
    recorded = parse_hook_census(json.dumps(_line(PRE, "PreToolUse")))

    summary = summarize_hook_census([recorded, None], staged=[PRE, STOP, STOP, "  "])

    assert summary["n_staged_hooks"] == 2 and summary["n_staged_hooks_ran"] == 1
    assert summary["n_trials"] == 2 and summary["n_trials_with_census"] == 1
    assert [(row["hook_id"], row["event"], row["runs"], row["trials"]) for row in summary["hooks"]] == [
        (PRE, "PreToolUse", 1, 1),
        (STOP, "", 0, 0),
    ]
    assert summary["total_runs"] == 1


def test_a_record_for_an_id_that_was_not_staged_is_shown_but_not_counted_as_a_staged_hook_that_ran():
    recorded = parse_hook_census("\n".join(json.dumps(_line(hook_id, "Stop")) for hook_id in ("forged-hook", PRE)))

    summary = summarize_hook_census([recorded], staged=[PRE, STOP])

    assert {row["hook_id"] for row in summary["hooks"]} == {"forged-hook", PRE, STOP}
    assert summary["n_staged_hooks"] == 2 and summary["n_staged_hooks_ran"] == 1
    payload = _payload(_with_census(summary))
    assert sections(payload)["hook_census"]["notes"][0].startswith("claude-code/with_skill: 1 of 2 staged hooks ran")


def test_without_staged_hooks_the_summary_is_what_it_always_was():
    recorded = parse_hook_census(json.dumps(_line(PRE, "PreToolUse")))

    summary = summarize_hook_census([recorded])

    assert "n_staged_hooks" not in summary and "n_staged_hooks_ran" not in summary


def test_staged_ids_are_redacted_like_recorded_ones_and_bounded_by_the_hook_cap(monkeypatch):
    from skillevaluator.tier3.eval_core import runtime_evidence

    token = "sk-" + "a1b2c3d4e5f6g7h8i9j0" * 2
    summary = summarize_hook_census([], staged=[f"hooks.json#token={token}"])
    assert token not in json.dumps(summary)

    monkeypatch.setattr(runtime_evidence, "MAX_HOOK_CENSUS_HOOKS", 2)
    capped = summarize_hook_census([], staged=["a", "b", "c"])
    assert [row["hook_id"] for row in capped["hooks"]] == ["a", "b"]
    assert capped["truncated"] is True and capped["n_staged_hooks"] == 3


# The loading section ---------------------------------------------------------------------------------------


def test_the_loading_section_says_staged_is_not_loaded_and_loaded_is_not_behavior_verified():
    notes = sections(_payload(sample()))["loading"]["notes"]

    assert len(notes) == 1
    assert notes[0].startswith("Staged is not loaded, and loaded is not behavior verified.")


def test_a_run_with_no_loading_rows_keeps_its_empty_note():
    # Wrapper loading reports no per-component rows: nothing is said about staged versus loaded.
    result = sample()
    result.pop("native_evidence")

    loading = sections(_payload(result))["loading"]

    assert loading["rows"] == []
    assert loading["notes"] == ["No retained observations for this section."]
