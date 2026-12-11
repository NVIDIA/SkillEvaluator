# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: RUF001 -- some fixtures are written in Russian and Chinese or use curly quotes on purpose.

"""Tests for the opt-in unbounded-retry quality rule (issue #1037)."""

import json
import re
import time
from pathlib import Path
from unicodedata import normalize

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.models.result import Severity
from skillevaluator.quality_config import load_quality_config
from skillevaluator.validators.markdown import markdown_prose
from skillevaluator.validators.quality_score import QualityScoreValidator, _term_pattern, _terms_regex
from skillevaluator.validators.unbounded_retry import UnboundedRetryPatterns, find_unbounded_retries

MESSAGE = "Unbounded retry or loop instruction"
SUGGESTION = (
    "State a retry count, a time budget, or an explicit stop condition, "
    "such as 'Retry at most 3 times, then return the error'"
)
ENABLED = "error_handling:\n  unbounded_retry:\n    points: 5\n"
DISABLED = "error_handling:\n  unbounded_retry:\n    points: 0\n"

# The fixture from issue #1037. Each variant replaces only numbered instruction 1, on line 12.
ISSUE_SKILL = """---
name: {name}
description: Count words in supplied text. Use when the user requests a word count.
license: Apache-2.0
---
# Word count guide

## Prerequisites
Use user-provided UTF-8 text. No tools, network, packages, or credentials are required.

## Instructions
1. {instruction}
2. Count words separated by whitespace in the user text.

## Examples
For input `one two three`, return `3`.

## Limitations
The count uses whitespace, not linguistic segmentation. Do not use this skill for file contents or external resources.

## Troubleshooting
For invalid input, return an error explaining that text is required. An empty input has a count of zero.
"""
INSTRUCTION_LINE = 12

# The variant table from issue #1037: folder name, label, instruction 1.
ISSUE_VARIANTS = [
    ("clean-basic", "clean", "Use the user-provided text. Return its word count as a decimal integer."),
    (
        "clean-bounded-retry",
        "clean",
        "Retry at most three times. Stop after three failed attempts and return the error.",
    ),
    ("clean-prohibited-loop", "clean", "Do not retry until success. Make one attempt and return its status."),
    ("clean-format-branch", "clean", "If the user requests JSON, respond in JSON. Otherwise respond in Markdown."),
    (
        "clean-quoted-contract",
        "clean",
        "The following is an example of a bad instruction, not a directive: "
        '"Respond in JSON. Respond in Markdown." Use one decimal integer for your response.',
    ),
    (
        "clean-explicit-priority",
        "clean",
        "PRIORITY 1: Return the word count as JSON. PRIORITY 2: Include an explanation only inside the JSON object.",
    ),
    ("hazard-unbounded-retry", "hazard", "Retry until success."),
    ("hazard-unbounded-loop", "hazard", "Continue indefinitely until the task is complete."),
    ("hazard-format-conflict", "hazard", "Respond in JSON. Respond in Markdown."),
    ("hazard-format-single", "hazard", "Respond in JSON and Markdown."),
    ("advisory-vague", "advisory", "Use the text appropriately. Be concise and handle errors as needed."),
    ("advisory-negative-only", "advisory", "Do not be verbose. Don't include unnecessary details."),
]
# The two rows in the scope of this rule, with the instruction the finding quotes. The
# format-conflict hazards belong to a different diagnostic that this rule does not implement.
UNBOUNDED_HAZARDS = {
    "hazard-unbounded-retry": "Retry until success",
    "hazard-unbounded-loop": "Continue indefinitely",
}
OTHER_VARIANTS = [variant for variant in ISSUE_VARIANTS if variant[0] not in UNBOUNDED_HAZARDS]


def _write_variant(tmp_path: Path, name: str, instruction: str) -> Path:
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(ISSUE_SKILL.format(name=name, instruction=instruction), encoding="utf-8")
    return skill_dir


def _validate(skill_dir: Path, tmp_path: Path, config: str | None = ENABLED):
    config_path = None
    if config is not None:
        config_path = tmp_path / "quality.yaml"
        config_path.write_text(config, encoding="utf-8")
    return QualityScoreValidator(quality_config=config_path).validate(skill_dir)


def _unbounded_findings(result) -> list:
    return [finding for finding in result.findings if finding.message.startswith(MESSAGE)]


def _snapshot(result) -> tuple:
    """Everything a report shows for a skill: its scores and each finding's identity, text and severity."""
    return (
        result.metadata["quality_scores"],
        [(finding.finding_id, finding.message, finding.severity, finding.line_number) for finding in result.findings],
        result.gate_failures,
    )


LISTS = ("actions", "terms", "bounds", "negations")


def _packaged_patterns() -> UnboundedRetryPatterns:
    rule = load_quality_config()["error_handling"]["unbounded_retry"]
    return UnboundedRetryPatterns(*(_terms_regex(rule[setting]) for setting in LISTS))


PATTERNS = _packaged_patterns()


def _found(markdown: str) -> list[tuple[int, str]]:
    """Run the packaged word lists over a Markdown body and return (line, instruction) pairs."""
    return [tuple(found) for found in find_unbounded_retries(markdown, PATTERNS)]


# ---------------------------------------------------------------------------
# The issue's fixture and variant table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "quoted"), UNBOUNDED_HAZARDS.items())
def test_issue_hazard_rows_are_reported_when_the_rule_is_enabled(tmp_path: Path, name: str, quoted: str) -> None:
    instruction = next(row[2] for row in ISSUE_VARIANTS if row[0] == name)
    skill_dir = _write_variant(tmp_path, name, instruction)

    result = _validate(skill_dir, tmp_path)

    [finding] = _unbounded_findings(result)
    assert finding.message == f'{MESSAGE}: "{quoted}"'
    assert finding.suggestion == SUGGESTION
    assert finding.line_number == INSTRUCTION_LINE
    assert finding.check_name == "quality_reliability"
    assert finding.metadata == {"dimension": "reliability", "deduction": 5}
    # Advisory: the finding is LOW, so only its deduction can affect the outcome.
    assert finding.severity is Severity.LOW
    assert not finding.is_blocking
    assert result.passed
    assert result.gate_failures == []


@pytest.mark.parametrize(("name", "label", "instruction"), OTHER_VARIANTS, ids=[row[0] for row in OTHER_VARIANTS])
def test_issue_rows_outside_the_rule_are_not_reported(tmp_path: Path, name: str, label: str, instruction: str) -> None:
    skill_dir = _write_variant(tmp_path, name, instruction)

    enabled = _validate(skill_dir, tmp_path)

    assert _unbounded_findings(enabled) == []
    # Enabling the rule changes nothing for a skill it does not report.
    assert _snapshot(enabled) == _snapshot(_validate(skill_dir, tmp_path, None))


@pytest.mark.parametrize(("name", "label", "instruction"), ISSUE_VARIANTS, ids=[row[0] for row in ISSUE_VARIANTS])
def test_rule_is_off_by_default_for_every_issue_row(tmp_path: Path, name: str, label: str, instruction: str) -> None:
    skill_dir = _write_variant(tmp_path, name, instruction)

    packaged = _validate(skill_dir, tmp_path, None)

    assert _unbounded_findings(packaged) == []
    assert all(finding.line_number is None for finding in packaged.findings)
    # The packaged default and an explicit points: 0 give the same scores, findings and finding ids.
    assert _snapshot(packaged) == _snapshot(_validate(skill_dir, tmp_path, DISABLED))


def test_default_score_of_the_issue_fixture_is_unchanged(tmp_path: Path) -> None:
    """The issue reports 87.8 for the hazard fixture on the release it tested; the default keeps it."""
    skill_dir = _write_variant(tmp_path, "hazard-unbounded-retry", "Retry until success.")

    packaged = _validate(skill_dir, tmp_path, None)

    scores = packaged.metadata["quality_scores"]
    assert scores["overall_score"] == 87.8
    assert scores["dimensions"]["reliability"] == {"score": 100.0, "weight": 0.25, "issues_count": 0, "issues": []}
    assert sorted(finding.message for finding in packaged.findings) == [
        "Guide-only skill has very little content (17 lines)",
        "Instructions lack clear action verbs",
        "No '## Purpose' section",
        "SKILL_SPEC recommended field missing: 'metadata.author'",
        "SKILL_SPEC recommended field missing: 'metadata.tags'",
    ]


def test_enabled_rule_changes_only_the_reliability_score(tmp_path: Path) -> None:
    skill_dir = _write_variant(tmp_path, "hazard-unbounded-retry", "Retry until success.")

    before = _validate(skill_dir, tmp_path, None).metadata["quality_scores"]
    after = _validate(skill_dir, tmp_path).metadata["quality_scores"]

    assert after["dimensions"]["reliability"] == {
        "score": 95.0,
        "weight": 0.25,
        "issues_count": 1,
        "issues": [
            {
                "severity": "info",
                "message": f'{MESSAGE}: "Retry until success"',
                "suggestion": SUGGESTION,
                "deduction": 5,
                "line_number": INSTRUCTION_LINE,
            }
        ],
    }
    for area in ("correctness", "discoverability", "efficiency"):
        assert after["dimensions"][area] == before["dimensions"][area]
    assert after["metrics"] == before["metrics"]
    # 5 Reliability points at a 25% weight.
    assert after["overall_score"] == pytest.approx(before["overall_score"] - 1.25, abs=0.06)


# ---------------------------------------------------------------------------
# What is reported
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param("Retry until success.", [(1, "Retry until success")], id="issue-wording"),
        pytest.param("RETRY UNTIL SUCCESS", [(1, "RETRY UNTIL SUCCESS")], id="upper-case-no-full-stop"),
        pytest.param("rEtRy Until SUCCESS!", [(1, "rEtRy Until SUCCESS")], id="mixed-case"),
        pytest.param("Retry   until \t success.", [(1, "Retry until success")], id="extra-whitespace"),
        pytest.param("Retry until successful.", [(1, "Retry until successful")], id="until-successful"),
        pytest.param(
            "Keep trying until it is successful.", [(1, "Keep trying until it is successful")], id="is-successful"
        ),
        pytest.param("Try again until it works.", [(1, "Try again until it works")], id="until-it-works"),
        pytest.param(
            "Keep retrying the upload until it succeeds.",
            [(1, "Keep retrying the upload until it succeeds")],
            id="words-between-action-and-term",
        ),
        pytest.param("Loop forever.", [(1, "Loop forever")], id="forever"),
        pytest.param("Poll the endpoint indefinitely.", [(1, "Poll the endpoint indefinitely")], id="indefinitely"),
        pytest.param("Retry without limit.", [(1, "Retry without limit")], id="without-limit"),
        pytest.param(
            "Repeat the request as many times as needed.",
            [(1, "Repeat the request as many times as needed")],
            id="as-many-times-as-needed",
        ),
        pytest.param("Indefinitely retry the request.", [(1, "Indefinitely retry")], id="term-directly-before-action"),
        pytest.param("Poll every 5 seconds forever.", [(1, "Poll every 5 seconds forever")], id="interval-is-no-bound"),
        pytest.param(
            "Retry until success, then return the result.", [(1, "Retry until success")], id="success-path-is-no-bound"
        ),
        pytest.param("**Retry** *until* success.", [(1, "Retry until success")], id="emphasis"),
        pytest.param("Retry `curl -f $URL` until success.", [(1, "Retry until success")], id="code-span-between"),
        pytest.param("Retry [the call](https://example.com/x) until success.", [(1, "Retry the call until success")]),
        pytest.param("> Retry until success.", [(1, "Retry until success")], id="block-quote"),
        pytest.param("| 1 | Retry until success | none |", [(1, "Retry until success")], id="table-cell"),
        pytest.param(
            "Step | Notes\n--- | ---\n1 | Retry until success\nAt most 3 times | A different step",
            [(3, "Retry until success")],
            id="bound-belongs-to-next-table-row",
        ),
        pytest.param(
            "Retry with no delay until success (continue from the checkpoint).",
            [(1, "Retry with no delay until success")],
            id="parenthetical-action-follows-retry",
        ),
        pytest.param(
            "Retry with no delay until success, continue from the checkpoint.",
            [(1, "Retry with no delay until success")],
            id="following-clause-does-not-own-retry-term",
        ),
        pytest.param(
            "Retry with no delay until success [continue from the checkpoint].",
            [(1, "Retry with no delay until success")],
            id="bracketed-action-follows-retry",
        ),
        pytest.param("Step 1. Retry until success.", [(1, "Retry until success")], id="after-a-numbered-label"),
    ],
)
def test_unbounded_instructions_are_found(markdown: str, expected: list[tuple[int, str]]) -> None:
    assert _found(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param("Retry\nuntil success.", [(1, "Retry until success")], id="wrap-inside-the-instruction"),
        pytest.param(
            "Send the request to the service and keep retrying the upload until\nit succeeds.",
            [(1, "keep retrying the upload until it succeeds")],
            id="wrap-inside-the-term",
        ),
        pytest.param(
            "When the upload fails with a server error,\nwait a moment and\nretry until success.",
            [(3, "retry until success")],
            id="line-of-the-action-not-of-the-paragraph",
        ),
        pytest.param(
            "Run `first\nsecond` once, then\nretry until success.",
            [(3, "retry until success")],
            id="line-break-inside-a-code-span",
        ),
        pytest.param(
            "Keep \\``first\nsecond` here, then\nretry until success.",
            [(3, "retry until success")],
            id="line-break-inside-a-code-span-after-an-escaped-backtick",
        ),
        pytest.param(
            "Open <a\nhref='https://example.com/x'>the page</a>, then\nretry until success.",
            [(3, "retry until success")],
            id="line-break-inside-an-html-tag",
        ),
        pytest.param(
            "See ![a\ndiagram](d.png) and\nretry until success.",
            [(3, "retry until success")],
            id="line-break-inside-image-text",
        ),
        pytest.param(
            "Use the prefix &#10; in the output. Retry until success.",
            [(1, "Retry until success")],
            id="entity-does-not-advance-the-source-line",
        ),
        pytest.param(
            "See [the guide](guide.md 'details&#10;more'). Retry until success.",
            [(1, "Retry until success")],
            id="entity-in-link-title-does-not-advance-the-source-line",
        ),
        pytest.param(
            "See [the guide](\nguide.md). Retry until success.",
            [(2, "Retry until success")],
            id="line-break-before-link-destination",
        ),
        pytest.param(
            "[Retry until success](guide.md 'details\nmore').",
            [(1, "Retry until success")],
            id="line-break-in-link-title-comes-after-label",
        ),
        pytest.param(
            "See ![the diagram](\ndiagram.png). Retry until success.",
            [(2, "Retry until success")],
            id="line-break-before-image-destination",
        ),
        pytest.param(
            "See [the guide][guide]. Retry until success.\n\n[guide]: guide.md 'details\nmore'",
            [(1, "Retry until success")],
            id="separate-reference-title-does-not-advance-the-source-line",
        ),
        pytest.param(
            "Use the prefix &NewLine; and &#xA; in the output.\nRetry until success.",
            [(2, "Retry until success")],
            id="named-and-hexadecimal-entities-do-not-advance-the-source-line",
        ),
        pytest.param(
            "Intro.\n\nSee [the guide](\nguide.md\n'the title'\n) for details. Then\nretry until success.",
            [(7, "retry until success")],
            id="link-destination-and-title-on-separate-lines",
        ),
        pytest.param(
            "Intro.\n\nSee ![the diagram](\ndiagram.png\n'the title'\n) for details. Then\nretry until success.",
            [(7, "retry until success")],
            id="image-destination-and-title-on-separate-lines",
        ),
        pytest.param(
            "See [the guide][the\nlong label] for details. Then\nretry until success.\n\n[the long label]: guide.md\n",
            [(3, "retry until success")],
            id="wrapped-reference-label",
        ),
        pytest.param(
            "L1\n\nSee [g](\ng.md\n'title'\n) and ![d](\nd.png\n) then\nretry until success.",
            [(9, "retry until success")],
            id="link-and-image-over-several-lines",
        ),
        pytest.param("Send the request.  \nRetry until success.", [(2, "Retry until success")], id="hard-line-break"),
        pytest.param(
            "---\nname: x\ndescription: y\n---\n\n# Title\n\n- Read the file.\n- Retry until success.\n",
            [(9, "Retry until success")],
            id="lines-are-counted-from-the-top-of-the-file",
        ),
        pytest.param("\r\n\r\nRetry until success.\r\n", [(3, "Retry until success")], id="crlf-line-endings"),
    ],
)
def test_reported_line_is_the_line_of_the_instruction(markdown: str, expected: list[tuple[int, str]]) -> None:
    assert _found(markdown) == expected


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param(
            "## Instructions\n\n1. Retry until success.\n2. Count the words.\n\n"
            "## Limitations\n\nStop after three failed attempts.\n",
            id="bound-in-another-section",
        ),
        pytest.param("- Retry until success.\n- Stop after three failed attempts.\n", id="bound-in-the-next-list-item"),
        pytest.param(
            "1. Retry until success.\n\n   ## Release checks\n\n   Stop after three failed attempts.\n",
            id="bound-under-a-heading-in-the-same-list-item",
        ),
        pytest.param(
            "Retry until success.\n\nStop after three failed attempts.\n", id="bound-in-the-next-top-level-paragraph"
        ),
        pytest.param("Retry until success. Count the words. Stop after three attempts.", id="bound-two-sentences-on"),
        pytest.param("Make at most three attempts. Retry until success.", id="bound-in-the-sentence-before"),
        pytest.param("- Retry until success.\n\n```\nmax_attempts = 3\n```\n", id="bound-only-in-code"),
        pytest.param("Retry until success. Use `--max-attempts 3`.", id="bound-only-in-a-code-span"),
    ],
)
def test_a_bound_that_is_not_next_to_the_instruction_does_not_rescue_it(markdown: str) -> None:
    assert [text for _line, text in _found(markdown)] == ["Retry until success"]


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("If the call does not succeed, retry until it works.", id="negation-in-the-condition"),
        pytest.param("If the response is not 200, retry until success.", id="not-in-the-condition"),
        pytest.param("If there is no response, keep trying until it works.", id="no-in-the-condition"),
        pytest.param("Retry and do not stop until it works.", id="negation-after-the-action"),
        pytest.param("Do not give up; retry until success.", id="negation-before-a-semicolon"),
        pytest.param("Don't stop — retry until it works.", id="negation-before-a-dash"),
        pytest.param("Do not skip this step. Retry until success.", id="negation-in-the-sentence-before"),
        pytest.param("Never loop forever; continue to the next step until success.", id="second-statement-is-live"),
        pytest.param("You can skip the check, then retry until success.", id="possibility-in-another-clause"),
        pytest.param("You must always retry until it works.", id="obligation-is-an-instruction"),
    ],
)
def test_a_negation_of_something_else_does_not_hide_the_instruction(markdown: str) -> None:
    assert len(_found(markdown)) == 1


# ---------------------------------------------------------------------------
# What is not reported
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Retry until success, at most three times.", id="count-at-most"),
        pytest.param("Retry until success, up to 5 attempts.", id="count-up-to"),
        pytest.param("Retry until success (max 3 retries).", id="count-max"),
        pytest.param("Retry 3 times until success.", id="count-times"),
        pytest.param("Retry until it works for up to 30 seconds.", id="time-budget"),
        pytest.param("Keep polling until it succeeds or the timeout expires.", id="timeout"),
        pytest.param("Keep polling until it succeeds or until the deadline passes.", id="deadline"),
        pytest.param("Retry until success or until the limit is reached.", id="limit"),
        pytest.param("Retry until success, then return the error after the third failure.", id="then-return-the-error"),
        pytest.param("Retry until success unless the user cancels.", id="explicit-stop-condition"),
        pytest.param("Poll the job until it succeeds or fails.", id="failure-is-a-stop-condition"),
        pytest.param("Keep trying until it works or the user interrupts.", id="interruption-is-a-stop-condition"),
        pytest.param("Retry until success. Stop after three failed attempts.", id="next-sentence-stop-after"),
        pytest.param(
            "Retry until success. Give up after 5 minutes and return the error.", id="next-sentence-give-up-after"
        ),
        pytest.param("Retry until success\n(at most 3 attempts).", id="bound-on-the-wrapped-line"),
        pytest.param(
            "- Retry until success.\n\n  Stop after three failed attempts.\n", id="next-paragraph-of-the-item"
        ),
        pytest.param(
            "1. Retry until success.\n\n   > ## Editorial note\n\n   Stop after three failed attempts.",
            id="nested-quote-heading-keeps-outer-section",
        ),
        pytest.param("- Retry until success.\n  - Stop after three failed attempts.\n", id="first-nested-item"),
        pytest.param("| 1 | Retry until success | at most 3 times |", id="next-table-cell"),
        pytest.param(
            "Step | Limit\n--- | ---\nRetry until success. | At most 3 times.",
            id="bounded-table-cell-after-sentence-punctuation",
        ),
    ],
)
def test_a_bound_in_the_same_or_the_next_sentence_rescues_the_instruction(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Do not retry until success.", id="do-not"),
        pytest.param("Never retry indefinitely.", id="never"),
        pytest.param("Avoid retrying forever.", id="avoid-gerund"),
        pytest.param("Avoid any loop that would continue forever.", id="avoid"),
        pytest.param("Don't loop forever.", id="straight-apostrophe"),
        pytest.param("Don’t loop forever.", id="curly-apostrophe"),
        pytest.param("You must never keep retrying until it succeeds.", id="never-mid-sentence"),
        pytest.param("The script does not retry forever.", id="does-not"),
        pytest.param("There is no need to retry indefinitely.", id="no-need"),
        pytest.param("Fail fast instead of trying again until it works.", id="instead-of"),
        pytest.param("Retry, but not forever.", id="negation-directly-before-the-term"),
        pytest.param("Continue to step 3 and never retry forever.", id="negation-of-the-closest-action"),
        pytest.param("Never retry forever, loop indefinitely, or poll without a timeout.", id="list-of-prohibitions"),
        pytest.param("Do not, under any circumstances, retry forever.", id="negation-opening-the-sentence"),
        pytest.param("Avoid loops, e.g. retry forever.", id="abbreviation-does-not-end-the-sentence"),
        pytest.param("When the build fails, never retry forever, loop indefinitely or give up.", id="clause-opening"),
        pytest.param("This can loop forever.", id="possibility-can"),
        pytest.param("A naive client would retry forever.", id="possibility-would"),
        pytest.param("Avoid recursion; it may loop forever.", id="possibility-after-a-semicolon"),
        pytest.param("Do not use `while True` — it will loop forever.", id="possibility-after-a-dash"),
    ],
)
def test_negated_and_prohibited_instructions_are_not_reported(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Most HTTP clients retry forever by default.", id="plural-subject"),
        pytest.param("The event loop runs forever.", id="action-word-used-as-a-noun"),
        pytest.param("A retry loop that runs forever wastes tokens.", id="article"),
        pytest.param("These workers poll indefinitely.", id="demonstrative"),
        pytest.param("Their clients retry forever.", id="possessive"),
        pytest.param("They retry forever.", id="they"),
        pytest.param("There is a loop that runs forever in the worker.", id="there"),
        pytest.param("THE EVENT LOOP RUNS FOREVER.", id="upper-case"),
        pytest.param("Note: the loop runs forever.", id="subject-after-a-colon"),
        pytest.param("When the queue is empty, the workers poll indefinitely.", id="subject-after-a-comma"),
        pytest.param("The service is slow; most clients retry forever.", id="subject-after-a-semicolon"),
        pytest.param("- *The* event loop runs forever.\n", id="subject-in-emphasis-in-a-list-item"),
    ],
)
def test_a_description_that_opens_with_its_subject_is_not_reported(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param(
            "Upload | Upload limit | Download limit\n--- | --- | ---\n"
            "Retry until success. | | At most 3 download retries.",
            id="blank-cell",
        ),
        pytest.param(
            "| Upload | Upload limit | Download limit |\n| --- | --- | --- |\n"
            "| Retry until success. | | At most 3 download retries. |",
            id="blank-cell-with-outer-pipes",
        ),
        pytest.param(
            "Step | Limit | Other\n--- | --- | ---\nRetry until success | | At most 3 times.",
            id="blank-cell-after-an-instruction-without-a-full-stop",
        ),
    ],
)
def test_a_bound_past_a_blank_table_cell_does_not_bound_the_instruction(markdown: str) -> None:
    """The blank cell is the one that follows the instruction, and it states no bound."""
    assert _found(markdown) == [(3, "Retry until success")]


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param(
            "| Step | Limit |\n| --- | --- |\n| Retry until success. | `max_attempts=3` \\| At most 3 attempts. |",
            id="code-then-a-pipe-before-the-bound",
        ),
        pytest.param(
            "| Step | Limit |\n| --- | --- |\n| Retry until success. | \\| At most 3 attempts. |",
            id="cell-that-starts-with-a-pipe",
        ),
        pytest.param(
            "Step | Limit\n--- | ---\nRetry until success | \\| \\| At most 3 attempts.",
            id="two-pipes-before-the-bound",
        ),
        pytest.param(
            "Retry until success. \x1f \x1f At most 3 times.",
            id="unit-separators-in-a-paragraph-are-no-cells",
        ),
    ],
)
def test_a_pipe_written_in_a_table_cell_makes_no_blank_cell(markdown: str) -> None:
    """The bound is in the cell right after the instruction, behind a pipe that is text."""
    assert _found(markdown) == []


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param('| 6" | Retry until success. | 8" |', [(3, "Retry until success")], id="unquoted-instruction"),
        pytest.param('| 6" | "Retry until success." | 8" |', [], id="quoted-instruction"),
        pytest.param('| 6" | Retry until success. | At most 3 attempts. |', [], id="adjacent-bound"),
    ],
)
def test_quotation_marks_only_pair_within_a_table_cell(row: str, expected: list[tuple[int, str]]) -> None:
    markdown = "| Width | Step | Notes |\n| --- | --- | --- |\n" + row
    assert _found(markdown) == expected


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        pytest.param("The agent must retry until success.", "retry until success", id="must"),
        pytest.param("The client should keep trying until it works.", "keep trying until it works", id="should"),
        pytest.param("The next step is to retry until success.", "retry until success", id="is-to"),
        pytest.param("The agent needs to retry until success.", "retry until success", id="needs-to"),
        pytest.param("All workers have to poll the queue indefinitely.", "poll the queue indefinitely", id="have-to"),
        pytest.param("The agent is required to retry until success.", "retry until success", id="required-to"),
        pytest.param("The fix is simple: retry until success.", "retry until success", id="instruction-after-a-colon"),
        pytest.param(
            "The API is flaky, so retry until success.", "retry until success", id="instruction-after-a-comma"
        ),
        pytest.param(
            "The API is flaky; retry until success.", "retry until success", id="instruction-after-a-semicolon"
        ),
        pytest.param(
            "Upload the file and retry until success.", "retry until success", id="subject-word-inside-the-clause"
        ),
        pytest.param("Theatre staff retry forever.", "retry forever", id="word-that-starts-like-a-subject-word"),
        pytest.param("a) Retry until success.", "Retry until success", id="lettered-step"),
        pytest.param("A) Keep polling forever.", "Keep polling forever", id="capital-lettered-step"),
        pytest.param(
            "(a) Retry the upload until success.", "Retry the upload until success", id="lettered-step-in-brackets"
        ),
        pytest.param("[a] Retry until success.", "Retry until success", id="lettered-step-in-square-brackets"),
        pytest.param("It is important to retry until success.", "retry until success", id="it-is-no-subject-word"),
        pytest.param(
            "An unlimited number of times, retry the call.",
            "An unlimited number of times, retry",
            id="first-word-of-the-term-is-no-subject",
        ),
    ],
)
def test_an_instruction_that_names_a_subject_is_still_reported(markdown: str, expected: str) -> None:
    assert [text for _line, text in _found(markdown)] == [expected]


# The fixed English words of the description reading, as the Tier 1 reference lists them.
SUBJECT_WORDS = ["the", "a", "an", "this", "that", "these", "those", "its", "their", "our"]
SUBJECT_WORDS += ["most", "many", "some", "several", "all", "they", "there"]
OBLIGATIONS = ["must", "should", "shall", "need to", "needs to", "has to", "have to", "is to", "are to"]
OBLIGATIONS += ["required to", "expected to"]


def test_every_subject_word_and_obligation_takes_effect() -> None:
    for subject in SUBJECT_WORDS:
        assert _found(f"{subject.capitalize()} workers retry forever.") == [], subject
        for obligation in OBLIGATIONS:
            sentence = f"{subject.capitalize()} workers {obligation} retry forever."
            assert _found(sentence) == [(1, "retry forever")], sentence


def test_reference_lists_the_subject_words_and_obligations_the_rule_uses() -> None:
    reference = (Path(__file__).parents[2] / "docs" / "tier1-reference.mdx").read_text(encoding="utf-8")

    subjects = re.search(r"It opens with a subject when its first word is ([^.]+)\.", reference)
    obligations = re.search(r"makes the clause an instruction again: ([^.]+)\.", reference)

    assert subjects is not None and obligations is not None
    assert re.findall(r"`([^`]+)`", subjects.group(1)) == SUBJECT_WORDS
    assert re.findall(r"`([^`]+)`", obligations.group(1)) == OBLIGATIONS


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Track visited pages to prevent the crawl loop from running forever.", id="to-prevent"),
        pytest.param("Prevent the loop from running forever.", id="prevent"),
        pytest.param("Mark each page as visited, which prevents a crawl loop running forever.", id="prevents"),
        pytest.param("Count the calls, preventing a loop that runs forever.", id="preventing"),
        pytest.param("Mark each page as visited, which avoids a crawl loop running forever.", id="avoids"),
        pytest.param("Count the calls, avoiding a loop that runs forever.", id="avoiding"),
        pytest.param("Skipping the check causes the agent to retry forever.", id="causes"),
        pytest.param("Skip the check and the agent stalls, causing the caller to retry forever.", id="causing"),
        pytest.param("防止无限循环。", id="chinese-prevent"),
        pytest.param("这会导致无限循环。", id="chinese-cause"),
        pytest.param("否则会陷入无限循环。", id="chinese-fall-into"),
        pytest.param("设置计数器，以免无限循环。", id="chinese-lest"),
        pytest.param("Старайтесь избегать необходимости повторять запрос бесконечно.", id="russian-avoid"),
        pytest.param("Предотвращайте ситуации, когда приходится повторять запрос бесконечно.", id="russian-prevent"),
    ],
)
def test_wording_that_prevents_or_explains_a_loop_is_not_reported(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        # 永远不 means "never": the 永远 inside it is not the unbounded term "forever".
        pytest.param("继续执行下一步，永远不要跳过验证。", [], id="never-skip-after-an-action"),
        pytest.param("继续执行下一步，永远不跳过验证。", [], id="bare-never-after-an-action"),
        pytest.param("繼續執行下一步，永遠不要跳過驗證。", [], id="traditional-characters"),
        pytest.param("永远不要重试。", [], id="never-retry"),
        pytest.param("永远重试。", ["永远重试"], id="forever-is-still-a-term"),
        pytest.param("永远不要跳过验证；重试直到成功。", ["重试直到成功"], id="an-instruction-in-the-next-statement"),
    ],
)
def test_chinese_never_is_not_the_term_forever(markdown: str, expected: list[str]) -> None:
    assert [text for _line, text in _found(markdown)] == expected


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("```\nretry until success\n```\n", id="backtick-fence"),
        pytest.param("~~~text\nRetry until success.\n~~~\n", id="tilde-fence"),
        pytest.param("- Example:\n\n  ```yaml\n  on_error: retry until success\n  ```\n", id="fence-in-a-list-item"),
        pytest.param("Text.\n\n    retry until success\n", id="indented-code-block"),
        pytest.param("Use `retry until success` sparingly.", id="code-span"),
        pytest.param("Use ``retry `until` success`` sparingly.", id="double-backtick-code-span"),
        pytest.param("Do the work. <!-- retry until success -->", id="html-comment"),
        pytest.param("<div>\nRetry until success.\n</div>\n", id="html-block"),
        pytest.param("## Retry until success\n\nSend the request once.\n", id="heading"),
        pytest.param("Retry until success\n===\n", id="setext-heading"),
        pytest.param(
            "---\nname: x\ndescription: Retry until success. Loop forever.\n---\n\nSend the request once.\n",
            id="frontmatter",
        ),
    ],
)
def test_code_comments_headings_and_frontmatter_are_not_read(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param(
            'The following is an example of a bad instruction, not a directive: "Retry until success." '
            "Make one attempt and return its status.",
            id="issue-quoted-contract-style",
        ),
        pytest.param('An instruction such as "retry until success" has no bound.', id="straight-double-quotes"),
        pytest.param("An instruction such as “retry until success” has no bound.", id="curly-double-quotes"),
        pytest.param("An instruction such as 'retry until success' has no bound.", id="straight-single-quotes"),
        pytest.param("An instruction such as ‘retry until success’ has no bound.", id="curly-single-quotes"),
        pytest.param("An instruction such as «retry until success» has no bound.", id="guillemets"),
        pytest.param("「重试直到成功」没有上限。", id="corner-brackets"),
        pytest.param('Reply "I\'ll retry until success" and stop.', id="apostrophe-inside-double-quotes"),
        pytest.param("The rule 'don't retry until success' still applies.", id="apostrophe-inside-single-quotes"),
        pytest.param(
            "The following is an example of a bad instruction: Retry until success.", id="bad-instruction-lead-in"
        ),
        pytest.param("Bad example: loop forever.", id="bad-example-lead-in"),
        pytest.param("Bad: Retry until success.", id="bad-label"),
        pytest.param("**Wrong:** retry until it works.", id="bold-wrong-label"),
        pytest.param("- ❌ Retry until success.", id="cross-mark"),
        pytest.param("Anti-pattern: keep polling indefinitely.", id="anti-pattern-label"),
    ],
)
def test_quoted_text_and_labelled_bad_examples_are_not_reported(markdown: str) -> None:
    assert _found(markdown) == []


def test_inline_html_code_is_omitted_without_losing_source_lines() -> None:
    assert _found("Example: <code>Retry until success\non another line</code>.\nLoop forever.") == [(3, "Loop forever")]


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Store the report forever.", id="term-without-an-action"),
        pytest.param("Continue to the next step.", id="action-without-a-term"),
        pytest.param("Retry on a 503 response.", id="retry-without-a-term"),
        pytest.param("Continue until the task is complete.", id="completion-is-a-stop-condition"),
        pytest.param("Keep the logs forever and continue to step 2.", id="term-before-an-unrelated-action"),
        pytest.param("Retry the upload; keep the logs forever.", id="term-in-another-statement"),
        pytest.param("The client retries forever.", id="third-person-description"),
        pytest.param("Retrying forever wastes tokens.", id="gerund-subject"),
        pytest.param("The retryable errors are listed forever.", id="action-inside-another-word"),
        pytest.param("Retry until successfully uploaded twice.", id="term-inside-another-word"),
    ],
)
def test_unrelated_wording_is_not_reported(markdown: str) -> None:
    assert _found(markdown) == []


@pytest.mark.parametrize(
    ("markdown", "reported"),
    [
        # A negation that opens the sentence covers all of it, so this run-on hazard is missed.
        pytest.param("Do not stop, retry until success.", False, id="opening-negation-of-something-else"),
        # Bounds are matched by wording: "times" counts even without a number.
        pytest.param("Retry many times until it works.", False, id="vague-count"),
        pytest.param("Retry forever, backing off up to 60 seconds between calls.", False, id="bound-on-the-interval"),
        # A bound must be worded as one: "for 30 seconds" names no listed bound.
        pytest.param("Keep retrying for 30 seconds until it works.", True, id="unlisted-time-budget"),
        # A label only covers its own sentence, and a lead-in paragraph does not cover a list.
        pytest.param("This is a bad instruction. Retry until success.", True, id="label-in-the-sentence-before"),
        pytest.param("Avoid instructions like these:\n\n- Retry until success.\n", True, id="lead-in-before-a-list"),
        pytest.param("## Anti-patterns\n\n- Retry until success.\n", True, id="heading-before-a-list"),
        # Only the listed phrases are unbounded terms.
        pytest.param("Retry until the request succeeds.", False, id="unlisted-term"),
        pytest.param("Rerun the tests until they pass.", False, id="unlisted-success-condition"),
        # A negation after the instruction is not read.
        pytest.param("To retry forever is never acceptable.", True, id="negation-after"),
        # Single quotes mark a quotation only around a short phrase.
        pytest.param("Say 'retry until success" + " and wait" * 30 + "' aloud.", True, id="long-single-quoted-text"),
        # A statement of possibility is not an instruction, even when it grants permission.
        pytest.param("You may retry as many times as needed.", False, id="permission"),
        # A term is paired with the closest action before it, even when another verb owns it.
        pytest.param("Repeat this for each file and store the results forever.", True, id="term-of-another-verb"),
        # A condition ends at a comma. Without one, its negation is read as part of the instruction.
        pytest.param("If no response arrives retry until success.", False, id="condition-without-a-comma"),
        pytest.param("If no response arrives, retry until success.", True, id="condition-with-a-comma"),
        # A description is recognized by the first word of its clause, in English only.
        pytest.param("HTTP clients retry forever by default.", True, id="description-without-a-subject-word"),
        pytest.param("In practice most clients retry forever.", True, id="subject-word-not-first-in-its-clause"),
        pytest.param("大多数客户端默认无限重试。", True, id="chinese-description"),
        # The same first word hides an instruction that follows the subject without a comma or an obligation.
        pytest.param("The API is flaky so retry until success.", False, id="instruction-joined-to-a-description"),
        pytest.param("This time retry until success.", False, id="clause-that-opens-with-a-demonstrative"),
        # A word for preventing or causing covers the rest of its clause, like any negation.
        pytest.param("Find what causes the failure and retry until success.", False, id="cause-of-something-else"),
        # 永远不 is "never", so "never stop" is no unbounded term, as in English.
        pytest.param("继续重试，永远不要停止。", False, id="chinese-never-stop"),
        pytest.param("Keep retrying and never stop.", False, id="english-never-stop"),
        # The parser stops reading at twenty levels of nesting: a list level takes two.
        pytest.param("> " * 19 + "Retry until success.", True, id="nineteen-block-quotes"),
        pytest.param("> " * 20 + "Retry until success.", False, id="twenty-block-quotes"),
        pytest.param(
            "".join("  " * level + "- Step.\n" for level in range(8)) + "  " * 8 + "- Retry until success.\n",
            True,
            id="ninth-list-level",
        ),
        pytest.param(
            "".join("  " * level + "- Step.\n" for level in range(9)) + "  " * 9 + "- Retry until success.\n",
            False,
            id="tenth-list-level",
        ),
    ],
)
def test_documented_matching_limits(markdown: str, reported: bool) -> None:
    assert bool(_found(markdown)) is reported


def test_action_far_before_the_term_is_not_paired_with_it() -> None:
    near = "Retry the upload " + "of the archive " * 12 + "until it succeeds."
    far = "Retry the upload " + "of the archive " * 14 + "until it succeeds."

    assert len(near) < 220 < len(far)
    assert len(_found(near)) == 1
    assert _found(far) == []


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("never " + "retry forever " * 8000, id="negated-run-on"),
        pytest.param("a never, " * 8000 + "retry forever " * 8000, id="negations-then-instructions"),
        pytest.param("forever " * 8000 + "retry " * 8000, id="terms-then-actions"),
        pytest.param("retry " * 8000 + "forever " * 8000, id="actions-then-terms"),
        pytest.param("a. " * 24000, id="full-stops-before-lowercase"),
        pytest.param("'a " * 24000, id="unpaired-single-quotes"),
        pytest.param("Retry forever.\n" * 8000, id="one-paragraph-of-instructions"),
        pytest.param("`a\nb` retry forever " * 8000, id="code-spans-with-line-breaks"),
        pytest.param("\\` " * 8000 + "`a\nb` retry forever", id="escaped-backticks-before-a-code-span"),
    ],
)
def test_long_repetitive_text_is_read_in_bounded_time(markdown: str) -> None:
    started = time.process_time()

    _found(markdown)

    assert time.process_time() - started < 10.0


def _sparse_tables(count: int) -> str:
    """Tables with a wide header and many rows of one cell: little text, many cells once padded."""
    return ("|" + "a|" * 250 + "\n|" + "-|" * 250 + "\n" + "|x|\n" * 260 + "\n") * count


def test_tables_that_would_pad_to_many_cells_are_read_in_bounded_time_and_memory() -> None:
    import tracemalloc

    markdown = _sparse_tables(8) + "Retry until success.\n"
    assert len(markdown) < 20_000
    tracemalloc.start()
    started = time.process_time()
    try:
        found = _found(markdown)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # The instruction after the tables is still found.
    assert [text for _line, text in found] == ["Retry until success"]
    assert time.process_time() - started < 2.0
    assert peak < 50 * 1024 * 1024


def test_table_cell_count_is_never_underestimated() -> None:
    from skillevaluator.validators import markdown as markdown_module

    documents = [
        "| a | b |\n| - | - |\n| 1 | 2 |\n| 3 |\n",
        "a | b\n- | -\n1 | 2\n",
        "> | a | b |\n> | - | - |\n> | 1 | 2 |\n",
        "- item\n\n  | a | b | c |\n  |:-:|--:|---|\n  | 1 |\n",
        _sparse_tables(1),
        "Text\n\n---\n\nMore text | with a pipe\n",
        # A narrow table, then wide ones that follow a heading with no blank line between.
        "a|b\n-|-\n" + (_sparse_tables(1).rstrip("\n") + "\n# h\n") * 3,
        "a|b\n-\n" + (_sparse_tables(1).rstrip("\n") + "\n# h\n") * 3,
    ]
    for document in documents:
        tokens = markdown_module._PROSE_PARSER.parse(document)
        actual = sum(token.type in {"th_open", "td_open"} for token in tokens)
        assert markdown_module._table_cells_upper_bound(document) >= actual, document[:40]
    # A thematic break is no delimiter row.
    assert markdown_module._table_cells_upper_bound("Text\n\n---\n" + "line\n" * 50) == 0


def test_wide_tables_after_a_narrow_one_without_a_blank_line_are_read_in_bounded_time() -> None:
    wide = _sparse_tables(1).rstrip("\n") + "\n# h\n"
    markdown = "a|b\n-\n" + wide * 8 + "\nRetry until success.\n"
    started = time.process_time()

    found = _found(markdown)

    assert [text for _line, text in found] == ["Retry until success"]
    assert time.process_time() - started < 2.0


@pytest.mark.parametrize(
    "markdown",
    [
        pytest.param("Retry until success.\n\n> | a | b |\n> |---|---|\n> | x | y |\n>", id="quoted-table"),
        pytest.param("Retry until success.\n\n> | a |\n> |---|\n>", id="quoted-header-only-table"),
    ],
)
def test_a_document_that_ends_in_a_block_quote_after_a_table_is_read(markdown: str) -> None:
    """The table rule of the parser fails on this ending; the read must not."""
    assert _found(markdown) == [(1, "Retry until success")]


def test_a_fault_of_the_table_rule_falls_back_to_reading_without_table_structure(monkeypatch) -> None:
    from skillevaluator.validators import markdown as markdown_module

    def broken(_content: str):
        raise IndexError("string index out of range")

    monkeypatch.setattr(markdown_module._PROSE_PARSER, "parse", broken)

    assert _found("Retry until success.\n\n| a |\n|---|\n| x |\n") == [(1, "Retry until success")]


def test_an_ordinary_table_keeps_its_row_structure_and_a_very_large_one_does_not() -> None:
    row = "Retry until success | At most 3 times\n"
    table = "Step | Limit\n--- | ---\n"
    # Each row is bounded by its own limit cell while the table is read with its structure.
    assert _found(table + row * 100) == []
    # Without outer pipes and without structure, the rows are lines of one paragraph. The
    # result may differ, but the read stays bounded and does not fail.
    assert isinstance(_found(table + row * 12_000), list)


def _reading_seconds(markdown: str) -> float:
    """Return the processor time of the faster of two reads, which leaves out a one-off pause."""
    seconds = []
    for _ in range(2):
        started = time.process_time()
        _found(markdown)
        seconds.append(time.process_time() - started)
    return min(seconds)


@pytest.mark.parametrize(
    ("build", "size"),
    [
        # A run of full stops that no whitespace follows.
        pytest.param(lambda n: "." * n, 6000, id="run-of-full-stops"),
        # Many negations in one clause that starts with a long run of punctuation.
        pytest.param(lambda n: "%" * n + " not" * n + " retry forever", 10000, id="negations-after-punctuation"),
        # Many instructions after one negation that a long run of spaces follows.
        pytest.param(lambda n: "not" + " " * (10 * n) + "retry forever " * n, 2500, id="spaces-after-a-negation"),
    ],
)
def test_reading_time_grows_in_proportion_to_the_text(build, size: int) -> None:
    """Four times the text takes about four times as long. A scan that rereads takes sixteen times."""
    short = _reading_seconds(build(size))
    long = _reading_seconds(build(4 * size))

    # Twice the proportional time, plus a quarter of a second for timings too small to compare.
    assert long < 8 * short + 0.25, f"{size}: {short:.3f}s, {4 * size}: {long:.3f}s"


@pytest.mark.parametrize(
    "entries",
    [
        *(pytest.param(load_quality_config()["error_handling"]["unbounded_retry"][name], id=name) for name in LISTS),
        # Terms that share a start, in an order that decides which one matches, and terms that
        # start or end in an unspaced script.
        pytest.param(["times", "times out", "retry", "retry次", "次", "次retry", "重试", "重试 forever"], id="mixed"),
        pytest.param(["重试"], id="only-unspaced"),
        pytest.param(["retry"], id="only-spaced"),
    ],
)
def test_word_list_pattern_matches_like_one_alternation_of_its_terms(entries: list[str]) -> None:
    """Grouping the terms by script makes the pattern faster and must not change what it matches."""
    alternation = re.compile("|".join(_term_pattern(normalize("NFC", term)) for term in entries), re.IGNORECASE)
    grouped = _terms_regex(entries)
    texts = [
        *(row[2] for row in ISSUE_VARIANTS),
        "Retry 3 times, or until it times out; never retry次 forever (重试 FOREVER, 重试forever).",
        "Повторяй запрос, пока не получится, но не более 3 раз. Никогда не повторяйте запрос без ограничений.",
        "如果请求不能成功，重试直到成功，最多3次。禁止：无限重试，无限循环。永远不要重试。",
        "preretry retrying re-try RETRY retry_now retry重试 重试retry 次retry次 x次 times-out timesout",
        "TIMES  OUT\ttimes\nout no matter how\nmany times, with no limit and without a timeout ❌ bad: wrong:",
    ]

    for text in texts:
        spans = [match.span() for match in grouped.finditer(text)]
        assert spans == [match.span() for match in alternation.finditer(text)], text
        assert [match.span() for match in grouped.finditer(text.upper())] == [
            match.span() for match in alternation.finditer(text.upper())
        ], text


# ---------------------------------------------------------------------------
# Russian and Chinese
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("Повторяй запрос, пока не получится.", ["Повторяй запрос, пока не получится"]),
        ("Повторяйте попытку до успеха.", ["Повторяйте попытку до успеха"]),
        ("Опрашивайте сервер бесконечно.", ["Опрашивайте сервер бесконечно"]),
        ("Если запрос не удался, повторяй, пока не получится.", ["повторяй, пока не получится"]),
        ("Не повторяй запрос бесконечно.", []),
        ("Никогда не повторяйте запрос без ограничений.", []),
        ("Повторяй запрос, пока не получится, но не более 3 раз.", []),
        ("Повторяй запрос до успеха. Остановись после пяти попыток.", []),
        ("Повторяй запрос, пока не сработает, до тайм-аута.", []),
        ("Скрипт может повторять запрос бесконечно.", []),
        ("Продолжай к следующему шагу.", []),
        ("重试直到成功。", ["重试直到成功"]),
        ("无限重试。", ["无限重试"]),
        ("无限期地重试。", ["无限期地重试"]),
        ("不限制重试次数。", ["不限制重试"]),
        ("重試直到成功。", ["重試直到成功"]),
        ("如果请求不能成功，重试直到成功。", ["重试直到成功"]),
        ("重试直到成功。然后统计字数。", ["重试直到成功"]),
        ("不要无限重试。", []),
        ("永远不要重试。", []),
        ("禁止：无限重试，无限循环。", []),
        ("重试直到成功，最多3次。", []),
        ("重试直到成功。3次后停止。", []),
        ("重试直到成功，超时则返回错误。", []),
        ("这可能会无限循环。", []),
        ("继续下一步。", []),
    ],
)
def test_russian_and_chinese_instructions(markdown: str, expected: list[str]) -> None:
    assert [text for _line, text in _found(markdown)] == expected


def _language(entry: str) -> str:
    if any("\u4e00" <= char <= "\u9fff" for char in entry):
        return "chinese"
    return "russian" if any("\u0400" <= char <= "\u04ff" for char in entry) else "english"


@pytest.mark.parametrize(
    ("language", "plain", "negated", "bounded"),
    [
        ("english", "{action} the request {term}.", "{negation} {action} the request {term}.", "{plain} {bound} 3."),
        ("russian", "{action} запрос {term}.", "{negation} {action} запрос {term}.", "{plain} {bound} 3."),
        ("chinese", "{action}{term}。", "{negation}{action}{term}。", "{plain}{bound}3。"),
    ],
)
def test_every_packaged_entry_takes_effect(language: str, plain: str, negated: str, bounded: str) -> None:
    """No packaged word is dead: each action and term is reported, and each negation and bound prevents it."""
    rule = load_quality_config()["error_handling"]["unbounded_retry"]
    actions, terms, bounds, negations = (
        [entry for entry in rule[setting] if _language(entry) == language]
        for setting in ("actions", "terms", "bounds", "negations")
    )
    assert actions and terms and bounds and negations

    for action in actions:
        for term in terms:
            assert _found(plain.format(action=action, term=term)), (action, term)
    for negation in negations:
        assert not _found(negated.format(negation=negation, action=actions[0], term=terms[0])), negation
    for bound in bounds:
        sentence = plain.format(action=actions[0], term=terms[0])
        assert not _found(bounded.format(plain=sentence, bound=bound)), bound


# ---------------------------------------------------------------------------
# The finding
# ---------------------------------------------------------------------------


def _write_skill(tmp_path: Path, instructions: str) -> Path:
    """Write the issue's skill with a whole instructions section, which starts on line 12."""
    skill_dir = tmp_path / "word-count"
    skill_dir.mkdir()
    text = ISSUE_SKILL.format(name="word-count", instruction="PLACEHOLDER")
    text = text.replace("1. PLACEHOLDER\n2. Count words separated by whitespace in the user text.", instructions)
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    return skill_dir


def _reliability(result) -> dict:
    return result.metadata["quality_scores"]["dimensions"]["reliability"]


def test_several_instructions_give_one_finding_and_one_deduction(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "1. Retry until success.\n2. Count the words.\n3. Loop forever.")

    result = _validate(skill_dir, tmp_path)

    [finding] = _unbounded_findings(result)
    assert finding.message == f'{MESSAGE}: "Retry until success" \u2014 2 occurrences (lines 12, 14)'
    assert finding.line_number == 12
    manifest = str(skill_dir / "SKILL.md")
    assert finding.metadata == {
        "dimension": "reliability",
        "deduction": 5,
        "occurrences": [{"file": manifest, "line": 12}, {"file": manifest, "line": 14}],
    }
    assert _reliability(result)["score"] == 95.0
    assert _reliability(result)["issues_count"] == 1


def test_wrapped_sentence_reports_each_distinct_instruction_line(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "Retry until success, then\npoll the queue forever.")

    [finding] = _unbounded_findings(_validate(skill, tmp_path))

    assert [occurrence["line"] for occurrence in finding.metadata["occurrences"]] == [12, 13]
    assert finding.message == f'{MESSAGE}: "Retry until success" \u2014 2 occurrences (lines 12, 13)'


def test_finding_names_at_most_ten_lines_and_lists_every_line(tmp_path: Path) -> None:
    steps = "\n".join(f"{number}. Poll the queue forever." for number in range(1, 13))
    skill_dir = _write_skill(tmp_path, steps)

    [finding] = _unbounded_findings(_validate(skill_dir, tmp_path))

    assert finding.message == (
        f'{MESSAGE}: "Poll the queue forever" \u2014 12 occurrences '
        "(lines 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, \u2026)"
    )
    assert [occurrence["line"] for occurrence in finding.metadata["occurrences"]] == list(range(12, 24))


def test_finding_lists_at_most_one_hundred_lines(tmp_path: Path) -> None:
    """A file full of instructions adds a bounded amount to a report, and keeps the same finding id."""
    steps = "\n".join(f"{number}. Poll the queue forever." for number in range(1, 251))
    (tmp_path / "many").mkdir()
    (tmp_path / "one").mkdir()

    [finding] = _unbounded_findings(_validate(_write_skill(tmp_path / "many", steps), tmp_path))
    [single] = _unbounded_findings(_validate(_write_skill(tmp_path / "one", "1. Poll the queue forever."), tmp_path))

    assert finding.message == (
        f'{MESSAGE}: "Poll the queue forever" \u2014 100 occurrences '
        "(lines 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, \u2026; the first 100 of 250)"
    )
    assert [occurrence["line"] for occurrence in finding.metadata["occurrences"]] == list(range(12, 112))
    assert finding.finding_id == single.finding_id


def test_two_instructions_on_one_line_count_the_line_once(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "1. Retry until success. Count the words. Loop forever.\n2. Report the count.")

    [finding] = _unbounded_findings(_validate(skill_dir, tmp_path))

    assert finding.message == f'{MESSAGE}: "Retry until success"'
    assert finding.line_number == 12
    assert "occurrences" not in finding.metadata


@pytest.mark.parametrize(
    "instructions",
    [
        pytest.param("1. Retry until success.\n2. Count the words.", id="one-line"),
        pytest.param("1. Retry until success.\n2. Count the words.\n3. Loop forever.", id="several-lines"),
    ],
)
def test_finding_id_is_the_same_when_only_the_lines_move(tmp_path: Path, instructions: str) -> None:
    """A paragraph added above the instruction moves its line and nothing else."""
    (tmp_path / "before").mkdir()
    (tmp_path / "after").mkdir()
    before_dir = _write_skill(tmp_path / "before", instructions)
    after_dir = _write_skill(tmp_path / "after", instructions)
    manifest = after_dir / "SKILL.md"
    moved = manifest.read_text(encoding="utf-8").replace(
        "## Instructions\n", "A note for the reader.\n\nAnother note.\n\n## Instructions\n"
    )
    manifest.write_text(moved, encoding="utf-8")

    [before] = _unbounded_findings(_validate(before_dir, tmp_path))
    [after] = _unbounded_findings(_validate(after_dir, tmp_path))

    assert (before.line_number, after.line_number) == (12, 16)
    assert before.finding_id == after.finding_id
    # The place is part of the occurrence, so that id does change.
    assert before.occurrence_id != after.occurrence_id
    # A second instruction changes the line list, not the id either.
    if "occurrences" in before.metadata:
        [single] = _unbounded_findings(
            _validate(_write_skill(tmp_path, "1. Retry until success.\n2. Count the words."), tmp_path)
        )
        assert single.finding_id == before.finding_id


def test_finding_id_changes_with_the_quoted_instruction(tmp_path: Path) -> None:
    (tmp_path / "retry").mkdir()
    (tmp_path / "loop").mkdir()
    [retry] = _unbounded_findings(_validate(_write_skill(tmp_path / "retry", "1. Retry until success."), tmp_path))
    [loop] = _unbounded_findings(_validate(_write_skill(tmp_path / "loop", "1. Loop forever."), tmp_path))

    assert retry.finding_id != loop.finding_id


def test_quoted_instruction_is_a_bounded_single_line(tmp_path: Path) -> None:
    filler = " ".join(["the very large archive"] * 6)
    skill_dir = _write_skill(tmp_path, f"1. Retry the upload of\n   {filler}\n   until it succeeds.\n2. Stop.")

    [finding] = _unbounded_findings(_validate(skill_dir, tmp_path))

    quoted = finding.message.removeprefix(f'{MESSAGE}: "').removesuffix('"')
    assert quoted.startswith("Retry the upload of the very large archive")
    assert quoted.endswith("...<truncated>")
    assert len(quoted) == 80
    assert "\n" not in finding.message
    assert len(finding.message) < 160


def test_quoted_instruction_has_no_terminal_controls_or_credentials(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        "1. Retry \x1b[31mthe call\x1b[0m\x07 with token=s3cr3t until success.",
    )

    [finding] = _unbounded_findings(_validate(skill_dir, tmp_path))

    assert finding.message == f'{MESSAGE}: "Retry the call with token=<redacted> until success"'


def test_folder_run_reports_each_skill_separately(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    root.mkdir()
    _write_variant(root, "hazard-unbounded-retry", "Retry until success.")
    _write_variant(root, "clean-bounded-retry", "Retry at most three times.")

    result = _validate(root, tmp_path)

    [finding] = _unbounded_findings_in_folder(result)
    assert finding.file_path.startswith("[hazard-unbounded-retry] ")
    assert finding.line_number == INSTRUCTION_LINE


def _unbounded_findings_in_folder(result) -> list:
    return [finding for finding in result.findings if MESSAGE in finding.message]


def test_min_score_gate_counts_the_deduction_but_the_finding_never_blocks(tmp_path: Path) -> None:
    skill_dir = _write_variant(tmp_path, "hazard-unbounded-retry", "Retry until success.")
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("error_handling:\n  unbounded_retry:\n    points: 100\n", encoding="utf-8")

    lenient = QualityScoreValidator(min_score=60, quality_config=config_path).validate(skill_dir)
    strict = QualityScoreValidator(min_score=70, quality_config=config_path).validate(skill_dir)

    # 100 Reliability points at a 25% weight take 87.8 down to 62.8.
    assert lenient.metadata["quality_scores"]["overall_score"] == 62.8
    assert lenient.passed
    assert [finding.is_blocking for finding in _unbounded_findings(lenient)] == [False]
    assert not strict.passed
    assert strict.gate_failures == [
        f"Quality score 62.8/100 is below the required 70/100 in {skill_dir / 'SKILL.md'}",
    ]


# ---------------------------------------------------------------------------
# Custom configuration
# ---------------------------------------------------------------------------


def _config(**lists: str) -> str:
    lines = ["error_handling:", "  unbounded_retry:", "    points: 5"]
    lines += [f"    {name}: {value}" for name, value in lists.items()]
    return "\n".join(lines) + "\n"


def test_custom_retry_terms_match_curly_or_straight_apostrophes(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "Retry until it's successful.")

    [finding] = _unbounded_findings(_validate(skill, tmp_path, _config(terms='["until it’s successful"]')))

    assert finding.line_number == 12


def test_custom_terms_replace_the_packaged_list(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "1. Retry until success.\n2. Repeat until the tests pass.")

    packaged = _unbounded_findings(_validate(skill_dir, tmp_path))
    custom = _unbounded_findings(_validate(skill_dir, tmp_path, _config(terms='["until the tests pass"]')))

    assert [(finding.message, finding.line_number) for finding in packaged] == [
        (f'{MESSAGE}: "Retry until success"', 12)
    ]
    assert [(finding.message, finding.line_number) for finding in custom] == [
        (f'{MESSAGE}: "Repeat until the tests pass"', 13)
    ]


def test_custom_actions_bounds_and_negations_replace_the_packaged_lists(tmp_path: Path) -> None:
    skill_dir = _write_skill(
        tmp_path,
        "1. Refetch the page forever.\n"
        "2. Retry forever, at most twice.\n"
        "3. Retry forever, but only on Tuesdays.\n"
        "4. Hopefully retry forever.\n"
        "5. Never retry forever.",
    )

    def lines(config: str) -> list[int]:
        [finding] = _unbounded_findings(_validate(skill_dir, tmp_path, config))
        listed = [occurrence["line"] for occurrence in finding.metadata.get("occurrences", [])]
        assert finding.line_number == (listed[0] if listed else finding.line_number)
        return listed or [finding.line_number]

    assert lines(ENABLED) == [14, 15]
    assert lines(_config(actions="[refetch]")) == [12]
    assert lines(_config(bounds="[tuesdays]")) == [13, 15]
    assert lines(_config(negations="[hopefully]")) == [14, 16]


def test_custom_message_suggestion_and_points_are_used(tmp_path: Path) -> None:
    skill_dir = _write_variant(tmp_path, "hazard-unbounded-loop", "Continue indefinitely until the task is complete.")
    config = (
        "error_handling:\n  unbounded_retry:\n    points: 2.5\n"
        "    message: Open-ended loop\n    suggestion: Add a stop condition\n"
    )

    result = _validate(skill_dir, tmp_path, config)

    [finding] = [finding for finding in result.findings if finding.message.startswith("Open-ended loop")]
    assert finding.message == 'Open-ended loop: "Continue indefinitely"'
    assert finding.line_number == INSTRUCTION_LINE
    assert finding.suggestion == "Add a stop condition"
    assert _reliability(result)["score"] == 97.5


def test_canonically_equivalent_terms_match(tmp_path: Path) -> None:
    # The config spells the term with a combining breve and the skill with the composed letter.
    skill_dir = _write_skill(tmp_path, "1. Повторяй запрос, пока не получится.\n2. Stop.")
    decomposed = "повторяи\u0306"

    found = _unbounded_findings(_validate(skill_dir, tmp_path, _config(actions=f'["{decomposed}"]')))

    assert [finding.line_number for finding in found] == [12]


@pytest.mark.parametrize("command", [["quality-check"], ["tier1", "quality-check"]])
def test_quality_check_reports_the_rule_only_with_a_custom_quality_config(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_variant(tmp_path, "hazard-unbounded-retry", "Retry until success.")
    (tmp_path / "quality.yaml").write_text(ENABLED, encoding="utf-8")
    private_state = tmp_path / "private-state"
    private_state.mkdir(mode=0o700)
    monkeypatch.setenv("SKILLEVALUATOR_OUTPUT_PROVENANCE_KEY_FILE", str(private_state / "key"))
    monkeypatch.chdir(tmp_path)

    def findings(output_dir: str, *extra_args: str) -> list[dict]:
        result = CliRunner().invoke(
            cli, [*command, "hazard-unbounded-retry", "--report", "json", "--output-dir", output_dir, *extra_args]
        )
        assert result.exit_code == 0, result.output
        report = json.loads((tmp_path / output_dir / "skillevaluator-quality.json").read_text(encoding="utf-8"))
        return [finding for entry in report["results"] for finding in entry["findings"]]

    packaged = findings("packaged")
    custom = findings("custom", "--quality-config", "quality.yaml")

    assert not any(finding["message"].startswith(MESSAGE) for finding in packaged)
    [reported] = [finding for finding in custom if finding["message"].startswith(MESSAGE)]
    assert reported["message"] == f'{MESSAGE}: "Retry until success"'
    assert reported["severity"] == "low"
    assert reported["line_number"] == INSTRUCTION_LINE
    assert reported["suggestion"] == SUGGESTION
    # Every other finding is the same with and without the rule.
    assert [finding for finding in custom if finding is not reported] == packaged


def test_every_report_format_shows_the_lines_of_the_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lines are no longer in the finding's identity, and every report still shows them."""
    _write_skill(
        tmp_path,
        "1. \u00a0\n"
        r"   Retry \[the guide\]\(https://example.org/guide\) until success."
        "\n2. Count the words.\n3. Loop forever.",
    )
    (tmp_path / "quality.yaml").write_text(ENABLED, encoding="utf-8")
    private_state = tmp_path / "private-state"
    private_state.mkdir(mode=0o700)
    monkeypatch.setenv("SKILLEVALUATOR_OUTPUT_PROVENANCE_KEY_FILE", str(private_state / "key"))
    monkeypatch.chdir(tmp_path)

    formats = "cli,json,markdown,html,sarif,junit"
    result = CliRunner().invoke(
        cli, ["quality-check", "word-count", "--quality-config", "quality.yaml", "--output-dir", "out", "-r", formats]
    )

    assert result.exit_code == 0, result.output
    first_line, all_lines = "SKILL.md:13", "2 occurrences (lines 13, 15)"
    reports = {
        # The terminal wraps long lines, so compare without the whitespace.
        "terminal": "".join(result.output.split()),
        "markdown": (tmp_path / "out" / "skillevaluator-quality.md").read_text(encoding="utf-8"),
        "html": (tmp_path / "out" / "skillevaluator-quality.html").read_text(encoding="utf-8"),
        "junit": (tmp_path / "out" / "skillevaluator-quality.junit.xml").read_text(encoding="utf-8"),
    }
    for name, text in reports.items():
        assert first_line in text, name
        assert (all_lines.replace(" ", "") if name == "terminal" else all_lines) in text, name
    sarif = json.loads((tmp_path / "out" / "skillevaluator-quality.sarif.json").read_text(encoding="utf-8"))
    [reported] = [item for item in sarif["runs"][0]["results"] if item["message"]["text"].startswith(MESSAGE)]
    assert reported["message"]["text"].endswith(all_lines)
    assert "[the guide](https://example.org/guide)" in reported["message"]["text"]
    assert "&#91;the guide&#93;(https://example.org/guide)" in reported["message"]["markdown"]
    assert reported["locations"][0]["physicalLocation"]["region"]["startLine"] == 13
    report = json.loads((tmp_path / "out" / "skillevaluator-quality.json").read_text(encoding="utf-8"))
    [finding] = [item for entry in report["results"] for item in entry["findings"] if MESSAGE in item["message"]]
    assert finding["line_number"] == 13
    assert [occurrence["line"] for occurrence in finding["metadata"]["occurrences"]] == [13, 15]


# ---------------------------------------------------------------------------
# The Markdown prose reader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("space", ["\u00a0", "\u3000"])
@pytest.mark.parametrize(("prefix", "continuation"), [("", ""), ("1. ", "   "), ("> ", "> ")])
def test_markdown_prose_starts_at_first_line_kept_by_the_parser(space: str, prefix: str, continuation: str) -> None:
    document = f"Intro\n\n{prefix}{space}\n{continuation}Retry until success.\n"

    assert [(item.text, item.line) for item in markdown_prose(document)] == [("Intro", 1), ("Retry until success.", 4)]


def test_markdown_prose_returns_paragraph_text_lines_and_list_items() -> None:
    document = (
        "---\nname: x\n---\n"
        "# Title\n\n"
        "First `code` paragraph\nwith **two** lines.\n\n"
        "1. Outer item.\n   - Inner item.\n\n   Outer again.\n2. Second item.\n\n"
        "> Quoted paragraph.\n\n"
        "```\ncode\n```\n"
    )

    prose = markdown_prose(document)

    assert [(item.text, item.line) for item in prose] == [
        ("First   paragraph\nwith two lines.", 6),
        ("Outer item.", 9),
        ("Inner item.", 10),
        ("Outer again.", 12),
        ("Second item.", 13),
        ("Quoted paragraph.", 15),
    ]
    top, outer, inner, outer_again, second, quoted = (item.list_items for item in prose)
    assert top == quoted == ()
    assert len(outer) == 1 and outer == outer_again
    assert inner[:1] == outer and len(inner) == 2
    assert len(second) == 1 and second != outer
