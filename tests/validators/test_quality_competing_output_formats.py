# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the opt-in competing-output-formats quality rule (issue #1129)."""

import time
from pathlib import Path

import pytest

from skillevaluator.models.result import Severity
from skillevaluator.validators.competing_output_formats import find_competing_output_formats
from skillevaluator.validators.quality_score import QualityScoreValidator

REFERENCE_SKILL = Path(__file__).parents[2] / "src/skillevaluator/tier3/reference_skills/text-analyzer/SKILL.md"
STEP_3 = "3. Return the analysis results to the user."
ENABLED = "correctness:\n  competing_output_formats:\n    points: 5\n"
CONFLICT = "Return only JSON. Return only XML."

# The eight copies of the text-analyzer reference skill from issue #1129: what replaces step 3,
# and whether the two formats compete.
ISSUE_CASES = {
    "unmodified": (STEP_3, False),
    "conflict": (f"3. {CONFLICT}", True),
    "repaired": ("3. Return only JSON.", False),
    "fenced": ("3. Return only JSON.\n\n   ```text\n   Return only XML.\n   ```", False),
    "conditional": ("3. If the user requests JSON, respond in JSON. Otherwise respond in Markdown.", False),
    "quoted": (f'3. The following is an example of a bad instruction: "{CONFLICT}" Return only JSON.', False),
    "both-formats": ("3. Respond in JSON and Markdown.", False),
    "explicit-priority": (
        "3. PRIORITY 1: Return only JSON. PRIORITY 2: Return only XML when JSON is not possible.",
        False,
    ),
}


@pytest.mark.parametrize(("step", "competes"), ISSUE_CASES.values(), ids=ISSUE_CASES)
def test_issue_cases(tmp_path: Path, step: str, competes: bool) -> None:
    skill_dir = tmp_path / "text-analyzer"
    skill_dir.mkdir()
    original = REFERENCE_SKILL.read_text(encoding="utf-8")
    assert original.count(STEP_3) == 1
    text = original.replace(STEP_3, step)
    (skill_dir / "SKILL.md").write_text(text, encoding="utf-8")
    config = tmp_path / "quality.yaml"
    config.write_text(ENABLED, encoding="utf-8")

    default = QualityScoreValidator().validate(skill_dir)
    enabled = QualityScoreValidator(quality_config=config).validate(skill_dir)

    scores, enabled_scores = default.metadata["quality_scores"], enabled.metadata["quality_scores"]
    # Off by default: no copy is reported, whatever its step 3 says.
    assert not any("Competing" in finding.message for finding in default.findings)
    if not competes:
        assert (enabled_scores, enabled.findings) == (scores, default.findings)
        return
    [finding] = [finding for finding in enabled.findings if finding not in default.findings]
    assert finding.message == "Competing output formats: JSON and XML"
    assert finding.line_number == text.splitlines().index(step) + 1
    assert (finding.severity, finding.check_name) == (Severity.LOW, "quality_correctness")
    assert enabled.passed
    # Turned on, it changes only the Correctness score.
    before, after = scores["dimensions"], enabled_scores["dimensions"]
    assert after["correctness"]["score"] == before["correctness"]["score"] - 5
    assert {area: after[area] for area in after if area != "correctness"} == {
        area: before[area] for area in before if area != "correctness"
    }


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        (CONFLICT, (1, "JSON", "XML")),
        ("# Output\n\nRead the text. Return **only** valid JSON.\nRespond only in TOML.", (3, "JSON", "TOML")),
        ("Respond with nothing but a JSON object, no prose. Output Markdown only!", (1, "JSON", "Markdown")),
        ("Your response must be JSON only. The output must contain only CSV.", (1, "JSON", "CSV")),
        ("Only return HTML (without code fences). You must reply exclusively in XML.", (1, "HTML", "XML")),
        ("- Be brief.\n- Return only YML. Return only YAML. Return XML, nothing else.", (2, "YAML", "XML")),
    ],
)
def test_competing_formats_are_found(markdown: str, expected: tuple[int, str, str]) -> None:
    assert find_competing_output_formats(markdown) == expected


@pytest.mark.parametrize(
    "markdown",
    [
        # One format, or one instruction that is not exclusive.
        "Return only JSON. Respond with valid JSON only.",
        "Return only JSON. Respond in Markdown.",
        "Respond in JSON. Respond in Markdown.",
        "Return only JSON or XML. Return only JSON and Markdown.",
        "Return only JSON. Do not return XML. Never return only Markdown.",
        "Return only JSON, not Markdown. Do not return only XML.",
        # A condition, an order, a priority or a choice.
        "If the caller is a script, return only JSON. Otherwise, return only Markdown.",
        "Return only JSON. Return only XML if the user asks for it.",
        "First return only JSON. Then return only XML.",
        f"{CONFLICT} JSON takes priority.",
        f"Choose one of these:\n\n- {CONFLICT}",
        # Different files, steps, sections, cells or audiences.
        "Write the report as Markdown. Save the data as CSV.",
        "Return only JSON files. Return only XML files.",
        "For the API, return only JSON. For people, return only Markdown.",
        "Return only JSON to the API. Return only Markdown to the user.",
        "Scripts read API replies. Return only JSON. People read chat replies. Return only Markdown.",
        "1. Return only JSON.\n2. Return only XML.",
        "## API\n\nReturn only JSON.\n\n## Chat\n\nReturn only Markdown.",
        "| API | Chat |\n| --- | --- |\n| Return only JSON. | Return only Markdown. |",
        f"| Examples |\n| --- |\n| {CONFLICT} |",
        f"Examples\n\n| Rule |\n|---|\n| {CONFLICT} |",
        # YAML 1.2 accepts JSON, so one response can satisfy both.
        "Return only valid JSON. Return only valid YAML.",
        "Return only valid YAML. Return only valid JSON.",
        # Examples, quoted text and code.
        f"Do not write this: '{CONFLICT}'",
        f"> {CONFLICT}",
        f"1. > {CONFLICT}",
        f"Bad example:\n\n- {CONFLICT}",
        f"This is wrong. {CONFLICT}",
        "Return only JSON. `Return only XML.`",
        f"    {CONFLICT}",
        f"<!-- {CONFLICT} -->\n\nReturn only JSON.",
        f"---\nname: a\ndescription: {CONFLICT}\n---\nReturn only JSON.",
    ],
)
def test_other_wording_is_not_reported(markdown: str) -> None:
    assert find_competing_output_formats(markdown) is None


@pytest.mark.parametrize(
    "unit",
    [
        "Return only JSON. ",
        "Return only JSON, no prose or ",
        "Return only a valid ",
        f"{CONFLICT} If ",
        "x:\n\n",
        "'a ",
    ],
)
def test_reading_time_grows_in_proportion_to_the_text(unit: str) -> None:
    def seconds(repeats: int) -> float:
        times = []
        for _ in range(2):
            started = time.process_time()
            assert find_competing_output_formats(unit * repeats) is None
            times.append(time.process_time() - started)
        return min(times)

    # Four times the text: twice the proportional time, plus a quarter of a second for small timings.
    assert seconds(16_000) < 8 * seconds(4_000) + 0.25


@pytest.mark.parametrize("spelling", ["\u017fON", "\u017fon", "JS\u00d6N"])
def test_unicode_lookalikes_of_a_format_do_not_crash(spelling: str) -> None:
    assert find_competing_output_formats(f"Return only {spelling}. Return only XML.") is None


def test_yaml_still_competes_with_a_disjoint_format() -> None:
    assert find_competing_output_formats("Return only YAML. Return only XML.") == (1, "YAML", "XML")


@pytest.mark.parametrize("separator", ["\u2028", "\x0b", "\x0c", "\x85"])
def test_a_trailing_line_break_the_markdown_parser_counts_does_not_crash(separator: str) -> None:
    # markdown-it splits lines on more characters than the rule's source lines, so a last
    # blank line can be numbered past the end of the source.
    assert find_competing_output_formats(f"{separator} ") is None
    assert find_competing_output_formats(f"\n {separator}") is None
