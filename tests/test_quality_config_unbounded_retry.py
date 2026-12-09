# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the opt-in unbounded-retry quality rule (issue #1037)."""

from pathlib import Path

import pytest

from skillevaluator.quality_config import (
    QualityConfigError,
    load_quality_config,
    load_quality_config_with_provenance,
    quality_config_digest,
)

LISTS = ("actions", "terms", "bounds", "negations")


def _write_config(tmp_path: Path, body: str) -> Path:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(body, encoding="utf-8")
    return config_path


def _packaged_rule() -> dict:
    return load_quality_config()["error_handling"]["unbounded_retry"]


def _digest(path: Path | None) -> str:
    return load_quality_config_with_provenance(path)[1]["digest"]


def test_packaged_rule_is_off() -> None:
    rule = _packaged_rule()

    assert rule["points"] == 0
    assert type(rule["points"]) is int
    assert rule["message"] == "Unbounded retry or loop instruction"
    assert "retry count" in rule["suggestion"]
    assert set(rule) == {"points", "message", "suggestion", *LISTS}


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("actions", {"retry", "keep trying", "keep retrying", "try again", "loop", "continue", "repeat", "poll"}),
        (
            "terms",
            {
                "until success",
                "until successful",
                "until it works",
                "until it succeeds",
                "indefinitely",
                "forever",
                "without limit",
                "as many times as needed",
            },
        ),
        ("bounds", {"at most", "up to", "max", "timeout", "stop after", "give up after", "then return the error"}),
        ("negations", {"do not", "never", "avoid", "don't", "bad instruction"}),
    ],
)
def test_packaged_lists_hold_the_documented_english_wording(setting: str, expected: set[str]) -> None:
    assert expected <= set(_packaged_rule()[setting])


@pytest.mark.parametrize("setting", LISTS)
def test_packaged_lists_cover_english_russian_and_chinese(setting: str) -> None:
    entries = _packaged_rule()[setting]

    assert any(entry.isascii() for entry in entries)
    assert any("Ѐ" <= char <= "ӿ" for entry in entries for char in entry)
    assert any("一" <= char <= "鿿" for entry in entries for char in entry)


def test_custom_file_that_omits_the_rule_keeps_it_off(tmp_path: Path) -> None:
    config = load_quality_config(_write_config(tmp_path, "error_handling:\n  mentioned:\n    points: 9\n"))

    assert config["error_handling"]["unbounded_retry"] == _packaged_rule()


def test_overlay_enables_the_rule_and_keeps_the_packaged_lists(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, "error_handling:\n  unbounded_retry:\n    points: 5\n")

    config = load_quality_config(config_path)

    assert config["error_handling"]["unbounded_retry"] == {**_packaged_rule(), "points": 5}
    # Turning the rule on leaves every other packaged rule as it was.
    packaged = load_quality_config()
    assert config["expected_headers"] == packaged["expected_headers"]
    for section in ("efficiency", "discoverability", "correctness"):
        assert config[section] == packaged[section]
    assert {name: rule for name, rule in config["error_handling"].items() if name != "unbounded_retry"} == {
        name: rule for name, rule in packaged["error_handling"].items() if name != "unbounded_retry"
    }


@pytest.mark.parametrize("setting", LISTS)
def test_overlay_replaces_one_list_and_keeps_the_others(tmp_path: Path, setting: str) -> None:
    config_path = _write_config(
        tmp_path, f'error_handling:\n  unbounded_retry:\n    {setting}: ["until the tests pass", bis zum Erfolg]\n'
    )

    rule = load_quality_config(config_path)["error_handling"]["unbounded_retry"]

    assert rule == {**_packaged_rule(), setting: ["until the tests pass", "bis zum Erfolg"]}


def test_overlay_accepts_fractional_points_and_custom_text(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        "error_handling:\n  unbounded_retry:\n    points: 2.5\n"
        "    message: Open-ended loop\n    suggestion: Add a stop condition\n",
    )

    rule = load_quality_config(config_path)["error_handling"]["unbounded_retry"]

    assert (rule["points"], rule["message"], rule["suggestion"]) == (2.5, "Open-ended loop", "Add a stop condition")


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("    points: -1\n", r"error_handling\.unbounded_retry\.points must be a non-negative number"),
        ("    points: true\n", r"error_handling\.unbounded_retry\.points must be a non-negative number"),
        ('    points: "5"\n', r"error_handling\.unbounded_retry\.points must be a non-negative number"),
        ("    points:\n", r"error_handling\.unbounded_retry\.points must be a non-negative number"),
        ("    points: .inf\n", r"error_handling\.unbounded_retry\.points must be a non-negative number"),
        ('    message: " "\n', r"error_handling\.unbounded_retry\.message must be a non-empty string"),
        ("    suggestion: 3\n", r"error_handling\.unbounded_retry\.suggestion must be a non-empty string"),
        ("    terms: []\n", r"error_handling\.unbounded_retry\.terms must be a non-empty list"),
        ("    terms: forever\n", r"error_handling\.unbounded_retry\.terms must be a non-empty list"),
        ("    actions: []\n", r"error_handling\.unbounded_retry\.actions must be a non-empty list"),
        ("    actions: {retry: true}\n", r"error_handling\.unbounded_retry\.actions must be a non-empty list"),
        ("    bounds:\n", r"error_handling\.unbounded_retry\.bounds must be a non-empty list"),
        ("    negations: []\n", r"error_handling\.unbounded_retry\.negations must be a non-empty list"),
        ('    terms: [forever, ""]\n', r"error_handling\.unbounded_retry\.terms\[1\] must be a non-blank string"),
        ("    actions: [retry, 3]\n", r"error_handling\.unbounded_retry\.actions\[1\] must be a non-blank string"),
        ("    bounds: [no]\n", r"error_handling\.unbounded_retry\.bounds\[0\] must be a non-blank string"),
        (
            "    terms: [forever, Forever]\n",
            r"duplicate entry 'Forever' in error_handling\.unbounded_retry\.terms",
        ),
        (
            "    negations: [never, NEVER]\n",
            r"duplicate entry 'NEVER' in error_handling\.unbounded_retry\.negations",
        ),
        (
            "    term: [forever]\n",
            r"unknown key\(s\) in error_handling\.unbounded_retry: term "
            r"\(allowed: actions, bounds, message, negations, points, suggestion, terms\)",
        ),
        ("    patterns: ['retry .* forever']\n", r"unknown key\(s\) in error_handling\.unbounded_retry: patterns"),
        ("    enabled: true\n", r"unknown key\(s\) in error_handling\.unbounded_retry: enabled"),
    ],
)
def test_invalid_rule_values_are_rejected(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, "error_handling:\n  unbounded_retry:\n" + body)

    with pytest.raises(QualityConfigError, match=rf"^{tmp_path}.*{match}"):
        load_quality_config(config_path)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("error_handling:\n  unbounded_retry: 5\n", r"error_handling\.unbounded_retry must be a mapping"),
        ("error_handling:\n  unbounded_retry: [forever]\n", r"error_handling\.unbounded_retry must be a mapping"),
        (
            "error_handling:\n  unbounded_retries:\n    points: 5\n",
            r"unknown key\(s\) in error_handling: unbounded_retries",
        ),
        ("unbounded_retry:\n  points: 5\n", r"unknown key\(s\) in top level: unbounded_retry"),
    ],
)
def test_misplaced_rule_is_rejected(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(QualityConfigError, match=match):
        load_quality_config(_write_config(tmp_path, body))


def test_custom_digest_declares_only_the_rule_keys_the_file_sets(tmp_path: Path) -> None:
    enabled = _write_config(tmp_path, "error_handling:\n  unbounded_retry:\n    points: 5\n")
    assert _digest(enabled) == quality_config_digest({"error_handling": {"unbounded_retry": {"points": 5}}})

    with_terms = _write_config(tmp_path, "error_handling:\n  unbounded_retry:\n    points: 5\n    terms: [forever]\n")
    assert _digest(with_terms) == quality_config_digest(
        {"error_handling": {"unbounded_retry": {"points": 5, "terms": ["forever"]}}}
    )


def test_custom_digest_is_the_same_whether_or_not_the_packaged_file_has_the_rule(tmp_path: Path) -> None:
    """A custom file that does not set the rule keeps its digest: it covers only the file's own rules."""
    custom = _write_config(tmp_path, "expected_headers: []\nerror_handling:\n  mentioned:\n    points: 9\n")

    assert _digest(custom) == quality_config_digest(
        {"expected_headers": [], "error_handling": {"mentioned": {"points": 9}}}
    )


def test_packaged_digest_covers_the_rule() -> None:
    """The packaged digest covers the whole packaged file, so it includes the rule although it is off."""
    packaged = load_quality_config()
    without_rule = {
        **packaged,
        "error_handling": {
            name: rule for name, rule in packaged["error_handling"].items() if name != "unbounded_retry"
        },
    }

    assert _digest(None) == quality_config_digest(packaged)
    assert _digest(None) != quality_config_digest(without_rule)
