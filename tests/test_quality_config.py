# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest

from skillevaluator.quality_config import (
    QualityConfigError,
    load_quality_config,
    load_quality_config_with_provenance,
    quality_config_digest,
)
from skillevaluator.validators.quality_score import QualityScoreValidator


def test_packaged_default_quality_config_is_available() -> None:
    config = load_quality_config()

    assert config["expected_headers"] == [
        {
            "heading": "## Prerequisites",
            "alternatives": [
                "## Requirements",
                "## Предварительные условия",
                "## Требования",
                "## 前提条件",
                "## 先决条件",
                "## 前提條件",
                "## 先決條件",
                "## 前置条件",
                "## 前置條件",
                "## 环境要求",
                "## 環境要求",
            ],
            "points": 5,
            "message": "No prerequisites/requirements documented",
            "suggestion": "Document dependencies, API keys, or setup needed",
        },
        {
            "heading": "## Limitations",
            "alternatives": ["## Ограничения", "## 限制", "## 局限性", "## 已知限制", "## 注意事项", "## 注意事項"],
            "points": 5,
            "message": "No limitations documented",
            "suggestion": "Add '## Limitations' section with known issues/constraints",
        },
        {
            "heading": "## Troubleshooting",
            "alternatives": [
                "## Common Issues",
                "## FAQ",
                "## Устранение неполадок",
                "## Решение проблем",
                "## 故障排除",
                "## 疑难解答",
                "## 疑難解答",
                "## 疑難排解",
                "## 故障排查",
                "## 常见问题",
                "## 常見問題",
            ],
            "points": 5,
            "message": "No troubleshooting section documented",
            "suggestion": "Add '## Troubleshooting' with Error/Cause/Solution patterns",
        },
    ]
    # Upstream deducted the int 5, so reports keep "deduction": 5 rather than 5.0.
    assert all(type(rule["points"]) is int for rule in config["expected_headers"])


def test_quality_config_can_be_overridden(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(
        'expected_headers:\n  - heading: "## Failure Constellations"\n'
        '    alternatives:\n      - "## Known Failures"\n'
        "    message: No failure constellations documented\n"
        "    suggestion: Add '## Failure Constellations'\n"
        '  - heading: "### Security"\n    points: 8.5\n'
        "    message: No security notes documented\n"
        "    suggestion: Add '### Security'\n",
        encoding="utf-8",
    )

    config = load_quality_config(config_path)

    assert config["expected_headers"] == [
        {
            "heading": "## Failure Constellations",
            "alternatives": ["## Known Failures"],
            "points": 5,
            "message": "No failure constellations documented",
            "suggestion": "Add '## Failure Constellations'",
        },
        {
            "heading": "### Security",
            "alternatives": [],
            "points": 8.5,
            "message": "No security notes documented",
            "suggestion": "Add '### Security'",
        },
    ]


@pytest.mark.parametrize(
    "config",
    [
        "expected_headers: not-a-list\n",
        "expected_headers:\n  - heading: Limitations\n",
        'expected_headers:\n  - heading: "##   "\n',
        'expected_headers:\n  - heading: "## Limitations"\n    alternatives: not-a-list\n',
        'expected_headers:\n  - heading: "## Limitations"\n    points: -1\n',
        'expected_headers:\n  - heading: "## Limitations"\n    message: ""\n',
        'expected_headers:\n  - heading: "## Limitations"\n    suggestion:\n',
        'expected_headers:\n  - heading: "## Limitations"\n    message: [Missing]\n',
    ],
)
def test_quality_config_rejects_invalid_expected_headers(tmp_path: Path, config: str) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(config, encoding="utf-8")

    with pytest.raises(QualityConfigError, match="expected_headers"):
        load_quality_config(config_path)


def test_quality_config_generates_message_and_suggestion_when_omitted(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(
        'expected_headers:\n  - heading: "## Security"\n'
        '  - heading: "## Prerequisites"\n    alternatives:\n      - "## Requirements"\n    points: 5\n'
        '  - heading: "## Limitations"\n    message: No limitations documented\n',
        encoding="utf-8",
    )

    config = load_quality_config(config_path)

    assert [(rule["message"], rule["suggestion"]) for rule in config["expected_headers"]] == [
        ("Missing expected heading: '## Security'", "Add a '## Security' section"),
        (
            "Missing expected heading: '## Prerequisites' or '## Requirements'",
            "Add one of these sections: '## Prerequisites' or '## Requirements'",
        ),
        ("No limitations documented", "Add a '## Limitations' section"),
    ]


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            "expected_headers: []\nexpected_header: []\n",
            r"unknown key\(s\) in top level: expected_header",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    point: 10\n'
            "    message: Missing\n    suggestion: Add it\n",
            r"unknown key\(s\) in expected_headers\[0\]: point",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    message: Missing\n    suggestion: Add it\n'
            '  - heading: "## Limits"\n    alternatives:\n      - "##  Limitations"\n'
            "    message: Missing\n    suggestion: Add it\n",
            r"duplicate heading '## Limitations' in expected_headers\[1\] \(already listed in expected_headers\[0\]\)",
        ),
        (
            'expected_headers:\n  - heading: "## Réglages"\n  - heading: "## Re\u0301glages"\n',
            r"duplicate heading .* in expected_headers\[1\] \(already listed in expected_headers\[0\]\)",
        ),
    ],
)
def test_quality_config_rejects_unknown_keys_and_duplicate_headings(tmp_path: Path, config: str, match: str) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(config, encoding="utf-8")

    with pytest.raises(QualityConfigError, match=match):
        load_quality_config(config_path)


def test_quality_config_errors_name_the_file_and_yaml_position(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("expected_headers: [\n", encoding="utf-8")

    with pytest.raises(QualityConfigError) as exc_info:
        load_quality_config(config_path)

    message = str(exc_info.value)
    assert message.startswith(f"{config_path}: invalid YAML: line 2, column 1: ")
    assert "\n" not in message


def test_quality_config_rejects_non_utf8_file(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("expected_headers: []\n", encoding="utf-16")

    with pytest.raises(QualityConfigError, match="not valid UTF-8"):
        load_quality_config(config_path)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            'expected_headers:\n  - heading: "## Prerequisites"\nexpected_headers:\n  - heading: "## Security"\n',
            r"invalid YAML: line 3, column 1: duplicate key 'expected_headers'",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    points: 5\n    points: 10\n',
            r"invalid YAML: line 4, column 5: duplicate key 'points'",
        ),
        ("expected_headers: " + "[" * 10000 + "]" * 10000 + "\n", r"invalid YAML: .*nesting depth exceeds 100"),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    points: ' + "9" * 400 + "\n",
            r"expected_headers\[0\]\.points must be a non-negative number",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    points: ' + "9" * 5000 + "\n",
            r"invalid YAML: cannot parse a value: Exceeds the limit",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    message: 2026-02-30\n',
            r"invalid YAML: cannot parse a value: day (?:is out of range|\d+ must be in range)",
        ),
        (
            'expected_headers:\n  - heading: "## Limitations"\n    points: !!int abc\n',
            r"invalid YAML: cannot parse a value: invalid literal for int\(\)",
        ),
    ],
    ids=[
        "duplicate-top-level-key",
        "duplicate-rule-key",
        "deep-nesting",
        "points-overflow",
        "integer-digit-limit",
        "impossible-date",
        "bad-explicit-tag",
    ],
)
def test_quality_config_rejects_duplicate_keys_and_pathological_values(tmp_path: Path, config: str, match: str) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(config, encoding="utf-8")

    with pytest.raises(QualityConfigError, match=match):
        load_quality_config(config_path)


def test_quality_config_digest_ignores_formatting_but_not_rules(tmp_path: Path) -> None:
    compact = tmp_path / "compact.yaml"
    compact.write_text('expected_headers: [{heading: "## Limitations", points: 5}]\n', encoding="utf-8")
    verbose = tmp_path / "verbose.yaml"
    verbose.write_text(
        '# team rules\nexpected_headers:\n  - heading:   "##   Limitations"\n    points: 5\n',
        encoding="utf-8",
    )
    changed = tmp_path / "changed.yaml"
    changed.write_text('expected_headers:\n  - heading: "## Limitations"\n    points: 6\n', encoding="utf-8")

    digest = quality_config_digest(load_quality_config(compact))

    assert digest.startswith("sha256:") and len(digest) == 71
    assert quality_config_digest(load_quality_config(verbose)) == digest
    assert quality_config_digest(load_quality_config(changed)) != digest


def test_quality_config_provenance_names_custom_file_without_its_directory(tmp_path: Path) -> None:
    config_path = tmp_path / "team-quality.yaml"
    config_path.write_text("expected_headers: []\n", encoding="utf-8")

    assert load_quality_config_with_provenance(config_path)[1] == {
        "source": "custom",
        "file": "team-quality.yaml",
        "digest": quality_config_digest({"expected_headers": []}),
    }
    assert load_quality_config_with_provenance(None)[1]["file"] is None


PACKAGED_ERROR_HANDLING = {
    "mentioned": {
        "points": 10,
        "message": "No mention of error handling or validation",
        "suggestion": "Document expected errors and how to handle them",
        "terms": [
            "error",
            "errors",
            "exception",
            "exceptions",
            "invalid",
            "fail",
            "fails",
            "failed",
            "failure",
            "failures",
            "failing",
            "validate",
            "validates",
            "validated",
            "validating",
            "validation",
            "validations",
            "ошибка",
            "ошибки",
            "ошибок",
            "ошибке",
            "ошибкой",
            "ошибку",
            "ошибкам",
            "ошибками",
            "ошибках",
            "ошибочно",
            "исключение",
            "исключения",
            "исключению",
            "исключением",
            "исключении",
            "исключений",
            "исключениями",
            "невалидный",
            "невалидная",
            "невалидное",
            "невалидные",
            "сбой",
            "сбои",
            "сбоя",
            "сбое",  # noqa: RUF001 -- intentional Cyrillic vocabulary
            "сбоев",
            "не удалось",
            "не удался",
            "валидация",
            "валидирует",
            "не найден",
            "недоступен",
            "错误",
            "异常",
            "失败",
            "无效",
            "验证",
            "校验",
            "錯誤",
            "異常",
            "失敗",
            "無效",
            "驗證",
            "校驗",
        ],
    },
    "scripts": {
        "points": 5,
        "message": "Scripts may lack error handling",
        "suggestion": "Scripts should handle errors explicitly",
        "markers": ["if not ", "if error", "raise", "assert", "ValueError", "FileNotFoundError"],
    },
    "lib": {
        "points": 5,
        "message": "Lib modules may lack error handling",
        "suggestion": "Library code should handle errors explicitly with try/except or raise",
        "markers": ["raise", "assert", "ValueError", "TypeError", "RuntimeError"],
    },
    # The opt-in rule is pinned word for word in test_quality_config_unbounded_retry.py.
    "unbounded_retry": load_quality_config()["error_handling"]["unbounded_retry"],
}


def _write_config(tmp_path: Path, body: str) -> Path:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("expected_headers: []\n" + body, encoding="utf-8")
    return config_path


def test_packaged_error_handling_rules_match_expected_defaults() -> None:
    error_handling = load_quality_config()["error_handling"]

    assert error_handling == PACKAGED_ERROR_HANDLING
    assert all(type(block["points"]) is int for block in error_handling.values())


def test_custom_file_without_error_handling_keeps_packaged_rules(tmp_path: Path) -> None:
    config = load_quality_config(_write_config(tmp_path, ""))

    assert config["expected_headers"] == []
    assert config["error_handling"] == PACKAGED_ERROR_HANDLING


def test_custom_error_handling_overlays_packaged_rules_key_by_key(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path, "error_handling:\n  scripts:\n    points: 2\n  mentioned:\n    terms: [oops]\n"
    )

    error_handling = load_quality_config(config_path)["error_handling"]

    assert error_handling["scripts"] == {**PACKAGED_ERROR_HANDLING["scripts"], "points": 2}
    assert error_handling["mentioned"] == {**PACKAGED_ERROR_HANDLING["mentioned"], "terms": ["oops"]}
    assert error_handling["lib"] == PACKAGED_ERROR_HANDLING["lib"]


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("error_handling: []\n", r"error_handling must be a mapping"),
        ("error_handling:\n  retries: {}\n", r"unknown key\(s\) in error_handling: retries"),
        (
            "error_handling:\n  mentioned:\n    point: 3\n",
            r"unknown key\(s\) in error_handling\.mentioned: point \(allowed: message, points, suggestion, terms\)",
        ),
        ("error_handling:\n  scripts:\n    terms: [raise]\n", r"unknown key\(s\) in error_handling\.scripts: terms"),
        ("error_handling:\n  lib: [raise]\n", r"error_handling\.lib must be a mapping"),
        ("error_handling:\n  scripts:\n    points: -1\n", r"error_handling\.scripts\.points must be a non-negative"),
        ("error_handling:\n  scripts:\n    points: true\n", r"error_handling\.scripts\.points must be a non-negative"),
        ('error_handling:\n  scripts:\n    points: "5"\n', r"error_handling\.scripts\.points must be a non-negative"),
        ('error_handling:\n  lib:\n    message: " "\n', r"error_handling\.lib\.message must be a non-empty string"),
        ("error_handling:\n  lib:\n    suggestion: 3\n", r"error_handling\.lib\.suggestion must be a non-empty string"),
        (
            "error_handling:\n  scripts:\n    markers: []\n",
            r"error_handling\.scripts\.markers must be a non-empty list",
        ),
        (
            "error_handling:\n  scripts:\n    markers: raise\n",
            r"error_handling\.scripts\.markers must be a non-empty list",
        ),
        (
            'error_handling:\n  scripts:\n    markers: [""]\n',
            r"error_handling\.scripts\.markers\[0\] must be a non-blank",
        ),
        (
            "error_handling:\n  lib:\n    markers: [raise, 3]\n",
            r"error_handling\.lib\.markers\[1\] must be a non-blank",
        ),
        (
            "error_handling:\n  scripts:\n    markers: [raise, raise]\n",
            r"duplicate entry 'raise' in error_handling\.scripts\.markers",
        ),
        (
            "error_handling:\n  mentioned:\n    terms: [Error, error]\n",
            r"duplicate entry 'error' in error_handling\.mentioned\.terms",
        ),
    ],
)
def test_quality_config_rejects_invalid_error_handling(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, body)

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(config_path)


def test_error_handling_markers_are_case_sensitive_so_case_variants_are_distinct(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, "error_handling:\n  lib:\n    markers: [Raise, raise]\n")

    assert load_quality_config(config_path)["error_handling"]["lib"]["markers"] == ["Raise", "raise"]


def test_quality_config_digest_covers_error_handling(tmp_path: Path) -> None:
    compact = tmp_path / "compact.yaml"
    compact.write_text("expected_headers: []\nerror_handling: {mentioned: {points: 9}}\n", encoding="utf-8")
    verbose = tmp_path / "verbose.yaml"
    verbose.write_text(
        "# team rules\nexpected_headers: []\nerror_handling:\n  mentioned:\n    points:   9\n", encoding="utf-8"
    )
    packaged_headings_only = _write_config(tmp_path, "")

    digest = _digest(compact)

    assert _digest(verbose) == digest
    assert _digest(packaged_headings_only) != digest


def _digest(path: Path | None) -> str:
    return load_quality_config_with_provenance(path)[1]["digest"]


def test_packaged_digest_covers_the_whole_packaged_config() -> None:
    assert _digest(None) == quality_config_digest(load_quality_config())


def test_custom_digest_covers_only_the_rules_the_file_sets(tmp_path: Path) -> None:
    def write(name: str, body: str) -> Path:
        path = tmp_path / name
        path.write_text("expected_headers: []\n" + body, encoding="utf-8")
        return path

    headings_only = write("headings-only.yaml", "")
    empty_section = write("empty-section.yaml", "error_handling: {mentioned: {}}\n")
    one_key = write("one-key.yaml", "error_handling: {mentioned: {points: 9}}\n")

    assert _digest(headings_only) == quality_config_digest({"expected_headers": []})
    assert _digest(empty_section) == _digest(headings_only)
    assert _digest(one_key) == quality_config_digest(
        {"expected_headers": [], "error_handling": {"mentioned": {"points": 9}}}
    )


def test_custom_digest_ignores_packaged_defaults_the_file_omits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator import quality_config

    custom = _write_config(tmp_path, "error_handling: {scripts: {points: 2}}\n")
    before_config, before = load_quality_config_with_provenance(custom)
    changed_default = tmp_path / "changed-default.yaml"
    changed_default.write_text(
        quality_config.DEFAULT_QUALITY_CONFIG.read_text(encoding="utf-8").replace("points: 10", "points: 11"),
        encoding="utf-8",
    )
    monkeypatch.setattr(quality_config, "DEFAULT_QUALITY_CONFIG", changed_default)

    after_config, after = load_quality_config_with_provenance(custom)

    assert after_config["error_handling"]["mentioned"]["points"] == 11  # the new default still applies
    assert before_config["error_handling"]["mentioned"]["points"] == 10
    assert after["digest"] == before["digest"]


def test_custom_file_without_expected_headers_keeps_the_packaged_list(tmp_path: Path) -> None:
    custom = tmp_path / "quality.yaml"
    custom.write_text("error_handling: {mentioned: {points: 9}}\n", encoding="utf-8")

    config = load_quality_config(custom)

    assert config["expected_headers"] == load_quality_config()["expected_headers"]
    assert len(config["expected_headers"]) == 3
    assert config["error_handling"]["mentioned"]["points"] == 9


def test_explicit_expected_headers_replaces_or_empties_the_packaged_list(tmp_path: Path) -> None:
    custom = tmp_path / "quality.yaml"
    custom.write_text("expected_headers: []\n", encoding="utf-8")
    assert load_quality_config(custom)["expected_headers"] == []

    custom.write_text('expected_headers:\n  - heading: "## Examples"\n', encoding="utf-8")
    assert [rule["heading"] for rule in load_quality_config(custom)["expected_headers"]] == ["## Examples"]


@pytest.mark.parametrize("body", ["expected_headers:\n", "expected_headers: {}\n", "expected_headers: x\n"])
def test_present_expected_headers_must_still_be_a_list(tmp_path: Path, body: str) -> None:
    custom = tmp_path / "quality.yaml"
    custom.write_text(body, encoding="utf-8")

    with pytest.raises(QualityConfigError, match="expected_headers must be a list"):
        load_quality_config(custom)


def test_packaged_file_must_still_declare_expected_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator import quality_config

    broken = tmp_path / "broken-default.yaml"
    broken.write_text("error_handling: {}\n", encoding="utf-8")
    monkeypatch.setattr(quality_config, "DEFAULT_QUALITY_CONFIG", broken)

    with pytest.raises(QualityConfigError, match="expected_headers must be a list"):
        load_quality_config()


def test_digest_does_not_declare_packaged_headings_when_the_key_is_omitted(tmp_path: Path) -> None:
    omitted = tmp_path / "omitted.yaml"
    omitted.write_text("error_handling: {mentioned: {points: 9}}\n", encoding="utf-8")
    empty = tmp_path / "empty.yaml"
    empty.write_text("expected_headers: []\nerror_handling: {mentioned: {points: 9}}\n", encoding="utf-8")
    bare = tmp_path / "bare.yaml"
    bare.write_text("{}\n", encoding="utf-8")

    assert _digest(omitted) == quality_config_digest({"error_handling": {"mentioned": {"points": 9}}})
    assert _digest(omitted) != _digest(empty)
    assert _digest(bare) == quality_config_digest({})
    assert _digest(bare) != _digest(None)


# Longer than Python's 4300-digit int-to-str limit once written in decimal, and past the structure limit
# on integers, so the loader refuses it before the settings are validated.
_HUGE_HEX = "0x" + "f" * 4000


def test_integer_settings_accept_the_largest_allowed_value(tmp_path: Path) -> None:
    config = load_quality_config(_write_config(tmp_path, "efficiency:\n  token_budget:\n    max_tokens: 1000000000\n"))

    assert config["efficiency"]["token_budget"]["max_tokens"] == 10**9


PACKAGED_TOKEN_BUDGET = {
    "points": 15,
    "message": "Large skill",
    "suggestion": (
        "Per agentskills.io, SKILL.md should be concise (~500 lines) — large skill bodies increase "
        "token cost after invocation; long or unfocused top-level descriptions can degrade agent routing accuracy. "
        "Keep required sections concise; move detailed examples, reference material, "
        "and supporting docs to the references/ directory"
    ),
    "max_tokens": 5000,
}


def test_packaged_token_budget_matches_former_hard_coded_values() -> None:
    token_budget = load_quality_config()["efficiency"]["token_budget"]

    assert token_budget == PACKAGED_TOKEN_BUDGET
    assert type(token_budget["points"]) is int


def test_custom_file_with_only_a_token_limit_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("efficiency:\n  token_budget:\n    max_tokens: 8000\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["efficiency"]["token_budget"] == {**PACKAGED_TOKEN_BUDGET, "max_tokens": 8000}
    assert config["expected_headers"] == packaged["expected_headers"]
    assert config["error_handling"] == packaged["error_handling"]


def test_custom_file_without_efficiency_keeps_the_packaged_token_budget(tmp_path: Path) -> None:
    assert load_quality_config(_write_config(tmp_path, ""))["efficiency"]["token_budget"] == PACKAGED_TOKEN_BUDGET


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("efficiency: []\n", r"efficiency must be a mapping"),
        ("efficiency:\n", r"efficiency must be a mapping"),
        ("efficiency:\n  repetition: {}\n", r"unknown key\(s\) in efficiency: repetition"),
        ("efficiency:\n  token_budget: 8000\n", r"efficiency\.token_budget must be a mapping"),
        (
            "efficiency:\n  token_budget:\n    max_token: 8000\n",
            r"unknown key\(s\) in efficiency\.token_budget: max_token "
            r"\(allowed: max_tokens, message, points, suggestion\)",
        ),
        (
            "efficiency:\n  token_budget:\n    max_tokens: 0\n",
            r"efficiency\.token_budget\.max_tokens must be a positive",
        ),
        (
            "efficiency:\n  token_budget:\n    max_tokens: -1\n",
            r"efficiency\.token_budget\.max_tokens must be a positive",
        ),
        (
            "efficiency:\n  token_budget:\n    max_tokens: 5000.0\n",
            r"efficiency\.token_budget\.max_tokens must be a positive",
        ),
        (
            "efficiency:\n  token_budget:\n    max_tokens: true\n",
            r"efficiency\.token_budget\.max_tokens must be a positive",
        ),
        (
            'efficiency:\n  token_budget:\n    max_tokens: "8000"\n',
            r"efficiency\.token_budget\.max_tokens must be a positive",
        ),
        ("efficiency:\n  token_budget:\n    max_tokens:\n", r"efficiency\.token_budget\.max_tokens must be a positive"),
        (
            "efficiency:\n  token_budget:\n    max_tokens: 1000000001\n",
            r"\.max_tokens must be a positive integer no greater than 1000000000",
        ),
        (
            f"efficiency:\n  token_budget:\n    max_tokens: {_HUGE_HEX}\n",
            r"invalid YAML: .*integer size exceeds 14000 bits",
        ),
        ("efficiency:\n  token_budget:\n    points: -1\n", r"efficiency\.token_budget\.points must be a non-negative"),
        ('efficiency:\n  token_budget:\n    message: ""\n', r"efficiency\.token_budget\.message must be a non-empty"),
    ],
)
def test_quality_config_rejects_invalid_efficiency(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, body)

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(config_path)


def test_packaged_file_must_declare_every_token_budget_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator import quality_config

    incomplete = tmp_path / "incomplete-default.yaml"
    incomplete.write_text(
        quality_config.DEFAULT_QUALITY_CONFIG.read_text(encoding="utf-8").replace("    max_tokens: 5000\n", ""),
        encoding="utf-8",
    )
    monkeypatch.setattr(quality_config, "DEFAULT_QUALITY_CONFIG", incomplete)

    with pytest.raises(QualityConfigError, match=r"efficiency\.token_budget is missing key\(s\): max_tokens"):
        load_quality_config()


def test_custom_digest_declares_only_the_efficiency_keys_the_file_sets(tmp_path: Path) -> None:
    def write(name: str, body: str) -> Path:
        path = tmp_path / name
        path.write_text(body, encoding="utf-8")
        return path

    limit_only = write("limit-only.yaml", "efficiency: {token_budget: {max_tokens: 8000}}\n")
    other_limit = write("other-limit.yaml", "efficiency: {token_budget: {max_tokens: 9000}}\n")
    empty_rule = write("empty-rule.yaml", "efficiency: {token_budget: {}}\n")
    both_sections = write(
        "both.yaml", "efficiency: {token_budget: {max_tokens: 8000}}\nerror_handling: {lib: {points: 0}}\n"
    )

    assert _digest(limit_only) == quality_config_digest({"efficiency": {"token_budget": {"max_tokens": 8000}}})
    assert _digest(other_limit) != _digest(limit_only)
    assert _digest(empty_rule) == quality_config_digest({})
    assert _digest(both_sections) == quality_config_digest(
        {"efficiency": {"token_budget": {"max_tokens": 8000}}, "error_handling": {"lib": {"points": 0}}}
    )


PACKAGED_LINE_REPETITION = {
    "points": 10,
    "message": "High line repetition detected",
    "suggestion": "Remove duplicate instructions or use references",
    "min_unique_ratio": 0.7,
}


def test_packaged_line_repetition_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["efficiency"]["line_repetition"]

    assert rule == PACKAGED_LINE_REPETITION
    assert type(rule["points"]) is int


def test_custom_file_with_only_a_unique_ratio_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("efficiency:\n  line_repetition:\n    min_unique_ratio: 0.5\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["efficiency"] == {
        **packaged["efficiency"],
        "line_repetition": {**PACKAGED_LINE_REPETITION, "min_unique_ratio": 0.5},
    }
    assert {key: value for key, value in config.items() if key != "efficiency"} == {
        key: value for key, value in packaged.items() if key != "efficiency"
    }


@pytest.mark.parametrize("ratio", ["1", "1.0", "0.5", "0.001"])
def test_unique_ratio_accepts_numbers_above_zero_up_to_one(tmp_path: Path, ratio: str) -> None:
    config = load_quality_config(
        _write_config(tmp_path, f"efficiency:\n  line_repetition:\n    min_unique_ratio: {ratio}\n")
    )

    assert config["efficiency"]["line_repetition"]["min_unique_ratio"] == float(ratio)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("efficiency:\n  line_repetition: 0.7\n", r"efficiency\.line_repetition must be a mapping"),
        (
            "efficiency:\n  line_repetition:\n    ratio: 0.7\n",
            r"unknown key\(s\) in efficiency\.line_repetition: ratio "
            r"\(allowed: message, min_unique_ratio, points, suggestion\)",
        ),
        ("efficiency:\n  line_repetition:\n    points: -5\n", r"\.points must be a non-negative"),
        *(
            (
                f"efficiency:\n  line_repetition:\n    min_unique_ratio: {value}\n",
                r"efficiency\.line_repetition\.min_unique_ratio must be a number above 0 and at most 1",
            )
            for value in ("0", "0.0", "-0.5", "1.01", "2", "true", '"0.7"', ".nan", ".inf", "")
        ),
    ],
)
def test_quality_config_rejects_invalid_line_repetition(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(_write_config(tmp_path, body))


PACKAGED_LIST_FORMAT = {
    "points": 5,
    "message": "Instructions not in list format",
    "suggestion": "Use bullet points or numbered steps for clarity",
    "headings": [
        "## Instructions",
        "## Usage",
        "## Инструкции",
        "## Использование",
        "## 使用说明",
        "## 使用說明",
        "## 用法",
        "## 使用方法",
    ],
}


def test_packaged_list_format_matches_former_hard_coded_values() -> None:
    efficiency = load_quality_config()["efficiency"]

    assert efficiency["list_format"] == PACKAGED_LIST_FORMAT
    assert type(efficiency["list_format"]["points"]) is int
    # The rule used the packaged action-verb headings before it had its own.
    assert efficiency["list_format"]["headings"] == efficiency["action_verbs"]["headings"]


def test_custom_file_with_only_list_format_headings_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text('efficiency:\n  list_format:\n    headings: ["## Steps"]\n', encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["efficiency"] == {
        **packaged["efficiency"],
        "list_format": {**PACKAGED_LIST_FORMAT, "headings": ["## Steps"]},
    }
    assert {key: value for key, value in config.items() if key != "efficiency"} == {
        key: value for key, value in packaged.items() if key != "efficiency"
    }


def test_custom_action_verb_headings_leave_list_format_on_the_packaged_headings(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text('efficiency:\n  action_verbs:\n    headings: ["## Steps"]\n', encoding="utf-8")

    config = load_quality_config(config_path)

    assert config["efficiency"]["action_verbs"]["headings"] == ["## Steps"]
    assert config["efficiency"]["list_format"] == PACKAGED_LIST_FORMAT


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("efficiency:\n  list_format: 5\n", r"efficiency\.list_format must be a mapping"),
        (
            "efficiency:\n  list_format:\n    markers: ['- ']\n",
            r"unknown key\(s\) in efficiency\.list_format: markers "
            r"\(allowed: headings, message, points, suggestion\)",
        ),
        ("efficiency:\n  list_format:\n    points: -5\n", r"\.points must be a non-negative"),
        (
            "efficiency:\n  list_format:\n    headings: []\n",
            r"efficiency\.list_format\.headings must be a non-empty list",
        ),
        (
            "efficiency:\n  list_format:\n    headings: '## Steps'\n",
            r"efficiency\.list_format\.headings must be a non-empty list",
        ),
        (
            "efficiency:\n  list_format:\n    headings: [Steps]\n",
            r"efficiency\.list_format\.headings\[0\] must be a single ATX Markdown heading",
        ),
        (
            "efficiency:\n  list_format:\n    headings: ['## Steps', '##   Steps']\n",
            r"duplicate entry '## Steps' in efficiency\.list_format\.headings",
        ),
    ],
)
def test_quality_config_rejects_invalid_list_format(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(_write_config(tmp_path, body))


PACKAGED_NESTED_REFERENCES = {
    "points": 10,
    "message": "Deeply nested references",
    "suggestion": "Keep references one level deep from SKILL.md",
}


def test_packaged_nested_references_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["efficiency"]["nested_references"]

    assert rule == PACKAGED_NESTED_REFERENCES
    assert type(rule["points"]) is int


def test_custom_file_with_only_nested_reference_points_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("efficiency:\n  nested_references:\n    points: 4\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["efficiency"] == {
        **packaged["efficiency"],
        "nested_references": {**PACKAGED_NESTED_REFERENCES, "points": 4},
    }
    assert {key: value for key, value in config.items() if key != "efficiency"} == {
        key: value for key, value in packaged.items() if key != "efficiency"
    }


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("efficiency:\n  nested_references: 10\n", r"efficiency\.nested_references must be a mapping"),
        (
            "efficiency:\n  nested_references:\n    depth: 2\n",
            r"unknown key\(s\) in efficiency\.nested_references: depth "
            r"\(allowed: message, points, suggestion\)",
        ),
        ("efficiency:\n  nested_references:\n    points: -5\n", r"\.points must be a non-negative"),
        ('efficiency:\n  nested_references:\n    message: ""\n', r"\.nested_references\.message must be a non-empty"),
    ],
)
def test_quality_config_rejects_invalid_nested_references(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(_write_config(tmp_path, body))


PACKAGED_NON_DOC_REFERENCE = {
    "points": 5,
    "message": "Non-doc file in references/",
    "suggestion": "Code belongs in scripts/, data in assets/. references/ is for .md docs.",
    "suffixes": [".py", ".sh", ".json", ".csv", ".yaml", ".yml", ".toml"],
}


def test_packaged_non_doc_reference_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["efficiency"]["non_doc_reference"]

    assert rule == PACKAGED_NON_DOC_REFERENCE
    assert type(rule["points"]) is int


def test_custom_file_with_only_non_doc_suffixes_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text('efficiency:\n  non_doc_reference:\n    suffixes: [".ipynb"]\n', encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["efficiency"] == {
        **packaged["efficiency"],
        "non_doc_reference": {**PACKAGED_NON_DOC_REFERENCE, "suffixes": [".ipynb"]},
    }
    assert {key: value for key, value in config.items() if key != "efficiency"} == {
        key: value for key, value in packaged.items() if key != "efficiency"
    }


def test_non_doc_suffixes_are_case_sensitive_so_case_variants_are_distinct(tmp_path: Path) -> None:
    config = load_quality_config(
        _write_config(tmp_path, 'efficiency:\n  non_doc_reference:\n    suffixes: [".py", ".PY"]\n')
    )

    assert config["efficiency"]["non_doc_reference"]["suffixes"] == [".py", ".PY"]


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("efficiency:\n  non_doc_reference: 5\n", r"efficiency\.non_doc_reference must be a mapping"),
        (
            "efficiency:\n  non_doc_reference:\n    extensions: ['.py']\n",
            r"unknown key\(s\) in efficiency\.non_doc_reference: extensions "
            r"\(allowed: message, points, suffixes, suggestion\)",
        ),
        ("efficiency:\n  non_doc_reference:\n    points: -5\n", r"\.points must be a non-negative"),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: []\n",
            r"\.non_doc_reference\.suffixes must be a non-empty list",
        ),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: .py\n",
            r"\.non_doc_reference\.suffixes must be a non-empty list",
        ),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: ['.py', ' ']\n",
            r"\.non_doc_reference\.suffixes\[1\] must be a non-blank string",
        ),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: ['.py', 7]\n",
            r"\.non_doc_reference\.suffixes\[1\] must be a non-blank string",
        ),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: ['.py', '.py']\n",
            r"duplicate entry '\.py' in efficiency\.non_doc_reference\.suffixes",
        ),
        *(
            (
                f"efficiency:\n  non_doc_reference:\n    suffixes: ['{suffix}']\n",
                rf"\.non_doc_reference\.suffixes\[0\] '{re.escape(suffix)}' must be one file suffix",
            )
            for suffix in ("py", ".", ".tar.gz", "..py", ".p/y", ".p\\y", ".py ", ". py", ".p\ty")
        ),
        (
            "efficiency:\n  non_doc_reference:\n    suffixes: ['.py', 'sh']\n",
            r"\.non_doc_reference\.suffixes\[1\] 'sh' must be one file suffix",
        ),
    ],
)
def test_quality_config_rejects_invalid_non_doc_reference(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(_write_config(tmp_path, body))


PACKAGED_DESCRIPTION_TOO_SHORT = {
    "points": 20,
    "message": "Description too short (recommend 50-150 chars)",
    "suggestion": "Add more context: what tasks does this skill handle?",
    "min_chars": 20,
}


def test_packaged_description_too_short_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["discoverability"]["description_too_short"]

    assert rule == PACKAGED_DESCRIPTION_TOO_SHORT
    assert type(rule["points"]) is int


PACKAGED_DESCRIPTION_TOO_LONG = {
    "points": 5,
    "message": "Description very long (recommend 50-150 chars)",
    "suggestion": "Keep descriptions concise for progressive disclosure",
    "max_chars": 200,
}


def test_packaged_description_too_long_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["discoverability"]["description_too_long"]

    assert rule == PACKAGED_DESCRIPTION_TOO_LONG
    assert type(rule["points"]) is int


PACKAGED_NAME_TOO_SHORT = {
    "points": 10,
    "message": "Skill name very short",
    "suggestion": "Use descriptive names like 'crypto-utils' not 'crypto'",
    "min_chars": 5,
}


def test_packaged_name_too_short_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["discoverability"]["name_too_short"]

    assert rule == PACKAGED_NAME_TOO_SHORT
    assert type(rule["points"]) is int


def test_custom_file_with_only_a_name_minimum_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability:\n  name_too_short:\n    min_chars: 8\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["discoverability"] == {
        **packaged["discoverability"],
        "name_too_short": {**PACKAGED_NAME_TOO_SHORT, "min_chars": 8},
    }
    assert {key: value for key, value in config.items() if key != "discoverability"} == {
        key: value for key, value in packaged.items() if key != "discoverability"
    }


PACKAGED_NAME_CONVENTION = {
    "points": 10,
    "message": "Skill name not following convention",
    "suggestion": "Use lowercase with hyphens: my-skill-name",
}


def test_packaged_name_convention_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["discoverability"]["name_convention"]

    assert rule == PACKAGED_NAME_CONVENTION
    assert type(rule["points"]) is int


@pytest.mark.parametrize(
    ("settings", "deduction", "message", "suggestion"),
    [
        (
            None,
            5,
            "SKILL.md references README.md (pulls human-facing docs into agent context)",
            "Keep README.md human-facing and unreferenced; move any agent-facing content into SKILL.md or a references/ file",
        ),
        ("points: 8", 8, "SKILL.md references README.md (pulls human-facing docs into agent context)", None),
        ("points: 7, message: Local README link, suggestion: Move the link", 7, "Local README link", "Move the link"),
        ("points: 0", 0, None, None),
    ],
)
def test_readme_link_quality_rule(
    tmp_path: Path, settings: str | None, deduction: int, message: str | None, suggestion: str | None
) -> None:
    (tmp_path / "SKILL.md").write_text(
        "---\nname: example-skill\ndescription: Use when summarizing meeting notes.\n---\n"
        "\n## Examples\n\nSee [the overview](README.md).\n",
        encoding="utf-8",
    )
    config_path = None if settings is None else _write_config(tmp_path, f"correctness: {{readme_link: {{{settings}}}}}")
    validator = QualityScoreValidator(quality_config=config_path)
    baseline = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]

    (tmp_path / "README.md").write_text("# Overview\n", encoding="utf-8")
    scored = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]

    assert baseline["score"] - scored["score"] == deduction
    issues = [issue for issue in scored["issues"] if issue not in baseline["issues"]]
    assert [issue["message"] for issue in issues] == ([] if message is None else [message])
    assert all(issue["severity"] == "warning" for issue in issues)
    if suggestion is not None:
        assert issues[0]["suggestion"] == suggestion


@pytest.mark.parametrize("directory", ["scripts", "references", "assets"])
@pytest.mark.parametrize(
    ("settings", "deduction", "message", "suggestion"),
    [
        (None, 10, "Windows-style paths detected", "Use forward slashes for cross-platform compatibility"),
        ("points: 3", 3, "Windows-style paths detected", "Use forward slashes for cross-platform compatibility"),
        ("points: 7, message: Local path, suggestion: Use slashes", 7, "Local path", "Use slashes"),
        ("points: 0", 0, None, None),
    ],
)
def test_windows_paths_quality_rule(
    tmp_path: Path, directory: str, settings: str | None, deduction: int, message: str | None, suggestion: str | None
) -> None:
    manifest = tmp_path / "SKILL.md"
    content = (
        "---\nname: example-skill\ndescription: Use when summarizing meeting notes.\n---\n"
        "\n## Examples\n\nSee `{path}`.\n"
    )
    config_path = (
        None if settings is None else _write_config(tmp_path, f"correctness: {{windows_paths: {{{settings}}}}}")
    )
    validator = QualityScoreValidator(quality_config=config_path)
    manifest.write_text(content.format(path=f"{directory}/helper"), encoding="utf-8")
    baseline = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]
    manifest.write_text(content.format(path=directory + r"\helper"), encoding="utf-8")
    scored = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]

    assert baseline["score"] - scored["score"] == deduction
    issues = [issue for issue in scored["issues"] if issue not in baseline["issues"]]
    assert [issue["message"] for issue in issues] == ([] if message is None else [message])
    assert all(issue["severity"] == "warning" for issue in issues)
    if suggestion is not None:
        assert issues[0]["suggestion"] == suggestion


@pytest.mark.parametrize(
    ("settings", "line_count", "deduction", "message", "suggestion"),
    [
        (None, 19, 15, "Guide-only skill has very little content (19 lines)", None),
        (None, 20, 0, None, None),
        ("min_lines: 19", 19, 0, None, None),
        ("min_lines: 21", 20, 15, "Guide-only skill has very little content (20 lines)", None),
        ("points: 0", 19, 0, None, None),
        ("points: 7, message: Short guide, suggestion: Add steps", 19, 7, "Short guide (19 lines)", "Add steps"),
    ],
)
def test_guide_length_quality_rule(
    tmp_path: Path, settings: str | None, line_count: int, deduction: int, message: str | None, suggestion: str | None
) -> None:
    content = "---\nname: example-skill\ndescription: Use when summarizing meeting notes.\n---\n"
    content += "\n".join(f"Step {i}: summarize the notes." for i in range(line_count - 4))
    (tmp_path / "SKILL.md").write_text(content + "\n\n", encoding="utf-8")
    config_path = (
        None if settings is None else _write_config(tmp_path, f"correctness: {{guide_length: {{{settings}}}}}")
    )
    result = QualityScoreValidator(quality_config=config_path).validate(tmp_path)
    quality = result.metadata["quality_scores"]
    assert quality["skill_type"] == "guide-only"
    issues = [
        issue
        for issue in quality["dimensions"]["correctness"]["issues"]
        if issue["message"].startswith(("Guide-only skill has very little content", "Short guide"))
    ]
    assert [issue["message"] for issue in issues] == ([] if message is None else [message])
    if issues:
        assert issues[0]["deduction"] == deduction
        assert issues[0]["severity"] == "warning"
        assert issues[0]["suggestion"] == (
            suggestion or "Guide skills should have detailed instructions since they have no code"
        )


_RUN_SCRIPT = ("Instructions don't mention 'run_script'", "Add explicit run_script() call examples")
_LIB_PYPROJECT = ("Lib-based skill missing pyproject.toml", "Add pyproject.toml with package metadata and dependencies")


def _write_typed_skill(skill: Path, rule: str, call: str | None) -> None:
    """Write a script skill whose instructions name ``call``, or a lib skill; ``None`` leaves out pyproject.toml."""
    skill.mkdir(exist_ok=True)
    module = skill / ("scripts" if rule == "run_script" else "probe")
    module.mkdir(exist_ok=True)
    (module / ("run.py" if rule == "run_script" else "__init__.py")).write_text("", encoding="utf-8")
    if rule == "lib_pyproject" and call is not None:
        (skill / "pyproject.toml").write_text("[project]\nname = 'probe'\n", encoding="utf-8")
    else:
        (skill / "pyproject.toml").unlink(missing_ok=True)
    (skill / "SKILL.md").write_text(
        "---\nname: example-skill\ndescription: Use when summarizing meeting notes.\n---\n"
        f"\n## Examples\n\nCall `{call}` on the file.\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("rule", "settings", "passing", "failing", "deduction", "message", "suggestion", "finding_id"),
    [
        # The ids were recorded from the hard-coded rules before they moved into the config.
        ("run_script", None, "run_script", "RUN_SCRIPT", 10, *_RUN_SCRIPT, "SEF-6d68dab37ccc357a6814"),
        ("run_script", "points: 4", "run_script", "start", 4, *_RUN_SCRIPT, "SEF-6d68dab37ccc357a6814"),
        ("run_script", "points: 7, message: No runner call, suggestion: Show it", "run_script", "start", 7,
         "No runner call", "Show it", None),
        ("run_script", "markers: [invoke_tool, exec_script]", "exec_script", "run_script", 10, *_RUN_SCRIPT, None),
        ("run_script", "points: 0", "run_script", "start", 0, None, None, None),
        ("lib_pyproject", None, "", None, 10, *_LIB_PYPROJECT, "SEF-acb9dbc6aa010ff9e441"),
        ("lib_pyproject", "points: 3, message: No metadata, suggestion: Add it", "", None, 3, "No metadata", "Add it",
         None),
        ("lib_pyproject", "points: 0", "", None, 0, None, None, None),
    ],
)  # fmt: skip
def test_run_script_and_lib_pyproject_quality_rules(
    tmp_path: Path,
    rule: str,
    settings: str | None,
    passing: str,
    failing: str | None,
    deduction: int,
    message: str | None,
    suggestion: str | None,
    finding_id: str | None,
) -> None:
    config_path = None if settings is None else _write_config(tmp_path, f"correctness: {{{rule}: {{{settings}}}}}")
    validator = QualityScoreValidator(min_score=0, quality_config=config_path)
    skill = tmp_path / "example-skill"
    _write_typed_skill(skill, rule, passing)
    baseline = validator.validate(skill).metadata["quality_scores"]["dimensions"]["correctness"]

    _write_typed_skill(skill, rule, failing)
    result = validator.validate(skill)
    scored = result.metadata["quality_scores"]["dimensions"]["correctness"]

    assert baseline["score"] - scored["score"] == deduction
    issues = [issue for issue in scored["issues"] if issue not in baseline["issues"]]
    assert issues == ([] if message is None else [
        {"severity": "warning", "message": message, "suggestion": suggestion, "deduction": deduction}
    ])  # fmt: skip
    if finding_id is not None:
        assert [finding.finding_id for finding in result.findings if finding.message == message] == [finding_id]


@pytest.mark.parametrize(
    ("field_name", "rule_name", "default_suggestion"),
    [
        ("author", "metadata_author", "Add 'author' under metadata: — Author name or team (under metadata:)"),
        (
            "tags",
            "metadata_tags",
            "Add 'tags' under metadata: — Categorization tags (under metadata:, list of 1-5 items)",
        ),
    ],
)
@pytest.mark.parametrize("meta_state", ["missing", "null"])
@pytest.mark.parametrize(
    ("settings", "deduction", "message", "suggestion"),
    [
        (None, 5, None, None),
        ("points: 2", 2, None, None),
        ("points: 8, message: Missing field, suggestion: Add it", 8, "Missing field", "Add it"),
        ("points: 0", 0, None, None),
    ],
)
def test_metadata_field_quality_rules(
    tmp_path: Path,
    field_name: str,
    rule_name: str,
    default_suggestion: str,
    meta_state: str,
    settings: str | None,
    deduction: int,
    message: str | None,
    suggestion: str | None,
) -> None:
    manifest = tmp_path / "SKILL.md"
    body = "\n".join(f"Step {i}: summarize the notes." for i in range(16))
    content = (
        "---\nname: example-skill\ndescription: Use when summarizing meeting notes.\n{meta}---\n"
        f"\n## Examples\n\n{body}\n"
    )
    config_path = None if settings is None else _write_config(tmp_path, f"correctness: {{{rule_name}: {{{settings}}}}}")
    validator = QualityScoreValidator(quality_config=config_path)
    present_value = "example-team" if field_name == "author" else "[notes]"
    manifest.write_text(content.format(meta=f"metadata:\n  {field_name}: {present_value}\n"), encoding="utf-8")
    baseline = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]
    absent_meta = "" if meta_state == "missing" else f"metadata:\n  {field_name}: null\n"
    manifest.write_text(content.format(meta=absent_meta), encoding="utf-8")
    scored = validator.validate(tmp_path).metadata["quality_scores"]["dimensions"]["correctness"]

    assert baseline["score"] - scored["score"] == deduction
    issues = [issue for issue in scored["issues"] if issue not in baseline["issues"]]
    expected_message = message or f"SKILL_SPEC recommended field missing: 'metadata.{field_name}'"
    assert [issue["message"] for issue in issues] == ([] if deduction == 0 else [expected_message])
    assert all(issue["severity"] == "warning" for issue in issues)
    if issues:
        assert issues[0]["suggestion"] == (suggestion or default_suggestion)


def test_custom_file_with_only_name_convention_points_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability:\n  name_convention:\n    points: 4\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["discoverability"] == {
        **packaged["discoverability"],
        "name_convention": {**PACKAGED_NAME_CONVENTION, "points": 4},
    }
    assert {key: value for key, value in config.items() if key != "discoverability"} == {
        key: value for key, value in packaged.items() if key != "discoverability"
    }


def test_custom_file_with_only_a_description_maximum_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability:\n  description_too_long:\n    max_chars: 300\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["discoverability"] == {
        **packaged["discoverability"],
        "description_too_short": PACKAGED_DESCRIPTION_TOO_SHORT,
        "description_too_long": {**PACKAGED_DESCRIPTION_TOO_LONG, "max_chars": 300},
    }
    assert {key: value for key, value in config.items() if key != "discoverability"} == {
        key: value for key, value in packaged.items() if key != "discoverability"
    }


def test_custom_file_with_only_a_description_minimum_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability:\n  description_too_short:\n    min_chars: 40\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["discoverability"] == {
        **packaged["discoverability"],
        "description_too_short": {**PACKAGED_DESCRIPTION_TOO_SHORT, "min_chars": 40},
        "description_too_long": PACKAGED_DESCRIPTION_TOO_LONG,
    }
    assert {key: value for key, value in config.items() if key != "discoverability"} == {
        key: value for key, value in packaged.items() if key != "discoverability"
    }


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("discoverability: []\n", r"discoverability must be a mapping"),
        ("discoverability:\n  vague_terms: {}\n", r"unknown key\(s\) in discoverability: vague_terms"),
        ("discoverability:\n  description_too_long: 200\n", r"discoverability\.description_too_long must be a mapping"),
        (
            "discoverability:\n  description_too_long:\n    max_char: 300\n",
            r"unknown key\(s\) in discoverability\.description_too_long: max_char "
            r"\(allowed: max_chars, message, points, suggestion\)",
        ),
        ("discoverability:\n  description_too_long:\n    max_chars: 0\n", r"\.max_chars must be a positive integer"),
        (
            "discoverability:\n  description_too_long:\n    max_chars: 200.5\n",
            r"\.max_chars must be a positive integer",
        ),
        ("discoverability:\n  description_too_long:\n    max_chars: true\n", r"\.max_chars must be a positive integer"),
        (
            f"discoverability:\n  description_too_long:\n    max_chars: {_HUGE_HEX}\n",
            r"invalid YAML: .*integer size exceeds 14000 bits",
        ),
        ("discoverability:\n  description_too_long:\n    points: -5\n", r"\.points must be a non-negative"),
        ("discoverability:\n  name_too_short: 5\n", r"discoverability\.name_too_short must be a mapping"),
        (
            "discoverability:\n  name_too_short:\n    min_char: 5\n",
            r"unknown key\(s\) in discoverability\.name_too_short: min_char "
            r"\(allowed: message, min_chars, points, suggestion\)",
        ),
        ("discoverability:\n  name_too_short:\n    min_chars: 0\n", r"\.min_chars must be a positive integer"),
        ("discoverability:\n  name_too_short:\n    min_chars: 5.5\n", r"\.min_chars must be a positive integer"),
        ("discoverability:\n  name_too_short:\n    min_chars: true\n", r"\.min_chars must be a positive integer"),
        ("discoverability:\n  name_too_short:\n    points: -5\n", r"\.points must be a non-negative"),
        ("discoverability:\n  name_convention: 10\n", r"discoverability\.name_convention must be a mapping"),
        (
            "discoverability:\n  name_convention:\n    pattern: '^[a-z]+'\n",
            r"unknown key\(s\) in discoverability\.name_convention: pattern "
            r"\(allowed: message, points, suggestion\)",
        ),
        ("discoverability:\n  name_convention:\n    points: -5\n", r"\.points must be a non-negative"),
        (
            "discoverability:\n  description_too_short: 20\n",
            r"discoverability\.description_too_short must be a mapping",
        ),
        (
            "discoverability:\n  description_too_short:\n    min_char: 30\n",
            r"unknown key\(s\) in discoverability\.description_too_short: min_char "
            r"\(allowed: message, min_chars, points, suggestion\)",
        ),
        ("discoverability:\n  description_too_short:\n    min_chars: 0\n", r"\.min_chars must be a positive integer"),
        (
            "discoverability:\n  description_too_short:\n    min_chars: 20.5\n",
            r"\.min_chars must be a positive integer",
        ),
        (
            "discoverability:\n  description_too_short:\n    min_chars: true\n",
            r"\.min_chars must be a positive integer",
        ),
        (
            f"discoverability:\n  description_too_short:\n    min_chars: {_HUGE_HEX}\n",
            r"invalid YAML: .*integer size exceeds 14000 bits",
        ),
        ("discoverability:\n  description_too_short:\n    points: -5\n", r"\.points must be a non-negative"),
    ],
)
def test_quality_config_rejects_invalid_discoverability(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, body)

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(config_path)


def test_custom_digest_declares_only_the_discoverability_keys_the_file_sets(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability: {description_too_short: {min_chars: 40}}\n", encoding="utf-8")

    assert _digest(config_path) == quality_config_digest(
        {"discoverability": {"description_too_short": {"min_chars": 40}}}
    )

    config_path.write_text("discoverability: {description_too_long: {max_chars: 300}}\n", encoding="utf-8")

    assert _digest(config_path) == quality_config_digest(
        {"discoverability": {"description_too_long": {"max_chars": 300}}}
    )


@pytest.mark.parametrize(
    ("settings", "deduction", "message", "suggestion"),
    [
        (None, 15, "Invalid name format", "Use only lowercase letters, numbers, and hyphens"),
        ("points: 2.5", 2.5, "Invalid name format", "Use only lowercase letters, numbers, and hyphens"),
        ("message: Bad name, suggestion: Rename it", 15, "Bad name", "Rename it"),
        ("points: 0", 0, None, None),
    ],
)
def test_frontmatter_name_format_rule(
    tmp_path: Path, settings: str | None, deduction: float, message: str | None, suggestion: str | None
) -> None:
    config = None if settings is None else _write_config(tmp_path, f"correctness: {{name_format: {{{settings}}}}}")
    validator = QualityScoreValidator(min_score=0, quality_config=config)
    manifest = tmp_path / "SKILL.md"
    content = "---\nname: {name}\ndescription: Use when summarizing meeting notes.\n---\n"
    manifest.write_text(content.format(name="meeting-notes-2"), encoding="utf-8")
    baseline = validator.validate(tmp_path)
    manifest.write_text(content.format(name="Meeting_Notes"), encoding="utf-8")
    result = validator.validate(tmp_path)

    before = baseline.metadata["quality_scores"]["dimensions"]
    after = result.metadata["quality_scores"]["dimensions"]
    assert before["correctness"]["score"] - after["correctness"]["score"] == deduction
    assert before["discoverability"] == after["discoverability"]
    assert baseline.passed
    assert result.passed is (deduction == 0)
    errors = [finding for finding in result.findings if finding.severity == "high"]
    assert [finding.message for finding in errors] == (
        [f"{message}: 'Meeting_Notes' (lowercase/numbers/hyphens only)"] if message else []
    )
    if errors:
        assert errors[0].suggestion == suggestion


def test_disabled_name_format_keeps_reserved_name_check(tmp_path: Path) -> None:
    config = _write_config(tmp_path, "correctness: {name_format: {points: 0}}")
    (tmp_path / "SKILL.md").write_text("---\nname: Claude-helper\n---\n", encoding="utf-8")
    result = QualityScoreValidator(min_score=0, quality_config=config).validate(tmp_path)
    assert not result.passed
    assert [f.message for f in result.findings if f.severity == "high"] == ["Name contains reserved word: claude"]


PACKAGED_RESERVED_NAME = {
    "points": 15,
    "message": "Name contains reserved word",
    "suggestion": "Remove reserved words from skill name",
    "terms": ["anthropic", "claude"],
}


def test_packaged_reserved_name_matches_former_hard_coded_values() -> None:
    rule = load_quality_config()["correctness"]["reserved_name"]

    assert rule == PACKAGED_RESERVED_NAME
    assert type(rule["points"]) is int


def test_custom_file_with_only_reserved_terms_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("correctness:\n  reserved_name:\n    terms: [acme]\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["correctness"]["reserved_name"] == {**PACKAGED_RESERVED_NAME, "terms": ["acme"]}
    assert {key: value for key, value in config.items() if key != "correctness"} == {
        key: value for key, value in packaged.items() if key != "correctness"
    }


def test_reserved_terms_are_stored_without_surrounding_whitespace(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, 'correctness:\n  reserved_name:\n    terms: [" Acme ", claude-code]\n')

    assert load_quality_config(config_path)["correctness"]["reserved_name"]["terms"] == ["Acme", "claude-code"]
    assert _digest(config_path) == quality_config_digest(
        {"expected_headers": [], "correctness": {"reserved_name": {"terms": ["Acme", "claude-code"]}}}
    )


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("correctness: []\n", r"correctness must be a mapping"),
        ("correctness:\n  name_formats: {}\n", r"unknown key\(s\) in correctness: name_formats"),
        ("correctness:\n  name_format: {points: -1}\n", r"correctness\.name_format\.points must be a non-negative"),
        ("correctness:\n  name_format: {pattern: abc}\n", r"unknown key\(s\) in correctness\.name_format: pattern"),
        ("correctness:\n  reserved_name: [acme]\n", r"correctness\.reserved_name must be a mapping"),
        (
            "correctness:\n  reserved_name:\n    words: [acme]\n",
            r"unknown key\(s\) in correctness\.reserved_name: words \(allowed: message, points, suggestion, terms\)",
        ),
        (
            "correctness:\n  reserved_name:\n    terms: []\n",
            r"correctness\.reserved_name\.terms must be a non-empty list",
        ),
        (
            "correctness:\n  reserved_name:\n    terms: acme\n",
            r"correctness\.reserved_name\.terms must be a non-empty list",
        ),
        (
            'correctness:\n  reserved_name:\n    terms: [" "]\n',
            r"correctness\.reserved_name\.terms\[0\] must be a non-blank",
        ),
        (
            "correctness:\n  reserved_name:\n    terms: [Acme, acme]\n",
            r"duplicate entry 'acme' in correctness\.reserved_name\.terms",
        ),
        (
            "correctness:\n  reserved_name:\n    points: -1\n",
            r"correctness\.reserved_name\.points must be a non-negative",
        ),
        (
            "correctness: {windows_paths: {points: -1}}\n",
            r"correctness\.windows_paths\.points must be a non-negative",
        ),
        (
            "correctness: {competing_output_formats: {formats: [JSON]}}\n",
            r"unknown key\(s\) in correctness\.competing_output_formats: formats",
        ),
        (
            "correctness: {windows_paths: {pattern: abc}}\n",
            r"unknown key\(s\) in correctness\.windows_paths: pattern",
        ),
        (
            "correctness: {guide_length: {min_lines: 0}}\n",
            r"correctness\.guide_length\.min_lines must be a positive integer",
        ),
        (
            "correctness: {guide_length: {min_lines: 2.5}}\n",
            r"correctness\.guide_length\.min_lines must be a positive integer",
        ),
        (
            "correctness: {guide_length: {min_lines: true}}\n",
            r"correctness\.guide_length\.min_lines must be a positive integer",
        ),
        (
            "correctness: {metadata_author: {points: -1}}\n",
            r"correctness\.metadata_author\.points must be a non-negative",
        ),
        (
            "correctness: {metadata_author: {field: author}}\n",
            r"unknown key\(s\) in correctness\.metadata_author: field",
        ),
        (
            "correctness: {metadata_tags: {points: -1}}\n",
            r"correctness\.metadata_tags\.points must be a non-negative",
        ),
        (
            "correctness: {metadata_tags: {field: tags}}\n",
            r"unknown key\(s\) in correctness\.metadata_tags: field",
        ),
        (
            "correctness: {readme_link: {points: -1}}\n",
            r"correctness\.readme_link\.points must be a non-negative",
        ),
        (
            "correctness: {run_script: {markers: [' ']}}\n",
            r"correctness\.run_script\.markers\[0\] must be a non-blank string",
        ),
        (
            "correctness: {lib_pyproject: {points: -1}}\n",
            r"correctness\.lib_pyproject\.points must be a non-negative",
        ),
        (
            "correctness: {lib_pyproject: {markers: [pyproject.toml]}}\n",
            r"unknown key\(s\) in correctness\.lib_pyproject: markers",
        ),
        (
            'correctness:\n  reserved_name:\n    terms: [claude, "claude "]\n',
            r"duplicate entry 'claude' in correctness\.reserved_name\.terms",
        ),
        (
            'correctness:\n  reserved_name:\n    terms: [claude, " Claude"]\n',
            r"duplicate entry 'Claude' in correctness\.reserved_name\.terms",
        ),
        (
            'correctness:\n  reserved_name:\n    terms: ["Claude Code"]\n',
            r"correctness\.reserved_name\.terms\[0\] 'Claude Code' can never match a skill name",
        ),
        (
            "correctness:\n  reserved_name:\n    terms: [acme, claude_code]\n",
            r"correctness\.reserved_name\.terms\[1\] 'claude_code' can never match a skill name",
        ),
        ("correctness:\n  reserved_name:\n    terms: [-acme]\n", r"terms\[0\] '-acme' can never match a skill name"),
        ("correctness:\n  reserved_name:\n    terms: [acme--corp]\n", r"'acme--corp' can never match a skill name"),
    ],
)
def test_quality_config_rejects_invalid_correctness(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, body)

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(config_path)


def test_custom_digest_declares_only_the_correctness_keys_the_file_sets(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("correctness: {reserved_name: {terms: [acme]}}\n", encoding="utf-8")

    assert _digest(config_path) == quality_config_digest({"correctness": {"reserved_name": {"terms": ["acme"]}}})


# ---------------------------------------------------------------------------
# Word-list rules that were hard-coded English before (issue #865)
# ---------------------------------------------------------------------------

FORMER_HARD_CODED_WORD_LISTS = {
    ("discoverability", "trigger_words"): (10, ["use", "when", "for", "helps", "allows"]),
    ("discoverability", "vague_words"): (15, ["something", "things", "stuff", "various", "general"]),
    ("discoverability", "person_phrases"): (15, ["i can", "i will", "you can", "you should", "your", "my", "we can"]),
    ("discoverability", "broad_description"): (
        5,
        ["data", "files", "documents", "project", "manage", "handle", "process"],
    ),
    ("efficiency", "action_verbs"): (
        15,
        ["use", "call", "run", "execute", "pass", "set", "add", "mark", "update", "keep"],
    ),
    ("efficiency", "buzzwords"): (5, ["utilize", "facilitate", "leverage", "paradigm", "synergy"]),
    ("correctness", "resource_docs"): (10, ["template", "asset", "design", "style", "css", "html", "resource"]),
    ("correctness", "lib_resource_docs"): (5, ["template", "asset", "design", "style", "css", "html", "resource"]),
}


@pytest.mark.parametrize(("section", "rule"), sorted(FORMER_HARD_CODED_WORD_LISTS))
def test_packaged_word_lists_start_with_the_former_hard_coded_english_terms(section: str, rule: str) -> None:
    points, english_terms = FORMER_HARD_CODED_WORD_LISTS[(section, rule)]
    packaged = load_quality_config()[section][rule]  # type: ignore[literal-required]

    assert packaged["points"] == points
    assert type(packaged["points"]) is int
    assert packaged["terms"][: len(english_terms)] == english_terms


def test_packaged_broad_description_and_purpose_heading_match_former_hard_coded_values() -> None:
    discoverability = load_quality_config()["discoverability"]

    assert discoverability["broad_description"]["negatives"][:5] == [
        "not for",
        "do not use",
        "instead use",
        "except when",
        "not when",
    ]
    assert discoverability["broad_description"]["longer_than"] == 100
    assert discoverability["purpose_heading"]["points"] == 5
    assert discoverability["purpose_heading"]["message"] == "No '## Purpose' section"
    assert discoverability["purpose_heading"]["headings"][0] == "## Purpose"


def test_packaged_lists_also_cover_russian_and_chinese() -> None:
    config = load_quality_config()

    trigger_terms = config["discoverability"]["trigger_words"]["terms"]
    error_terms = config["error_handling"]["mentioned"]["terms"]
    vague_terms = config["discoverability"]["vague_words"]["terms"]
    assert {"используй", "когда", "для", "помогает", "使用", "用于", "当需要", "帮助"} <= set(trigger_terms)
    assert {"ошибка", "не удалось", "сбой", "错误", "异常", "失败", "验证"} <= set(error_terms)
    assert {"что-то", "разное", "一些", "各种"} <= set(vague_terms)
    accepted = {heading for rule in config["expected_headers"] for heading in (rule["heading"], *rule["alternatives"])}
    assert {
        "## Требования",
        "## 前提条件",
        "## Ограничения",
        "## 限制",
        "## Устранение неполадок",
        "## 故障排除",
    } <= accepted
    assert {"## Назначение", "## 目的"} <= set(config["discoverability"]["purpose_heading"]["headings"])


def test_packaged_config_round_trips_through_the_loader_with_every_rule_key(tmp_path: Path) -> None:
    """Dumping the loaded packaged config and loading it as a custom file gives the same rules."""
    import yaml

    packaged = load_quality_config()
    config_path = tmp_path / "quality.yaml"
    config_path.write_text(yaml.safe_dump(dict(packaged), allow_unicode=True, sort_keys=False), encoding="utf-8")

    assert load_quality_config(config_path) == packaged
    assert _digest(config_path) == quality_config_digest(packaged)
    assert set(packaged["discoverability"]) == {
        "description_too_short",
        "description_too_long",
        "trigger_words",
        "vague_words",
        "person_phrases",
        "broad_description",
        "purpose_heading",
        "name_too_short",
        "name_convention",
    }
    assert set(packaged["efficiency"]) == {
        "token_budget",
        "line_repetition",
        "action_verbs",
        "list_format",
        "buzzwords",
        "reference_names",
        "nested_references",
        "non_doc_reference",
    }
    assert set(packaged["correctness"]) == {
        "name_format",
        "reserved_name",
        "readme_link",
        "windows_paths",
        "competing_output_formats",
        "resource_docs",
        "lib_resource_docs",
        "examples",
        "script_docs",
        "run_script",
        "lib_pyproject",
        "api_docs",
        "guide_length",
        "metadata_author",
        "metadata_tags",
    }


def test_custom_file_replaces_one_word_list_and_keeps_every_other_packaged_value(tmp_path: Path) -> None:
    config_path = tmp_path / "quality.yaml"
    config_path.write_text("discoverability:\n  trigger_words:\n    terms: [whenever, sobald]\n", encoding="utf-8")
    packaged = load_quality_config()

    config = load_quality_config(config_path)

    assert config["discoverability"]["trigger_words"] == {
        **packaged["discoverability"]["trigger_words"],
        "terms": ["whenever", "sobald"],
    }
    assert {key: value for key, value in config["discoverability"].items() if key != "trigger_words"} == {
        key: value for key, value in packaged["discoverability"].items() if key != "trigger_words"
    }
    assert {key: value for key, value in config.items() if key != "discoverability"} == {
        key: value for key, value in packaged.items() if key != "discoverability"
    }
    assert _digest(config_path) == quality_config_digest(
        {"discoverability": {"trigger_words": {"terms": ["whenever", "sobald"]}}}
    )


@pytest.mark.parametrize(
    ("section", "rule", "setting"),
    [
        ("efficiency", "action_verbs", "terms"),
        ("error_handling", "mentioned", "terms"),
        ("discoverability", "broad_description", "negatives"),
    ],
)
def test_regex_word_lists_accept_distinct_spellings(tmp_path: Path, section: str, rule: str, setting: str) -> None:
    config = _write_config(tmp_path, f"{section}:\n  {rule}:\n    {setting}: [schließe, schliesse]\n")

    assert load_quality_config(config)[section][rule][setting] == ["schließe", "schliesse"]


@pytest.mark.parametrize("terms", ["Schließe, SCHLIEẞE", "ISLE, \u0131sle", "Évite, E\u0301vite"])
def test_regex_word_lists_reject_equivalent_spellings(tmp_path: Path, terms: str) -> None:
    config = _write_config(tmp_path, f"efficiency:\n  action_verbs:\n    terms: [{terms}]\n")

    with pytest.raises(QualityConfigError, match=r"duplicate entry .* in efficiency\.action_verbs\.terms"):
        load_quality_config(config)


@pytest.mark.parametrize("terms", ["schließe, schliesse", "Résumé, Re\u0301sume\u0301"])
def test_reference_name_terms_reject_casefolded_canonical_duplicates(tmp_path: Path, terms: str) -> None:
    config = _write_config(tmp_path, f"efficiency:\n  reference_names:\n    terms: [{terms}]\n")

    with pytest.raises(QualityConfigError, match=r"duplicate entry .* in efficiency\.reference_names\.terms"):
        load_quality_config(config)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("discoverability:\n  trigger_words:\n    terms: []\n", r"trigger_words\.terms must be a non-empty list"),
        (
            "discoverability:\n  vague_words:\n    terms: [Stuff, stuff]\n",
            r"duplicate entry 'stuff' in discoverability\.vague_words\.terms",
        ),
        (
            "discoverability:\n  broad_description:\n    longer_than: 0\n",
            r"broad_description\.longer_than must be a positive integer",
        ),
        (
            "discoverability:\n  broad_description:\n    generic: [data]\n",
            r"unknown key\(s\) in discoverability\.broad_description: generic "
            r"\(allowed: longer_than, message, negatives, points, suggestion, terms\)",
        ),
        (
            "discoverability:\n  purpose_heading:\n    headings: [Purpose]\n",
            r"purpose_heading\.headings\[0\] must be a single ATX Markdown heading",
        ),
        (
            'discoverability:\n  purpose_heading:\n    headings: ["## Purpose", "## Purpose  "]\n',
            r"duplicate entry '## Purpose' in discoverability\.purpose_heading\.headings",
        ),
        (
            'efficiency:\n  action_verbs:\n    headings: ["## Étapes", "## E\u0301tapes"]\n',
            r"duplicate entry .* in efficiency\.action_verbs\.headings",
        ),
        (
            'efficiency:\n  action_verbs:\n    headings: ["## Steps\\r## Elsewhere"]\n',
            r"action_verbs\.headings\[0\] must be a single ATX Markdown heading",
        ),
        (
            'efficiency:\n  action_verbs:\n    headings: ["## ###"]\n',
            r"action_verbs\.headings\[0\] must be a single ATX Markdown heading",
        ),
        (
            'efficiency:\n  action_verbs:\n    headings: ["## Steps\\0"]\n',
            r"action_verbs\.headings\[0\] must be a single ATX Markdown heading",
        ),
        ("efficiency:\n  action_verbs:\n    words: [run]\n", r"unknown key\(s\) in efficiency\.action_verbs: words"),
        ('correctness:\n  resource_docs:\n    terms: [""]\n', r"resource_docs\.terms\[0\] must be a non-blank string"),
    ],
)
def test_quality_config_rejects_invalid_word_list_rules(tmp_path: Path, body: str, match: str) -> None:
    config_path = _write_config(tmp_path, body)

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
        load_quality_config(config_path)
