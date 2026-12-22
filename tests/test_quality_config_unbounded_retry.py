# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the opt-in unbounded-retry quality rule (issue #1037)."""

import re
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


# The packaged word lists, one "|"-separated string per list.
PACKAGED_LISTS = {
    "actions": (
        "retry|re-try|keep trying|keep retrying|try again|reattempt|rerun|re-run|resend|resubmit|loop|"
        "keep looping|continue|keep going|repeat|keep repeating|poll|keep polling|keep checking|"
        "keep calling|keep running|iterate|повторяй|повторяйте|повтори|повторите|повторять|повторить|"
        "продолжай|продолжайте|продолжать|продолжить|пробуй снова|пробуйте снова|попробуй снова|"
        "попробуйте снова|опрашивай|опрашивайте|опрашивать|重试|重試|重新尝试|重新嘗試|再试|再試|循环|循環|继续|繼續|重复|重複|轮询|輪詢"
    ),
    "terms": (
        "until success|until successful|until it succeeds|until it works|until it is successful|"
        "until it's successful|until you succeed|indefinitely|forever|endlessly|infinitely|ad infinitum|"
        "without limit|without limits|without a limit|without any limit|with no limit|without a timeout|"
        "with no timeout|no matter how many times|no matter how long|as many times as needed|"
        "as many times as necessary|as many times as it takes|as often as needed|as long as it takes|"
        "an unlimited number of times|unlimited retries|unlimited attempts|infinite retries|до успеха|"
        "до успешного выполнения|до успешного завершения|пока не получится|пока не удастся|"
        "пока не сработает|бесконечно|вечно|без ограничений|без ограничения|сколько угодно раз|"
        "сколько потребуется|неограниченное число раз|неограниченное количество раз|直到成功|直至成功|无限|無限|永远|"
        "永遠|无休止|無休止|不限次数|不限次數|不限制|没有上限|沒有上限|没有限制|沒有限制"
    ),
    "bounds": (
        "at most|up to|no more than|not more than|maximum|max|times|attempts|attempt|tries|retries|"
        "timeout|timeouts|time out|times out|timed out|deadline|within|no longer than|budget|limit|"
        "limits|limited to|exceed|exceeds|exceeded|unless|or until|or fails|or it fails|or failure|"
        "or an error|cancel|cancels|cancelled|canceled|interrupt|interrupts|interrupted|stop after|"
        "stop when|stop once|stop if|stop retrying|stop trying|stop polling|give up after|give up when|"
        "give up if|give up once|abort after|abort when|abort if|fail after|exit after|then stop|"
        "then fail|then abort|then give up|then exit|then escalate|then return the error|"
        "then return an error|then report the error|then report the failure|не более|не больше|не дольше|"
        "максимум|тайм-аут|тайм-аута|таймаут|таймаута|попыток|попытки|раз|раза|лимит|лимита|"
        "остановись после|остановитесь после|прекрати после|прекратите после|затем остановись|"
        "затем остановитесь|затем верни ошибку|затем верните ошибку|最多|至多|最大|不超过|不超過|上限|限制|超时|超時|以内|以內|"
        "之内|之內|次后|次後|后停止|後停止|后放弃|後放棄|停止重试|停止重試"
    ),
    "negations": (
        "do not|not|no|never|don't|doesn't|won't|can't|cannot|shouldn't|mustn't|isn't|aren't|avoid|avoids|"
        "avoiding|prevent|prevents|preventing|prevented|causes|causing|"
        "instead of|rather than|refrain from|prohibited|forbidden|can|could|may|might|would|will|"
        "bad example|bad instruction|bad practice|anti-pattern|antipattern|bad:|wrong:|incorrect:|❌|не|"
        "никогда|нельзя|запрещено|запрещается|избегай|избегайте|избегать|избежать|предотврати|предотвратите|"
        "предотвращай|предотвращайте|предотвратить|предотвращать|предотвращает|предотвращают|приводит к|"
        "вызывает|вместо|может|могут|不要|不得|请勿|請勿|切勿|禁止|避免|防止|以免|以防|导致|導致|造成|陷入|永远不|永遠不|"
        "不可|不能|不应|不應|严禁|嚴禁|可能|可以"
    ),
}


def test_packaged_rule_is_off_and_matches_the_expected_defaults() -> None:
    rule = _packaged_rule()

    assert rule == {
        "points": 0,
        "message": "Unbounded retry or loop instruction",
        "suggestion": (
            "State a retry count, a time budget, or an explicit stop condition, "
            "such as 'Retry at most 3 times, then return the error'"
        ),
        **{setting: words.split("|") for setting, words in PACKAGED_LISTS.items()},
    }
    assert type(rule["points"]) is int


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

    with pytest.raises(QualityConfigError, match=rf"^{re.escape(str(tmp_path))}.*{match}"):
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
