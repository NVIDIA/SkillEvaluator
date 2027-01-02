"""Tests for the shared bounded JSON span helpers."""

from __future__ import annotations

import json

import pytest

from skillevaluator.inference import client as client_mod
from skillevaluator.inference import json_span
from skillevaluator.tier3.eval_core import llm_judge


def test_tier3_judge_and_inference_client_share_the_helpers() -> None:
    assert llm_judge.balanced_json_container_end is json_span.balanced_json_container_end
    assert llm_judge._json_nesting_within_limit is json_span.json_nesting_within_limit
    assert llm_judge.STRICT_JSON_DECODE_HOOKS is json_span.STRICT_JSON_DECODE_HOOKS
    assert llm_judge._MAX_JSON_NESTING == json_span.MAX_JSON_NESTING
    assert client_mod.iter_json_spans is json_span.iter_json_spans
    assert client_mod.json_nesting_within_limit is json_span.json_nesting_within_limit
    assert client_mod.STRICT_JSON_DECODE_HOOKS is json_span.STRICT_JSON_DECODE_HOOKS


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        pytest.param('x {"a": "}"} y', 2, 12, id="brace-inside-string"),
        pytest.param('[1, {"a": [2]}] tail', 0, 15, id="mixed-containers"),
        pytest.param('{"a": "\\"}"} tail', 0, 12, id="escaped-quote"),
    ],
)
def test_balanced_container_end(text: str, start: int, end: int) -> None:
    assert json_span.balanced_json_container_end(text, start) == end


@pytest.mark.parametrize(
    ("text", "start"),
    [
        pytest.param('{"a": 1', 0, id="never-closes"),
        pytest.param('{"a": [1}', 0, id="mismatched-bracket"),
        pytest.param("plain", 0, id="not-a-container"),
        pytest.param("{}", 2, id="start-past-end"),
        pytest.param("[" * (json_span.MAX_JSON_NESTING + 1) + "]" * (json_span.MAX_JSON_NESTING + 1), 0, id="too-deep"),
    ],
)
def test_balanced_container_end_rejects(text: str, start: int) -> None:
    assert json_span.balanced_json_container_end(text, start) is None


def test_nesting_limit_is_inclusive() -> None:
    limit = json_span.MAX_JSON_NESTING

    assert json_span.json_nesting_within_limit("[" * limit + "]" * limit)
    assert not json_span.json_nesting_within_limit("[" * (limit + 1) + "]" * (limit + 1))
    assert json_span.json_nesting_within_limit('"' + "[" * (limit + 1) + '"')
    assert json_span.json_nesting_within_limit('"\\"' + "[" * (limit + 1) + '"')


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        pytest.param('{"k": 1, "k": 2}', "Duplicate JSON object member", id="duplicate-key"),
        pytest.param("[NaN]", "Non-standard JSON constant", id="nan"),
        pytest.param("Infinity", "Non-standard JSON constant", id="infinity"),
        pytest.param("1e400", "non-finite", id="float-overflow"),
    ],
)
def test_strict_decode_hooks_reject_ambiguous_values(text: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        json.loads(text, **json_span.STRICT_JSON_DECODE_HOOKS)


def test_strict_decode_hooks_match_json_loads_for_ordinary_input() -> None:
    text = '{"verdict": "DUPLICATE", "confidence": 0.9, "tags": [1, -2.5e3, null, true]}'

    assert json.loads(text, **json_span.STRICT_JSON_DECODE_HOOKS) == json.loads(text)


def test_iter_json_spans_skips_each_span_whole_and_stops_at_an_unclosed_one() -> None:
    text = 'a {"k": [1]} [note] [2] {"x": 1 [tail'

    spans = list(json_span.iter_json_spans(text))

    assert spans == [
        (2, 12, {"k": [1]}),
        (13, 19, json_span.UNDECODED),
        (20, 23, [2]),
        (24, None, json_span.UNDECODED),
    ]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        pytest.param('{"a": 1}', {"a": 1}, id="bare"),
        pytest.param('\ufeff```json\n{"a": 1}\n```', {"a": 1}, id="whole-reply-fence"),
        pytest.param('```JSON \r\n{"a": 1}\r\n```', {"a": 1}, id="uppercase-tag-crlf"),
        pytest.param('```json {"a": 1}\n```', {"a": 1}, id="only-answer-on-opening-line"),
        pytest.param('```json {"a": 1}\n{"a": 2}\n```', None, id="answer-on-opening-line"),
        pytest.param('``` [{"a": 1}]\n{"a": 2}\n```', None, id="list-on-opening-line"),
        pytest.param('Answer:\n{"a": 1}', {"a": 1}, id="prose-before"),
        pytest.param('See [1] and [the table]:\n{"a": 1}', {"a": 1}, id="citation-and-note"),
        pytest.param('Dimensions:\n[{"a": 1}, {"b": 2}]', [{"a": 1}, {"b": 2}], id="list-of-objects"),
        pytest.param('[Assessment follows]\n{"a": 1}', {"a": 1}, id="bracketed-heading-before"),
        pytest.param(
            '{"a": "' + "[" * (json_span.MAX_JSON_NESTING + 1) + '"}',
            {"a": "[" * (json_span.MAX_JSON_NESTING + 1)},
            id="brackets-inside-string",
        ),
        pytest.param(
            "[" * json_span.MAX_JSON_NESTING + "]" * json_span.MAX_JSON_NESTING,
            json.loads("[" * json_span.MAX_JSON_NESTING + "]" * json_span.MAX_JSON_NESTING),
            id="at-nesting-limit",
        ),
        # None marks a reply that is rejected as ambiguous.
        pytest.param('Draft: {"a": 1}\nFinal: {"a": 2}', None, id="two-objects"),
        pytest.param('Draft: {"a": 1}\nFinal: [{"a": 2}]', None, id="object-then-list"),
        pytest.param('Draft: {"a": 1}\nNote: [0, 1)\nFinal: {"a": 2}', None, id="unclosed-bracket"),
        pytest.param('Draft: {"a": 1}\n[Final answer: {"a": 2}]', None, id="answer-inside-bracketed-note"),
        pytest.param('Per [see {x}]:\n{"a": 1}', None, id="brace-inside-bracketed-note"),
        pytest.param('```json\n{"a": 1}\n```\nNote [see {x}].', None, id="fence-then-brace-in-note"),
        pytest.param('Draft: {"a": 1}\nFinal: ["x", {"a": 2}]', None, id="answer-inside-mixed-list"),
        pytest.param('Draft: {"a": 1}\nFinal: [[{"a": 2}]]', None, id="answer-inside-nested-list"),
        # Fail closed: a bracket around the only answer could as well hide a second one.
        pytest.param('[Assessment:\n```json\n{"a": 1}\n```\n]', None, id="only-answer-inside-bracketed-prose"),
        pytest.param("No JSON here [1]", None, id="no-answer"),
    ],
)
def test_parse_single_json_reply_accepts_only_one_visible_answer(reply: str, expected: object) -> None:
    if expected is None:
        with pytest.raises(ValueError):
            json_span.parse_single_json_reply(reply)
    else:
        assert json_span.parse_single_json_reply(reply) == expected


@pytest.mark.parametrize("fenced", [False, True], ids=["bare", "fenced"])
@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        pytest.param('{"verdict": "FAIL", "verdict": "PASS"}', "Duplicate JSON object member", id="duplicate-key"),
        pytest.param('{"score": NaN}', "Non-standard JSON constant", id="nan"),
        pytest.param('{"score": Infinity}', "Non-standard JSON constant", id="infinity"),
        pytest.param('{"score": -Infinity}', "Non-standard JSON constant", id="neg-infinity"),
        pytest.param('{"score": 1e400}', "non-finite", id="float-overflow"),
        pytest.param(
            "[" * (json_span.MAX_JSON_NESTING + 1) + "]" * (json_span.MAX_JSON_NESTING + 1),
            "nests deeper than",
            id="nesting-array",
        ),
        pytest.param(
            "[" * (json_span.MAX_JSON_NESTING + 1) + '{"ok": 1}' + "]" * (json_span.MAX_JSON_NESTING + 1),
            "nests deeper than",
            id="nesting-wrapping-object",
        ),
        pytest.param(
            '{"a":' * (json_span.MAX_JSON_NESTING + 1) + "1" + "}" * (json_span.MAX_JSON_NESTING + 1),
            "nests deeper than",
            id="nesting-object",
        ),
    ],
)
def test_parse_single_json_reply_enforces_strict_decode_and_nesting_limit(
    payload: str, reason: str, fenced: bool
) -> None:
    reply = f"```json\n{payload}\n```" if fenced else payload
    with pytest.raises(ValueError, match=reason):
        json_span.parse_single_json_reply(reply)
