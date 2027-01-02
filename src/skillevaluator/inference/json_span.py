"""Shared JSON span scanning and strict decode hooks for LLM replies.

Both the public inference client and the Tier 3 judge recover JSON that a model
wrapped in prose. They share one span scanner and one set of decode hooks so
the two paths accept and refuse the same replies. ``parse_single_json_reply``
applies the stricter rule of the Tier 3 dimension and insights judges.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from typing import Any, Final

from skillevaluator.utils.structured_data import reject_duplicate_object_pairs

# Bracket depth beyond which a span is not decoded. Verdicts are shallow, and
# the cap keeps the decoder well away from the recursion limit.
MAX_JSON_NESTING = 128

JSON_CONTAINER_START = re.compile(r"[{\[]")

# The value ``iter_json_spans`` yields for a span that does not decode.
UNDECODED: Final = object()


def balanced_json_container_end(text: str, start: int) -> int | None:
    """Return the exclusive end of the string-aware ``{...}``/``[...]`` span at *start*.

    ``None`` means *start* is not a container opener, or the span never closes,
    closes with a mismatched bracket, or nests deeper than ``MAX_JSON_NESTING``.
    """
    if start >= len(text) or text[start] not in "{[":
        return None
    stack: list[str] = []
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
            if len(stack) > MAX_JSON_NESTING:
                return None
        elif ch in "}]":
            expected = "{" if ch == "}" else "["
            if not stack or stack[-1] != expected:
                return None
            stack.pop()
            if not stack:
                return index + 1
    return None


def json_nesting_within_limit(text: str) -> bool:
    """Bound structural nesting of *text* without recursively parsing it.

    Checked before decoding a whole reply, because the decoder's own depth
    limit depends on the Python version and the thread's C stack size.
    """
    depth = 0
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character in "{[":
            depth += 1
            if depth > MAX_JSON_NESTING:
                return False
        elif character in "}]" and depth:
            depth -= 1
    return True


def reject_nonstandard_json_constant(_value: str) -> None:
    """``parse_constant`` hook that refuses ``NaN`` and ``Infinity``."""
    raise ValueError("Non-standard JSON constant")


def parse_finite_json_float(value: str) -> float:
    """``parse_float`` hook that refuses numbers overflowing to infinity."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("JSON number overflowed to a non-finite value")
    return parsed


STRICT_JSON_DECODE_HOOKS: dict[str, Any] = {
    "object_pairs_hook": reject_duplicate_object_pairs,
    "parse_constant": reject_nonstandard_json_constant,
    "parse_float": parse_finite_json_float,
}


def iter_json_spans(text: str) -> Iterator[tuple[int, int | None, Any]]:
    """Yield ``(start, end, value)`` for each top-level ``{...}`` or ``[...]`` span in *text*.

    Each ``{`` or ``[`` starts a string-aware balanced span that is decoded as a
    whole with the strict hooks and then skipped, so nothing nested inside a
    span is yielded on its own. *value* is ``UNDECODED`` when the span does not
    decode. A span that never closes, closes with a mismatched bracket or nests
    too deeply is yielded last, with *end* ``None``, because its extent is
    unknown. Spans never overlap, so the work stays linear in the length of
    *text*.
    """
    cursor = 0
    while (match := JSON_CONTAINER_START.search(text, cursor)) is not None:
        start = match.start()
        end = balanced_json_container_end(text, start)
        if end is None:
            yield start, None, UNDECODED
            return
        try:
            value = json.loads(text[start:end], **STRICT_JSON_DECODE_HOOKS)
        except (RecursionError, ValueError):
            value = UNDECODED
        yield start, end, value
        cursor = end


def parse_single_json_reply(reply: str) -> Any:
    """Parse a judge reply: JSON, optionally inside one fence around the whole reply.

    Without structured output a model can put a line of prose before the
    answer. That reply is accepted only when a scan of the whole original reply
    reaches its end and finds exactly one answer: an object, or a non-empty
    list of objects such as the dimensions list. Lists of plain values such as
    a ``[1]`` citation are not answers. The reply is rejected as ambiguous when
    it holds a second answer, inside or outside a fence, when a bracket never
    closes, and when a bracketed span that is not itself an answer holds a
    ``{``, as in ``[Final answer: {...}]`` or ``["final", {...}]``, because an
    answer may be hidden in it. That includes a bracket around the only
    answer, such as ``[Assessment: {...}]``. Raises the ``ValueError`` from
    decoding the reply as a whole.
    """
    content = reply.strip().lstrip("\ufeff")
    if content.startswith("```") and content.endswith("```") and "\n" in content:
        opening, body = content.split("\n", 1)
        if re.fullmatch(r"[\w.+-]*", opening[3:].strip()):
            content = body[:-3].strip()
    try:
        if not json_nesting_within_limit(content):
            raise ValueError(f"JSON nests deeper than {MAX_JSON_NESTING} levels")
        return json.loads(content, **STRICT_JSON_DECODE_HOOKS)
    except ValueError:
        answers = _reply_answers(reply)
        if answers is None or len(answers) != 1:
            raise
        return answers[0]


def _reply_answers(reply: str) -> list[Any] | None:
    """Return the answers in *reply*, or ``None`` when a span may hide one.

    A span that is not itself an answer, whether or not it decodes, may hide
    one when it holds a ``{``.
    """
    answers: list[Any] = []
    for start, end, value in iter_json_spans(reply):
        if end is None:
            return None
        if isinstance(value, dict) or (
            isinstance(value, list) and value and all(isinstance(item, dict) for item in value)
        ):
            answers.append(value)
        elif reply.find("{", start + 1, end - 1) != -1:
            # The scan skips the whole span, so an object inside it is never
            # counted. "[1]" and "[see note]" are harmless; "[Final answer:
            # {...}]" and '["final", {...}]' are not.
            return None
    return answers
