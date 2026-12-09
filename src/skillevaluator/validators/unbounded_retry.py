# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find instructions that repeat an action without a stated bound.

The check is lexical and conservative. A sentence is reported only when it holds a repeat
action (``retry``) and an unbounded term (``until success``), no negation governs the pair,
and neither that sentence nor the next one in the same paragraph or list item states a bound.
It reads prose only: frontmatter, headings, code and quoted text are never reported.
"""

from __future__ import annotations

import re
from typing import NamedTuple
from unicodedata import normalize

from skillevaluator.validators.markdown import markdown_prose

# Quoted text is an example or something to say, not an instruction. The pairs are straight
# double quotes, curly double quotes (U+201C, U+201D, with U+201E as a low opening quote),
# guillemets (U+00AB, U+00BB), corner brackets (U+300C to U+300F), curly single quotes
# (U+2018, U+2019) and straight single quotes. A single quote opens only after a non-word
# character, so the apostrophe in "don't" or "users'" opens nothing, and an apostrophe inside
# a single-quoted span does not close it.
_QUOTED_RE = re.compile(
    r'"[^"]*"'
    r"|\u201c[^\u201c\u201d]*\u201d"
    r"|\u201e[^\u201e\u201c\u201d]*[\u201c\u201d]"
    r"|\u00ab[^\u00ab\u00bb]*\u00bb"
    r"|\u300c[^\u300c\u300d]*\u300d"
    r"|\u300e[^\u300e\u300f]*\u300f"
    r"|(?<!\w)\u2018(?:[^\u2018\u2019]|\u2019(?=\w))*\u2019(?!\w)"
    r"|(?<!\w)'(?=\S)(?:[^']|'(?=\w))*'(?!\w)"
)
_CURLY_APOSTROPHE = "\u2019"
_NOT_LINE_BREAK_RE = re.compile(r"[^\n]")
# Where a sentence may end: Latin punctuation before whitespace, the CJK full stop, exclamation
# mark or question mark (U+3002, U+FF01, U+FF1F), or a table cell border. Closing quotes and
# brackets after the punctuation stay with the sentence.
_SENTENCE_END_RE = re.compile(
    r"[.!?]+[\"'\u201d\u2019)\]]*(?=\s)|[\u3002\uff01\uff1f]+[\u300d\u300f\u201d\u2019\uff09]*|\|"
)
# A full stop after one of these does not end a sentence.
_ABBREVIATION_RE = re.compile(r"(?<![^\W\d_])(?:e\.g|i\.e|eg|ie|vs|cf)$", re.IGNORECASE)
# A semicolon (also U+FF1B), an em dash (U+2014) or a spaced hyphen or en dash (U+2013) starts
# a new statement: no negation reaches across it, and an action on one side is not paired with
# an unbounded term on the other.
_STATEMENT_BREAK_RE = re.compile(r"[;\uff1b\u2014]|\s[-\u2013]+\s")
# A comma (also U+FF0C) starts a new clause. Only a negation that opens its own clause reaches across it.
_CLAUSE_BREAK_RE = re.compile(r"[,\uff0c]")
_ANY_BREAK_RE = re.compile(rf"{_STATEMENT_BREAK_RE.pattern}|{_CLAUSE_BREAK_RE.pattern}")
_WORD_CHAR_RE = re.compile(r"\w")
# An unbounded term may come before its action only when they are next to each other, as in
# "indefinitely retry" or "无限期地重试": nothing but punctuation, or a few characters with no
# space, lies between them.
_MAX_UNSPACED_GAP_CHARS = 4


class UnboundedRetryPatterns(NamedTuple):
    """The four word lists of the rule, each compiled into one case-insensitive pattern."""

    actions: re.Pattern[str]
    terms: re.Pattern[str]
    bounds: re.Pattern[str]
    negations: re.Pattern[str]


class UnboundedRetry(NamedTuple):
    """One unbounded instruction: the line it starts on and its text from the action to the term."""

    line: int
    text: str


class _Sentence(NamedTuple):
    text: str
    paragraph: int
    offset: int
    list_items: tuple[int, ...]


def _blank(match: re.Match[str]) -> str:
    """Replace matched text with spaces, keeping its line breaks so offsets and lines stay put."""
    return _NOT_LINE_BREAK_RE.sub(" ", match.group())


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split paragraph text into sentence spans.

    Latin punctuation ends a sentence only before whitespace, and not when a lowercase
    letter follows or an abbreviation such as ``e.g.`` precedes it. A line break alone
    never ends a sentence, so wrapped text stays whole.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        if match.group()[0] in ".!?" and (
            text[end:].lstrip()[:1].islower() or _ABBREVIATION_RE.search(text, start, match.start())
        ):
            continue
        spans.append((start, end))
        start = end
    spans.append((start, len(text)))
    return [(begin, end) for begin, end in spans if text[begin:end].strip()]


def _opens_clause(sentence: str, position: int) -> bool:
    """Return whether no word lies between the last comma, semicolon or dash and the position."""
    clause_start = max((match.end() for match in _ANY_BREAK_RE.finditer(sentence, 0, position)), default=0)
    return _WORD_CHAR_RE.search(sentence, clause_start, position) is None


def _is_negated(sentence: str, action_start: int, term: tuple[int, int], negations: list[tuple[int, int]]) -> bool:
    """Return whether a negation governs the instruction made of an action and an unbounded term.

    A negation governs it from directly before the term (``retry, but not forever``), from
    between a leading term and its action (``永远不要重试``), or from before the instruction in
    the same statement. From there it reaches across a comma only when it opens its own
    clause: ``Never retry forever, loop indefinitely`` negates both instructions, while the
    ``not`` of ``If the call does not succeed, retry until it works`` stays in the condition.
    """
    start = min(action_start, term[0])
    for negation_start, negation_end in negations:
        if negation_end <= term[0] and not sentence[negation_end : term[0]].strip():
            return True
        if term[1] <= negation_start and negation_end <= action_start:
            return True
        if negation_end > start or _STATEMENT_BREAK_RE.search(sentence, negation_end, start):
            continue
        if not _CLAUSE_BREAK_RE.search(sentence, negation_end, start) or _opens_clause(sentence, negation_start):
            return True
    return False


def _is_adjacent(gap: str) -> bool:
    """Return whether the text between an unbounded term and the action after it joins them."""
    return not _WORD_CHAR_RE.search(gap) or (len(gap) <= _MAX_UNSPACED_GAP_CHARS and not any(map(str.isspace, gap)))


def _unbounded_span(sentence: str, patterns: UnboundedRetryPatterns) -> tuple[int, int] | None:
    """Return the span from the action to the unbounded term of the first live instruction."""
    actions = [match.span() for match in patterns.actions.finditer(sentence)]
    if not actions:
        return None
    negations = [match.span() for match in patterns.negations.finditer(sentence)]
    for term in patterns.terms.finditer(sentence):
        # Pair the term with the closest action of the same statement, preferring one before it.
        closest: tuple[int, bool, int, int] | None = None
        for action_start, action_end in actions:
            before = action_start <= term.start()
            between = (action_end, term.start()) if before else (term.end(), action_start)
            gap = sentence[between[0] : between[1]]
            if _STATEMENT_BREAK_RE.search(gap) or not (before or _is_adjacent(gap)):
                continue
            candidate = (len(gap), not before, action_start, action_end)
            if closest is None or candidate < closest:
                closest = candidate
        if closest is None:
            continue
        if not _is_negated(sentence, closest[2], term.span(), negations):
            return min(closest[2], term.start()), max(closest[3], term.end())
    return None


def _states_bound(sentence: str, patterns: UnboundedRetryPatterns) -> bool:
    """Return whether the sentence names a bound outside its unbounded terms.

    The terms are blanked first, so the ``limit`` in ``without limit`` is not read as a bound.
    """
    return patterns.bounds.search(patterns.terms.sub(_blank, sentence)) is not None


def find_unbounded_retries(content: str, patterns: UnboundedRetryPatterns) -> list[UnboundedRetry]:
    """Return the unbounded repeat instructions in a ``SKILL.md`` document, in document order."""
    sentences: list[_Sentence] = []
    lines: list[tuple[str, int]] = []
    for paragraph, prose in enumerate(markdown_prose(content)):
        # Canonical forms compare equal, and both apostrophes spell the same contraction.
        text = normalize("NFC", prose.text)
        text = _QUOTED_RE.sub(_blank, text).replace(_CURLY_APOSTROPHE, "'")
        lines.append((text, prose.line))
        sentences.extend(
            _Sentence(text[start:end], paragraph, start, prose.list_items) for start, end in _sentence_spans(text)
        )

    found: list[UnboundedRetry] = []
    for index, sentence in enumerate(sentences):
        span = _unbounded_span(sentence.text, patterns)
        if span is None or _states_bound(sentence.text, patterns):
            continue
        following = sentences[index + 1] if index + 1 < len(sentences) else None
        if (
            following is not None
            and (
                following.paragraph == sentence.paragraph
                or (sentence.list_items and sentence.list_items[-1] in following.list_items)
            )
            and _states_bound(following.text, patterns)
        ):
            continue
        text, first_line = lines[sentence.paragraph]
        line = first_line + text.count("\n", 0, sentence.offset + span[0])
        found.append(UnboundedRetry(line, " ".join(sentence.text[span[0] : span[1]].split())))
    return found
