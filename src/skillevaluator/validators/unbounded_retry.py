# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find instructions that repeat an action without a stated bound.

The check is lexical and conservative. A sentence is reported only when it holds a repeat
action (``retry``) and an unbounded term (``until success``), no negation governs the pair,
the clause of the action does not open with the subject of a description (``Most clients
retry forever``), and neither that sentence nor the next one in the same paragraph or list
item states a bound. It reads prose only: frontmatter, headings, code and quoted text are
never reported.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from typing import NamedTuple
from unicodedata import normalize

from skillevaluator.utils.redaction import redact_printable_text
from skillevaluator.validators.markdown import TABLE_CELL_BORDER, markdown_prose

# Quoted text is an example or something to say, not an instruction. The pairs are straight
# double quotes, curly double quotes (U+201C, U+201D, with U+201E as a low opening quote),
# guillemets (U+00AB, U+00BB), corner brackets (U+300C to U+300F), curly single quotes
# (U+2018, U+2019) and straight single quotes. A single quote opens only after a non-word
# character, so the apostrophe in "don't" or "users'" opens nothing, and an apostrophe inside
# a single-quoted span does not close it. A single-quoted span is short: the length limit
# also keeps a text full of unpaired apostrophes from being rescanned from each of them.
_QUOTED_RE = re.compile(
    r'"[^"]*"'
    r"|\u201c[^\u201c\u201d]*\u201d"
    r"|\u201e[^\u201e\u201c\u201d]*[\u201c\u201d]"
    r"|\u00ab[^\u00ab\u00bb]*\u00bb"
    r"|\u300c[^\u300c\u300d]*\u300d"
    r"|\u300e[^\u300e\u300f]*\u300f"
    r"|(?<!\w)\u2018(?:[^\u2018\u2019]|\u2019(?=\w))*\u2019(?!\w)"
    r"|(?<!\w)'(?=\S)(?:[^']|'(?=\w)){0,200}'(?!\w)"
)
_CURLY_APOSTROPHE = "\u2019"
_NOT_LINE_BREAK_RE = re.compile(r"[^\n]")
_NOT_SPACE_RE = re.compile(r"\S")
_WORD_CHAR_RE = re.compile(r"\w")
# Where a sentence may end: Latin punctuation before whitespace, the CJK full stop, exclamation
# mark or question mark (U+3002, U+FF01, U+FF1F), a table cell border, or a pipe, which
# separates cells in a table that was read without its structure. Closing quotes and
# brackets after the punctuation stay with the sentence. A run of Latin punctuation is tried
# from its first character only: starting again inside a run that is not followed by
# whitespace cannot match either, and would read the rest of the run once per character.
_SENTENCE_END_RE = re.compile(
    r"(?<![.!?])[.!?]+[\"'\u201d\u2019)\]]*(?=\s)|[\u3002\uff01\uff1f]+[\u300d\u300f\u201d\u2019\uff09]*|[|\x1f]"
)
# A full stop after one of these does not end a sentence. The longest is three characters.
_ABBREVIATION_RE = re.compile(r"(?<![^\W\d_])(?:e\.g|i\.e|eg|ie|vs|cf)$", re.IGNORECASE)
_MAX_ABBREVIATION_CHARS = 3
# A semicolon (also U+FF1B), an em dash (U+2014) or a spaced hyphen or en dash (U+2013) starts
# a new statement: no negation reaches across it, and an action on one side is not paired with
# an unbounded term on the other.
_STATEMENT_BREAK_RE = re.compile(r"[;\uff1b\u2014]|\s[-\u2013]+\s")
# A comma (also U+FF0C) starts a new clause. Only a negation that opens its own clause reaches across it.
_CLAUSE_BREAK_RE = re.compile(rf"{_STATEMENT_BREAK_RE.pattern}|[,\uff0c]")
# These marks can open a new clause or aside after a trailing term.
_FOLLOWING_ACTION_BREAK_RE = re.compile(r"[,(:\[\uff0c\uff08\uff1a\uff3b]")
# A clause that opens with one of these words has a subject of its own, so it describes what
# something does instead of telling the agent what to do: "Most HTTP clients retry forever by
# default", "The event loop runs forever". The words are English articles, demonstratives,
# possessives and quantifiers, "they" and "there". For this reading a colon (also U+FF1A)
# starts a new clause too, so "The fix is simple: retry until success" stays an instruction.
# A word before a closing bracket is the marker of a lettered step, as in "a) Retry until
# success" or "(a) Retry until success", not a subject.
_SUBJECT_RE = re.compile(
    r"(?:the|an?|this|that|these|those|its|their|our|most|many|some|several|all|they|there)(?![\w)\]])",
    re.IGNORECASE,
)
_SUBJECT_CLAUSE_BREAK_RE = re.compile(rf"{_CLAUSE_BREAK_RE.pattern}|[:\uff1a]")
# A word of obligation between that subject and the action makes the clause an instruction
# again: "The agent must retry until success", "The next step is to retry until success".
_OBLIGATION_RE = re.compile(
    r"(?<!\w)(?:must|should|shall|(?:needs?|ha(?:s|ve)|is|are|required|expected)\s+to)(?!\w)", re.IGNORECASE
)
# A finding quotes the first instruction, cut to this many characters. Its message names at
# most ``_MAX_LISTED_LINES`` of the lines that hold an instruction and its metadata lists at
# most ``_MAX_OCCURRENCES`` of them, so a file full of instructions cannot inflate a report.
_EXCERPT_CHARS = 80
_MAX_LISTED_LINES = 10
_MAX_OCCURRENCES = 100
# An action is paired with an unbounded term that follows it within this many characters.
_MAX_ACTION_TO_TERM_CHARS = 200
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
    section: int


def _blank(match: re.Match[str]) -> str:
    """Replace matched text with spaces, keeping its line breaks so offsets and lines stay put."""
    return _NOT_LINE_BREAK_RE.sub(" ", match.group())


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split paragraph text into sentence spans.

    Latin punctuation ends a sentence only before whitespace, and not when a lowercase
    letter follows or an abbreviation such as ``e.g.`` precedes it. A line break alone
    never ends a sentence, so wrapped text stays whole. A table cell with no text keeps a
    span of its own, so the cell after it is not read as the one that follows the cell
    before it. Only a border from the table itself makes such a cell: a pipe written in a
    cell separates text, and nothing before it is no cell.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    # Whether the text since ``start`` is a whole cell, not what is left of one after a sentence.
    whole_cell = False
    for match in _SENTENCE_END_RE.finditer(text):
        end = match.end()
        marker = match.group()[0]
        if marker in ".!?":
            following = _NOT_SPACE_RE.search(text, end)
            if following is None or following.group().islower():
                continue
            if _ABBREVIATION_RE.search(text, max(start, match.start() - _MAX_ABBREVIATION_CHARS), match.start()):
                continue
        # A table separator delimits a cell without becoming prose in either cell.
        border = marker == TABLE_CELL_BORDER
        span_end = match.start() if border or marker == "|" else end
        if _NOT_SPACE_RE.search(text, start, span_end) or (border and whole_cell):
            spans.append((start, span_end))
        start = end
        whole_cell = border
    if _NOT_SPACE_RE.search(text, start):
        spans.append((start, len(text)))
    return spans


class _Negations:
    """Where the negations of one sentence are, and which instructions they govern.

    A negation governs an instruction from directly before its unbounded term (``retry,
    but not forever``), from between a leading term and its action (``无限期地不要重试``), or
    from before the instruction in the same statement. From there it reaches across a
    comma only when it opens its own clause: ``Never retry forever, loop indefinitely``
    negates both instructions, while the ``not`` of ``If the call does not succeed, retry
    until it works`` stays in the condition. A negation that holds the term is the term
    used in another sense: ``永远不`` (never) holds ``永远`` (forever).
    """

    def __init__(self, sentence: str, pattern: re.Pattern[str]) -> None:
        self._sentence = sentence
        self._statement_starts = [match.end() for match in _STATEMENT_BREAK_RE.finditer(sentence)]
        self._clause_starts = [match.end() for match in _CLAUSE_BREAK_RE.finditer(sentence)]
        spans = [match.span() for match in pattern.finditer(sentence)]
        self._starts = [start for start, _end in spans]
        self._ends = [end for _start, end in spans]
        # For each negation, the offset of the first text after it, filled in on first use.
        self._text_after: list[int | None] = [None] * len(spans)
        # Ends of the negations with no word between the start of their clause and themselves.
        # The first word of a clause is looked up once, however many negations the clause holds.
        self._opening_ends: list[int] = []
        clause, first_word = -1, 0
        for start, end in spans:
            index = bisect_right(self._clause_starts, start)
            if index != clause:
                clause = index
                clause_start = self._clause_starts[index - 1] if index else 0
                clause_end = self._clause_starts[index] if index < len(self._clause_starts) else len(sentence)
                word = _WORD_CHAR_RE.search(sentence, clause_start, clause_end)
                first_word = clause_end if word is None else word.start()
            if first_word >= start:
                self._opening_ends.append(end)

    @staticmethod
    def _last_at_or_before(positions: list[int], position: int) -> int:
        """Return the last of the sorted positions that is not after ``position``, or 0."""
        index = bisect_right(positions, position)
        return positions[index - 1] if index else 0

    def govern(self, action_start: int, term_start: int, term_end: int) -> bool:
        """Return whether a negation governs the instruction made of this action and term."""
        if not self._ends:
            return False
        # Holding the term.
        index = bisect_right(self._starts, term_start)
        if index and self._ends[index - 1] >= term_end:
            return True
        # Directly before the term: nothing but spaces lies between the two. The spaces after
        # a negation are read once, however many terms follow it.
        index = bisect_right(self._ends, term_start)
        if index:
            text_after = self._text_after[index - 1]
            if text_after is None:
                text = _NOT_SPACE_RE.search(self._sentence, self._ends[index - 1])
                text_after = self._text_after[index - 1] = len(self._sentence) if text is None else text.start()
            if text_after >= term_start:
                return True
        # Between a leading term and its action.
        index = bisect_left(self._starts, term_end)
        if index < len(self._starts) and self._ends[index] <= action_start:
            return True
        start = min(action_start, term_start)
        index = bisect_right(self._ends, start)
        if not index:
            return False
        # Before the instruction in its own clause.
        if self._starts[index - 1] >= self._last_at_or_before(self._clause_starts, start):
            return True
        # Opening an earlier clause of the same statement.
        opening = self._last_at_or_before(self._opening_ends, start)
        return bool(opening) and opening > self._last_at_or_before(self._statement_starts, start)


class _Subjects:
    """Which actions of one sentence stand in a clause that describes what something does."""

    def __init__(self, sentence: str) -> None:
        self._sentence = sentence
        self._clause_starts = [match.end() for match in _SUBJECT_CLAUSE_BREAK_RE.finditer(sentence)]
        self._obligation_starts = [match.start() for match in _OBLIGATION_RE.finditer(sentence)]
        # For each clause asked about, the span of its opening subject word, if it opens with one.
        self._subjects: dict[int, tuple[int, int] | None] = {}

    def describe(self, action_start: int, term_start: int, term_end: int) -> bool:
        """Return whether the clause of this action opens with a subject and states no obligation.

        The first word of the clause is not a subject when it is the first word of the
        unbounded term itself, as in ``an unlimited number of times``.
        """
        clause = bisect_right(self._clause_starts, action_start)
        if clause not in self._subjects:
            clause_start = self._clause_starts[clause - 1] if clause else 0
            clause_end = self._clause_starts[clause] if clause < len(self._clause_starts) else len(self._sentence)
            word = _WORD_CHAR_RE.search(self._sentence, clause_start, clause_end)
            subject = _SUBJECT_RE.match(self._sentence, word.start()) if word else None
            self._subjects[clause] = subject.span() if subject else None
        subject = self._subjects[clause]
        if subject is None or subject[1] > action_start or term_start <= subject[0] < term_end:
            return False
        obligations = self._obligation_starts
        return bisect_left(obligations, subject[1]) == bisect_left(obligations, action_start)


def _closest_action(sentence: str, starts: list[int], ends: list[int], term: re.Match[str]) -> int | None:
    """Return the start of the action that an unbounded term belongs to, if it has one.

    That is the closest action of the same statement: the last one before the term, at
    most ``_MAX_ACTION_TO_TERM_CHARS`` away, or the first one after it when the two are
    next to each other. An action further away on either side cannot qualify when the
    closest one does not.
    """
    best: tuple[int, int] | None = None
    index = bisect_right(starts, term.start())
    if index:
        gap = max(0, term.start() - ends[index - 1])
        if gap <= _MAX_ACTION_TO_TERM_CHARS and not _STATEMENT_BREAK_RE.search(
            sentence, ends[index - 1], max(ends[index - 1], term.start())
        ):
            best = (gap, starts[index - 1])
    index = bisect_left(starts, term.end())
    if index < len(starts):
        gap = starts[index] - term.end()
        # A short gap with no space is a few characters of an unspaced script, not a word.
        adjacent = _WORD_CHAR_RE.search(sentence, term.end(), starts[index]) is None or (
            gap <= _MAX_UNSPACED_GAP_CHARS and not any(map(str.isspace, sentence[term.end() : starts[index]]))
        )
        if (
            adjacent
            and (best is None or gap < best[0])
            and (best is None or not _FOLLOWING_ACTION_BREAK_RE.search(sentence, term.end(), starts[index]))
            and not _STATEMENT_BREAK_RE.search(sentence, term.end(), starts[index])
        ):
            best = (gap, starts[index])
    return None if best is None else best[1]


def _unbounded_spans(sentence: str, patterns: UnboundedRetryPatterns) -> Iterator[tuple[int, int]]:
    """Yield the span for each qualifying action, once even if it has several terms."""
    actions = [match.span() for match in patterns.actions.finditer(sentence)]
    if not actions:
        return
    starts = [start for start, _end in actions]
    ends = [end for _start, end in actions]
    negations: _Negations | None = None
    subjects: _Subjects | None = None
    found_actions: set[int] = set()
    for term in patterns.terms.finditer(sentence):
        action_start = _closest_action(sentence, starts, ends, term)
        if action_start is None or action_start in found_actions:
            continue
        if negations is None:
            negations = _Negations(sentence, patterns.negations)
        if negations.govern(action_start, term.start(), term.end()):
            continue
        if subjects is None:
            subjects = _Subjects(sentence)
        if not subjects.describe(action_start, term.start(), term.end()):
            action_end = ends[bisect_left(starts, action_start)]
            found_actions.add(action_start)
            yield min(action_start, term.start()), max(action_end, term.end())


def _states_bound(sentence: str, patterns: UnboundedRetryPatterns) -> bool:
    """Return whether the sentence names a bound outside its unbounded terms.

    The terms are blanked first, so the ``limit`` in ``without limit`` is not read as a bound.
    """
    return patterns.bounds.search(patterns.terms.sub(_blank, sentence)) is not None


def find_unbounded_retries(content: str, patterns: UnboundedRetryPatterns) -> list[UnboundedRetry]:
    """Return the unbounded repeat instructions in a ``SKILL.md`` document, in document order."""
    sentences: list[_Sentence] = []
    paragraphs: list[tuple[str, int]] = []
    for paragraph, prose in enumerate(markdown_prose(content)):
        # Canonical forms compare equal, and both apostrophes spell the same contraction.
        text = normalize("NFC", prose.text)
        # Quote marks in separate table cells cannot enclose another cell's prose.
        text = TABLE_CELL_BORDER.join(_QUOTED_RE.sub(_blank, cell) for cell in text.split(TABLE_CELL_BORDER))
        text = text.replace(_CURLY_APOSTROPHE, "'")
        paragraphs.append((text, prose.line))
        sentences.extend(
            _Sentence(text[start:end], paragraph, start, prose.list_items, prose.section)
            for start, end in _sentence_spans(text)
        )

    found: list[UnboundedRetry] = []
    line_breaks: tuple[int, list[int]] | None = None
    # Whether each sentence states a bound, worked out once: a sentence is asked about both as
    # the one that holds an instruction and as the one that follows an instruction.
    bounds: dict[int, bool] = {}

    def states_bound(index: int) -> bool:
        if index not in bounds:
            bounds[index] = _states_bound(sentences[index].text, patterns)
        return bounds[index]

    for index, sentence in enumerate(sentences):
        spans = list(_unbounded_spans(sentence.text, patterns))
        if not spans or states_bound(index):
            continue
        following = sentences[index + 1] if index + 1 < len(sentences) else None
        if (
            following is not None
            and following.section == sentence.section
            and (
                following.paragraph == sentence.paragraph
                or (sentence.list_items and sentence.list_items[-1] in following.list_items)
            )
            and states_bound(index + 1)
        ):
            continue
        text, first_line = paragraphs[sentence.paragraph]
        if line_breaks is None or line_breaks[0] != sentence.paragraph:
            line_breaks = (sentence.paragraph, [match.start() for match in re.finditer("\n", text)])
        for start, end in spans:
            line = first_line + bisect_left(line_breaks[1], sentence.offset + start)
            found.append(UnboundedRetry(line, " ".join(sentence.text[start:end].split())))
    return found


def unbounded_retry_lines(found: list[UnboundedRetry]) -> list[int]:
    """Return the lines a finding lists: each line that holds an instruction, once, in document order.

    At most the first ``_MAX_OCCURRENCES`` lines are returned.
    """
    return sorted({instruction.line for instruction in found})[:_MAX_OCCURRENCES]


def describe_unbounded_retries(found: list[UnboundedRetry]) -> str:
    """Describe the instructions for a finding message.

    The first one is quoted on one line, with terminal controls removed and credentials
    masked. Its line is the finding's ``line_number``, not part of the text, so the text
    and the ``finding_id`` made from it stay the same when the lines of the file move.
    Instructions on several lines add a count and the lines in the form the PII check uses
    for a value it finds more than once, ``— 3 occurrences (lines 12, 15, 22)``, which
    ``Finding`` leaves out of the id when the finding's metadata lists those occurrences.
    The count is the number of lines the finding lists. When more lines hold an
    instruction, the text ends with ``; the first 100 of 250)``.
    """
    excerpt = redact_printable_text(found[0].text, max_len=_EXCERPT_CHARS, max_input_chars=_EXCERPT_CHARS * 4)
    description = f'"{excerpt}"'
    lines = unbounded_retry_lines(found)
    if len(lines) > 1:
        shown = ", ".join(str(line) for line in lines[:_MAX_LISTED_LINES])
        if len(lines) > _MAX_LISTED_LINES:
            shown += ", \u2026"
        every_line = len({instruction.line for instruction in found})
        if every_line > len(lines):
            shown += f"; the first {len(lines)} of {every_line}"
        description += f" \u2014 {len(lines)} occurrences (lines {shown})"
    return description
