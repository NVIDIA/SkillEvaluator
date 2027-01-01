# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find two exclusive output-format instructions that no single response can follow.

The check is lexical, English only and conservative. It reports two neighbouring sentences of
one paragraph or list item when each is a whole, unconditional instruction for the response
(``Return only JSON.``) and they name different formats. Any other word in such a sentence,
such as a condition, a file or an audience, means it is not reported. Frontmatter, headings,
tables, code, block quotes and quoted text are not read.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from skillevaluator.validators.markdown import TABLE_CELL_BORDER, markdown_prose
from skillevaluator.validators.unbounded_retry import _NOT_SPACE_RE, _QUOTED_RE, _blank, _sentence_spans

_FORMATS = {
    "json": "JSON",
    "xml": "XML",
    "yaml": "YAML",
    "yml": "YAML",
    "markdown": "Markdown",
    "csv": "CSV",
    "html": "HTML",
    "toml": "TOML",
}
_ONLY = r"(?:only|solely|exclusively|nothing but)"
_GAP = r"[ ,;:(\u2013\u2014-]+"
# Matched against a whole sentence with single spaces. Every repeated group starts with a
# separator its words cannot contain, so a long sentence is read once.
_INSTRUCTION_RE = re.compile(
    r"(?:please |always |you (?:must|should) (?:always )?)?"
    r"(?:(?:only )?(?:return|respond|reply|answer|output|emit)"
    r"|(?:the|your) (?:final )?(?:response|reply|answer|output) (?:must|should) (?:be|contain))"
    rf"(?: (?:in|with|as))?(?: {_ONLY})?(?: (?:in|with|as))?"
    r"(?: (?:an?|the|one|single|valid|raw|pure|strict|well-formed))*"
    rf" (?P<format>{'|'.join(_FORMATS)})(?: (?:object|array|document|data|text|format|output|response))?"
    r"(?: (?:only|and nothing else))?"
    # What the response leaves out: ", no prose or code fences", "without any other text".
    rf"(?:{_GAP}(?:and )?(?:no|not|nothing|without|with no)(?:{_GAP}(?:no|or|and|any|else|other|extra|additional"
    r"|surrounding|prose|text|commentary|comments?|explanations?|preamble|code|fences?|blocks?|markdown))+)?"
    r"[).! ]*",
    # ASCII only: Unicode case folding would let a long s or a dotless i pass for a format letter
    # that the format lookup does not know.
    re.IGNORECASE | re.ASCII,
)
# YAML 1.2 accepts JSON, so one response can satisfy both of these.
_COMPATIBLE_FORMATS = frozenset({"JSON", "YAML"})
_EXCLUSIVE_RE = re.compile(rf"\b(?:{_ONLY}|nothing else)\b", re.IGNORECASE)
# A paragraph, or the line with a colon that introduces it, can rank the formats, offer a choice
# between them or label them as an example.
_CONTEXT_RE = re.compile(
    r"\b(?:if|when|whenever|unless|otherwise|instead|depend(?:s|ing)|either|whichever|choose|pick|one of|first|second"
    r"|former|latter|respectively|priority|precedence|prefer(?:s|red)?|overrides?|wins|conflict(?:s|ing)?"
    r"|contradict(?:s|ory|ion)?|examples?|bad|wrong|incorrect|avoid|(?:never|not|n['\u2019]t) write)\b",
    re.IGNORECASE,
)
_BLOCK_QUOTE_RE = re.compile(r"[\s\d.)*+-]*>")


class CompetingOutputFormats(NamedTuple):
    """Two formats asked for in neighbouring instructions, and the line of the first instruction."""

    line: int
    first: str
    second: str


def _exclusive_format(sentence: str) -> str | None:
    """Return the one format a sentence allows for the response, if that is all the sentence says."""
    match = _INSTRUCTION_RE.fullmatch(" ".join(sentence.split()))
    return _FORMATS[match["format"].lower()] if match and _EXCLUSIVE_RE.search(match.group()) else None


def find_competing_output_formats(content: str) -> CompetingOutputFormats | None:
    """Return the first pair of competing instructions in a ``SKILL.md`` document."""
    source = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    section, lead_in_has_context = 0, False
    for prose in markdown_prose(content):
        if prose.section != section:
            section, lead_in_has_context = prose.section, False
        text = _QUOTED_RE.sub(_blank, prose.text)
        if not text.strip():
            continue
        has_context = _CONTEXT_RE.search(text) is not None
        if text.rstrip().endswith(":"):
            lead_in_has_context = has_context
        if (
            has_context
            or lead_in_has_context
            # Table cells are separate scopes, and a pipe may be a table read without its structure.
            # A one-column row has no cell border, but its source line still starts with a pipe.
            or TABLE_CELL_BORDER in text
            or "|" in text
            or "|" in source[prose.line - 1]
            or _BLOCK_QUOTE_RE.match(source[prose.line - 1])
        ):
            continue
        previous, previous_start = None, 0
        for start, end in _sentence_spans(text):
            current = _exclusive_format(text[start:end])
            if previous and current and previous != current and {previous, current} != _COMPATIBLE_FORMATS:
                instruction = _NOT_SPACE_RE.search(text, previous_start).start()
                return CompetingOutputFormats(prose.line + text.count("\n", 0, instruction), previous, current)
            previous, previous_start = current, start
    return None
