# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Make untrusted text safe to print through Rich, and lay it out in terminal cells."""

from __future__ import annotations

import re

from rich.cells import cell_len, get_character_cell_size

# OSC strings (hyperlinks, window titles) go first so their payload goes with them.
_OSC_ESCAPE_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
# CSI sequences, then every other ECMA-48 escape (such as "ESC c", a full terminal reset).
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[ -/]*[0-~])")
# C0 controls except tab, line feed and carriage return, then DEL and C1 controls.
_TERMINAL_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# Every "[" with the whole backslash run before it (the lookbehind and possessive
# quantifier keep long runs linear). The optional group is set when the bracket
# opens something Rich parses as a tag (same shape as ``rich.markup.RE_TAGS``).
_OPEN_BRACKET = re.compile(r"(?<!\\)(\\*+)\[(?=([a-z#/@][^\[\]]*\])?)")
# Rich halves a backslash run only when a tag follows it, so an escaped trailing
# run is always followed by this empty tag pair.
_EMPTY_TAG = "[bold][/bold]"
# What ``textwrap`` turns into spaces once tabs are expanded, and the runs of spaces it breaks lines at.
_LINE_BREAKS = str.maketrans("\n\x0b\x0c\r", "    ")
_SPACES = re.compile(r"( +)")


def strip_terminal_controls(text: str) -> str:
    """Remove terminal escape sequences and control characters other than tab, LF and CR.

    Rich only strips BEL, BS, VT, FF and CR, so without this untrusted text can
    move the cursor, erase lines, reset the terminal or emit OSC 8 hyperlinks.
    """
    text = _OSC_ESCAPE_RE.sub("", text)
    text = _ANSI_ESCAPE_RE.sub("", text)
    return _TERMINAL_CONTROL_RE.sub("", text)


def single_line_text(text: str) -> str:
    """Strip terminal controls and escape line breaks in text shown on one line."""
    breaks = {"\r": "\\r", "\n": "\\n", "\u2028": "\\u2028", "\u2029": "\\u2029"}
    return strip_terminal_controls(text).translate(str.maketrans(breaks))


def _escape_bracket(match: re.Match[str]) -> str:
    backslashes, tag = match.group(1), match.group(2)
    if tag is not None:
        # Tag-shaped: literal backslashes are doubled, then the tag is escaped.
        return f"{backslashes}{backslashes}\\["
    # Rich renders a plain-text "\[" as "[", so one extra backslash keeps the rest.
    return f"{backslashes}\\["


def escape_markup(text: str) -> str:
    """Return ``text`` made safe to interpolate into Rich markup.

    Terminal escape sequences and control characters other than tab and newline
    are removed first (see ``strip_terminal_controls``). Every bracket is then
    escaped: ``rich.markup.escape`` only escapes tag-shaped brackets, but Rich
    also turns every plain-text ``\\[`` into ``[``, so Windows paths such as
    ``C:\\skills\\[x]`` would lose a separator. A trailing backslash run is
    doubled and closed with an empty tag, so it renders literally whatever
    follows it in the markup (a tag, plain text, or nothing).

    Rich also replaces ``:name:`` emoji codes, which markup cannot escape.
    Consoles that print untrusted text must be created with ``emoji=False``, and
    Panel titles and Status text, which Rich parses with emoji enabled whatever
    the console says, must be passed as ``Text.from_markup(..., emoji=False)``.
    """
    text = strip_terminal_controls(text).replace("\r", "")
    escaped = _OPEN_BRACKET.sub(_escape_bracket, text)
    body = escaped.rstrip("\\")
    trailing = len(escaped) - len(body)
    return body + "\\" * (2 * trailing) + _EMPTY_TAG if trailing else escaped


def _graphemes(word: str, cells: int) -> list[tuple[int, int]]:
    """The (characters, cells) of each grapheme in ``word``, adding up to ``cells``, its ``cell_len``.

    The first grapheme takes any difference: ``cell_len`` skips the character after a leading zero-width joiner,
    which ``split_graphemes`` measures.
    """
    try:  # newer rich keeps an emoji sequence, such as one with a variation selector, in one grapheme
        from rich.cells import split_graphemes
    except ImportError:  # older rich measures each character on its own
        units = [(1, get_character_cell_size(character)) for character in word]
    else:
        units = [(stop - start, size) for start, stop, size in split_graphemes(word)[0]]
    if units:
        units[0] = (units[0][0], units[0][1] + cells - sum(size for _, size in units))
    return units


def wrap_cells(text: str, width: int) -> list[str]:
    """Wrap ``text`` as Python 3.13+ ``textwrap.wrap(text, width, break_on_hyphens=False)`` does, in terminal cells.

    A wide character, such as a CJK ideograph, takes two cells. A line wrapped by characters can run past ``width``,
    and Rich then wraps it again, under whatever sits to the left of the text. Each word is measured once, not once
    per line.
    """
    if width < 1:
        raise ValueError(f"invalid width {width!r} (must be > 0)")
    chunks = [chunk for chunk in _SPACES.split(text.expandtabs().translate(_LINE_BREAKS)) if chunk][::-1]
    sizes = [cell_len(chunk) for chunk in chunks]
    lines: list[str] = []
    split_at, graphemes = 0, []  # the stack depth of the word being split, and its graphemes left, last first
    while chunks:
        if lines and not chunks[-1].strip():  # a continuation line starts at a word
            chunks.pop()
            sizes.pop()
        line, used = [], 0
        while chunks and used + sizes[-1] <= width:
            used += sizes.pop()
            line.append(chunks.pop())
        if chunks and sizes[-1] > width:  # a word no line can hold fills the rest of this one
            if split_at != len(chunks):
                split_at, graphemes = len(chunks), _graphemes(chunks[-1], sizes[-1])[::-1]
            end = taken = 0
            while graphemes and used + taken + graphemes[-1][1] <= width:
                characters, cells = graphemes.pop()
                end, taken = end + characters, taken + cells
            if not end and not line:  # an empty line takes at least one grapheme
                end, taken = graphemes.pop()
            if end:
                line.append(chunks[-1][:end])
                chunks[-1], sizes[-1] = chunks[-1][end:], sizes[-1] - taken
        if line and not line[-1].strip():
            line.pop()
        if line:
            lines.append("".join(line))
    return lines
