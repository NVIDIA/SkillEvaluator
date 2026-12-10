# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``escape_markup`` must make any text render literally inside Rich markup; ``wrap_cells`` must wrap by cells."""

from __future__ import annotations

import io
import itertools
import textwrap
import time

import pytest
import rich.cells
from rich.cells import cell_len
from rich.console import Console

from skillevaluator.utils.rich_markup import escape_markup, wrap_cells

# Places escaped text can sit in markup, with the expected render. A trailing
# backslash renders differently depending on what follows it.
CONTEXTS = {
    "between tags": ("[green]<[/green]{}[green]>[/green]", "<{}>"),
    "end of markup": ("pre {}", "pre {}"),
    "before plain text": ("pre {} post", "pre {} post"),
    "before a closing tag": ("[dim]{}[/dim]", "{}"),
    "before an implicit close": ("[dim]{}[/]", "{}"),
    "inside a style": ("[bold]<{}>[/bold]", "<{}>"),
    "before a non-tag bracket": ("{}[INCOMPLETE]", "{}[INCOMPLETE]"),
}


def _render(markup: str) -> str:
    console = Console(file=io.StringIO(), record=True, width=10_000, highlight=False)
    console.print(markup, soft_wrap=True)
    return console.export_text()[:-1]


@pytest.mark.parametrize(
    "text",
    [
        "[/x]",
        "[bold]evil[/bold]",
        "[link=http://x]y[/link]",
        "[#fff]x",
        "[@click]y",
        # Windows paths: Rich turns a plain-text "\[" into "[", dropping the separator.
        r"\work\skills\[\x]",
        r"C:\Users\runner\Temp\[abc]\report.json",
        r"\\server\share\[a]",
        r"\[/x]",
        r"[a\[b]",
        "[a[b]",
        "[[b]]",
        "[",
        "]",
        "x[",
        "[]",
        "plain",
        # Trailing backslashes must stay literal and must not escape the closing tag.
        "C:\\dir\\",
        "a\\\\",
        "a\\\\\\",
    ],
)
def test_escaped_text_renders_literally_between_tags(text: str) -> None:
    assert _render(f"[green]<[/green]{escape_markup(text)}[green]>[/green]") == f"<{text}>"


def test_escaped_text_renders_literally_between_plain_text() -> None:
    text = r"C:\a\[b]\c [/x] \\[bold]"
    assert _render(f"pre {escape_markup(text)} post") == f"pre {text} post"


@pytest.mark.parametrize("text", ["C:\\", "D:\\reports\\", "\\\\fileserver\\skills\\", "a\\\\\\"])
@pytest.mark.parametrize("context", CONTEXTS)
def test_trailing_backslashes_render_literally(context: str, text: str) -> None:
    template, expected = CONTEXTS[context]
    assert _render(template.replace("{}", escape_markup(text))) == expected.replace("{}", text)


@pytest.mark.parametrize("context", CONTEXTS)
def test_every_short_string_renders_literally(context: str) -> None:
    template, expected = CONTEXTS[context]
    alphabet = ["[", "]", "\\", "/", "a", "#", "="]
    for length in range(6):
        for chars in itertools.product(alphabet, repeat=length):
            text = "".join(chars)
            assert _render(template.replace("{}", escape_markup(text))) == expected.replace("{}", text), text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("clear\x1b[2Jscreen", "clearscreen"),
        ("up\x1b[1A\x1b[2Kerase", "uperase"),
        ("\x1b]8;;https://evil.test/\x1b\\see docs\x1b]8;;\x1b\\", "see docs"),
        ("title\x1b]0;forged\x07 set", "title set"),
        ("bad\x1bc thing", "bad thing"),
        ("charset\x1b(B reset", "charset reset"),
        ("eight-bit\x9b2J csi", "eight-bit2J csi"),
        ("nul\x00 bel\x07 del\x7f", "nul bel del"),
        ("crlf\r\nline", "crlf\nline"),
        ("tab\tand\nnewline", "tab\tand\nnewline"),
    ],
)
def test_terminal_controls_are_stripped(text: str, expected: str) -> None:
    assert escape_markup(text) == expected


def test_controls_are_stripped_before_brackets_are_escaped() -> None:
    text = "[\x1b[0m/x]"
    assert _render(f"[green]<[/green]{escape_markup(text)}[green]>[/green]") == "<[/x]>"


@pytest.mark.parametrize("unit", ["\\", "[a", "\\[", "[a]", "\x1b[", "\x1b]8;;"])
def test_long_input_is_escaped_in_linear_time(unit: str) -> None:
    started = time.perf_counter()
    escape_markup(unit * 200_000)
    assert time.perf_counter() - started < 1.0


def test_wrap_cells_wraps_like_textwrap_but_counts_wide_characters_as_two_cells(monkeypatch) -> None:
    for text, widths in (
        ("stopped in a-skill; 1 more skill(s) not checked: b-skill.", (20, 33, 60)),
        ("  lead  runs\tand\nbreaks", (20, 33, 60)),
        ("see " + "x" * 50, (20, 33, 60)),
        ("x" * 20 + " y", (20,)),  # a word that exactly fills its line
        ("ab " + "x" * 20, (20,)),
        ("x" * 25 + " y", (20,)),
        ("aaaa\xa0bbbb cc", (6,)),  # a no-break space joins its words
        ("aaaa bb cc", (4,)),
        (" " * 30 + "word", (20,)),
        ("   ", (20,)),
        ("one\rtwo\x0bthree\x0cfour", (9,)),
    ):
        for width in widths:
            assert wrap_cells(text, width) == textwrap.wrap(text, width, break_on_hyphens=False)
    with pytest.raises(ValueError, match="invalid width 0"):
        wrap_cells("x", 0)
    assert wrap_cells("一二", 1) == ["一", "二"]
    # textwrap keeps "一二 三四" on one 5-character line, which takes nine cells.
    assert wrap_cells("一二 三四", 5) == ["一二", "三四"]
    assert wrap_cells("一二三四五", 4) == ["一二", "三四", "五"]
    # Rich with split_graphemes measures an emoji sequence as one grapheme, and the cut keeps it whole. Older Rich,
    # down to the minimum this package allows, measures and cuts each character on its own.
    for emoji in ("\u2764\ufe0f", "\U0001f468\u200d\U0001f469\u200d\U0001f467"):
        lines = wrap_cells(emoji * 15, 20)
        assert "".join(lines) == emoji * 15 and all(cell_len(line) <= 20 for line in lines)
        if hasattr(rich.cells, "split_graphemes"):
            assert lines == [emoji * 10, emoji * 5]
    # cell_len skips the character after a leading zero-width joiner, which the cut must not overrun.
    assert all(cell_len(line) <= 20 for line in wrap_cells("\u200d" + "長" * 21, 20))
    text = ", ".join(["技能目录名称很长的例子"] * 4) + " see " + "長" * 45
    for width in (20, 33, 60):
        lines = wrap_cells(text, width)
        assert all(cell_len(line) <= width for line in lines)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
    # Each word is measured once, not once per line, so a long word, or a long run of combining marks, stays fast.
    started = time.perf_counter()
    for word in ("長" * 30_000, "a" * 60 + "\u0301" * 30_000 + "b"):
        wrap_cells(word, 20)
    assert time.perf_counter() - started < 2.0
    # Without rich's grapheme splitter, each character is one unit.
    monkeypatch.delattr(rich.cells, "split_graphemes", raising=False)
    assert wrap_cells("一二三四五", 4) == ["一二", "三四", "五"]
