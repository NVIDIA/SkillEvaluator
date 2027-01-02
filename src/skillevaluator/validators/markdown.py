# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural Markdown helpers for deterministic validators."""

import posixpath
import re
from collections.abc import Iterable, Iterator
from html import escape
from html.parser import HTMLParser
from inspect import signature
from pathlib import PureWindowsPath
from typing import NamedTuple
from unicodedata import category, normalize
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_block import paragraph
from markdown_it.rules_block.state_block import StateBlock
from markdown_it.rules_inline import backtick, html_inline, image, link
from markdown_it.rules_inline.state_inline import StateInline
from markdown_it.token import Token

from skillevaluator.utils.structured_data import (
    StructuredDataError,
    load_bounded_yaml,
)
from skillevaluator.validators.frontmatter_parser import FRONTMATTER_PATTERN

_MARKDOWN_PARSER = MarkdownIt("commonmark", {"html": True, "linkify": False})
# Finds headings and lists without parsing the inline text inside them.
_BLOCK_PARSER = MarkdownIt("commonmark", {"html": True, "linkify": False}).disable("inline")
_PROSE_PARSER = MarkdownIt("commonmark", {"html": True, "linkify": False}).enable("table")
# The table rule gives every row as many cells as the table's header has columns, so a wide
# header over many short rows costs far more time and memory than its text. A document whose
# tables would hold more cells than this is read without table structure.
_MAX_PROSE_TABLE_CELLS = 20_000
# What stands between two cells of a table row in the text of ``markdown_prose``: the unit
# separator, which prose does not hold. A pipe would not tell a border from a pipe in a cell.
TABLE_CELL_BORDER = "\x1f"
_TABLE_DELIMITER_CHARS = frozenset("|-: \t")
_INLINE_CODE_TAG_RE = re.compile(r"<(/?)code(?=[\s/>])", re.IGNORECASE | re.ASCII)
_TEXT_ONLY_HTML_TAGS = frozenset(
    {"script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "plaintext"}
)
_INERT_HTML_TAGS = frozenset({"template"})
_NON_NAVIGATION_HTML_TAGS = _TEXT_ONLY_HTML_TAGS | _INERT_HTML_TAGS
_SCRIPT_START_RE = re.compile(r"<script(?=[\t\n\r\f />])", re.IGNORECASE | re.ASCII)
_SCRIPT_END_RE = re.compile(r"</script(?=[\t\n\r\f />])", re.IGNORECASE | re.ASCII)
_SCRIPT_ESCAPED_STATES = frozenset({"escaped", "escaped-dash", "escaped-dash-dash"})
_SCRIPT_DOUBLE_ESCAPED_STATES = frozenset({"double-escaped", "double-escaped-dash", "double-escaped-dash-dash"})
_URL_EDGE_C0_OR_SPACE_RE = re.compile(r"^[\x00-\x20]+|[\x00-\x20]+$")
_HTML_PARSER_SUPPORTS_ESCAPABLE_CDATA = "escapable" in signature(HTMLParser.set_cdata_mode).parameters


def _guarded_html_inline(state: StateInline, silent: bool) -> bool:
    """Avoid rescanning suffixes for HTML fragments with no possible terminator."""
    terminator = None
    if state.src.startswith("<!--", state.pos) and not state.src.startswith(("<!-->", "<!--->"), state.pos):
        terminator = "-->"
    elif state.src.startswith("<?", state.pos):
        terminator = "?>"
    elif state.src.startswith("<![CDATA[", state.pos):
        terminator = "]]>"
    elif state.src.startswith("<!", state.pos) and state.pos + 2 < len(state.src):
        letter = state.src[state.pos + 2]
        if "A" <= letter <= "Z" or "a" <= letter <= "z":
            terminator = ">"
    if terminator is not None:
        # Each inline source has its own offsets, even within the same document.
        if state.env.get("_html_source") is not state.src:
            state.env["_html_source"] = state.src
            state.env["_html_ends"] = {end: state.src.rfind(end) for end in ("-->", "?>", "]]>", ">")}
        if state.pos > state.env["_html_ends"][terminator]:
            return False
    return html_inline(state, silent)


def _backtick_with_line_breaks(state: StateInline, silent: bool) -> bool:
    """Record on each code span how many line breaks its source held: the parser turns them into spaces."""
    start, pushed = state.pos, len(state.tokens)
    matched = backtick(state, silent)
    if matched and len(state.tokens) > pushed and state.tokens[-1].type == "code_inline":
        state.tokens[-1].meta["line_breaks"] = state.src.count("\n", start, state.pos)
    return matched


def _prose_line_breaks(token: Token) -> int:
    if token.type in {"softbreak", "hardbreak"}:
        return 1
    if token.type == "html_inline":
        return token.content.count("\n")
    return token.meta.get("line_breaks", 0)


def _link_with_line_breaks(state: StateInline, silent: bool) -> bool:
    """Keep the physical newlines after the rendered link label."""
    start, pushed = state.pos, len(state.tokens)
    matched = link(state, silent)
    if matched and not silent:
        visible_breaks = sum(_prose_line_breaks(token) for token in state.tokens[pushed:-1])
        state.tokens[-1].meta["line_breaks"] = state.src.count("\n", start, state.pos) - visible_breaks
    return matched


def _image_with_line_breaks(state: StateInline, silent: bool) -> bool:
    """Keep the physical newlines inside the omitted image syntax."""
    start = state.pos
    matched = image(state, silent)
    if matched and not silent:
        state.tokens[-1].meta["line_breaks"] = state.src.count("\n", start, state.pos)
    return matched


def _paragraph_with_content_line(state: StateBlock, start_line: int, end_line: int, silent: bool) -> bool:
    """Track leading lines that the paragraph parser trims from its inline content."""
    matched = paragraph(state, start_line, end_line, silent)
    if matched and not silent and state.env.get("_track_prose_content_lines"):
        line = start_line
        while line < state.line and not state.getLines(line, line + 1, state.blkIndent, False).strip():
            line += 1
        state.tokens[-2].meta["content_line"] = line
    return matched


for _parser in (_MARKDOWN_PARSER, _BLOCK_PARSER, _PROSE_PARSER):
    _parser.block.ruler.at("paragraph", _paragraph_with_content_line)
    _parser.inline.ruler.at("html_inline", _guarded_html_inline)
    _parser.inline.ruler.at("backticks", _backtick_with_line_breaks)
    _parser.inline.ruler.at("link", _link_with_line_breaks)
    _parser.inline.ruler.at("image", _image_with_line_breaks)


def normalized_local_path(href: str, *, allow_directory: bool = False, reject_anchors: bool = False) -> str | None:
    """Normalize a local destination, optionally rejecting anchors acquired in normalization."""
    path, _ = normalized_local_destination(href, allow_directory=allow_directory, reject_anchors=reject_anchors)
    return path


def normalized_local_destination(
    href: str, *, allow_directory: bool = False, reject_anchors: bool = False, root_prefix: str | None = None
) -> tuple[str | None, bool]:
    """Return a normalized local path and whether it starts at the named root.

    Explicit URL schemes and URLs whose raw path begins with ``/`` remain
    outside local checks. Unparseable URLs also return ``None``.
    With ``reject_anchors``, a relative URL that gains an absolute or
    drive-relative path raises ``ValueError`` instead of being skipped.
    Remove a matching first path component before normalization, so a
    parent traversal cannot cancel the prefix or manufacture a root match.
    """
    href = _URL_EDGE_C0_OR_SPACE_RE.sub("", href)
    try:
        parsed = urlsplit(href)
    except ValueError:
        return None, False
    if parsed.scheme or parsed.netloc:
        return None, False

    # Preserve invalid UTF-8 bytes instead of aliasing distinct destinations to
    # the replacement character. Scheme classification belongs to the raw URL.
    path = unquote(parsed.path, errors="surrogateescape").replace("\\", "/")
    if parsed.path.startswith("/"):
        return None, False
    head, separator, suffix = path.partition("/")
    rooted = root_prefix is not None and head == root_prefix
    if rooted:
        path = suffix if separator else ""
    normalized = posixpath.normpath(path)
    if PureWindowsPath(normalized).anchor:
        if reject_anchors:
            raise ValueError("absolute or drive-relative path")
        return None, False
    if not allow_directory and path.endswith(("/", "/.", "/..")):
        return None, False
    return normalized, rooted


def _find_script_end(content: str, start: int) -> int | None:
    state = "data"
    position = start
    while position < len(content):
        character = content[position]
        if state == "data":
            if content.startswith("<!--", position):
                state = "escaped-dash-dash"
                position += 4
                continue
            if _SCRIPT_END_RE.match(content, position):
                return position
        elif state in _SCRIPT_ESCAPED_STATES:
            if character == "<":
                if _SCRIPT_END_RE.match(content, position):
                    return position
                if _SCRIPT_START_RE.match(content, position):
                    state = "double-escaped"
                    position += len("<script")
                    continue
                state = "escaped"
            elif state == "escaped":
                if character == "-":
                    state = "escaped-dash"
            elif state == "escaped-dash":
                state = "escaped-dash-dash" if character == "-" else "escaped"
            elif character == ">":
                state = "data"
            elif character != "-":
                state = "escaped"
        elif state in _SCRIPT_DOUBLE_ESCAPED_STATES:
            if character == "<" and _SCRIPT_END_RE.match(content, position):
                state = "escaped"
                position += len("</script")
                continue
            if character == "<":
                state = "double-escaped"
            elif state == "double-escaped":
                if character == "-":
                    state = "double-escaped-dash"
            elif state == "double-escaped-dash":
                state = "double-escaped-dash-dash" if character == "-" else "double-escaped"
            elif character == ">":
                state = "data"
            elif character != "-":
                state = "double-escaped"
        position += 1
    return None


class _ScriptEndSearch:
    def search(self, content: str, start: int = 0) -> re.Match[str] | None:
        position = _find_script_end(content, start)
        return None if position is None else _SCRIPT_END_RE.match(content, position)


_SCRIPT_END_SEARCH = _ScriptEndSearch()


class _AnchorHrefParser(HTMLParser):
    """Collect string href values from HTML anchor start tags."""

    CDATA_CONTENT_ELEMENTS = ("script", "style", "xmp", "iframe", "noembed", "noframes")
    RCDATA_CONTENT_ELEMENTS = ("textarea", "title")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.targets: list[str] = []
        self._non_navigation_tags: list[str] = []

    def set_cdata_mode(self, elem: str, *, escapable: bool = False) -> None:
        if _HTML_PARSER_SUPPORTS_ESCAPABLE_CDATA:
            super().set_cdata_mode(elem, escapable=escapable)
        else:
            # ``escapable`` was added in CPython 3.12.12 and 3.13.6.
            super().set_cdata_mode(elem)
        if elem == "script":
            self.interesting = _SCRIPT_END_SEARCH

    @property
    def suppresses_navigation(self) -> bool:
        return bool(self._non_navigation_tags)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # HTMLParser has already normalized ASCII tag and attribute names to
        # lowercase. Unicode case folding would incorrectly turn unknown names
        # containing U+017F into reserved HTML names such as ``noframes``.
        normalized_tag = tag
        if self.suppresses_navigation:
            if (
                self._non_navigation_tags[-1] not in _TEXT_ONLY_HTML_TAGS
                and normalized_tag in _NON_NAVIGATION_HTML_TAGS
            ):
                self._non_navigation_tags.append(normalized_tag)
            return
        if normalized_tag in _NON_NAVIGATION_HTML_TAGS:
            self._non_navigation_tags.append(normalized_tag)
            return
        if normalized_tag != "a":
            return
        for name, value in attrs:
            if name == "href" and isinstance(value, str):
                self.targets.append(value)
                break

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag
        if normalized_tag in _NON_NAVIGATION_HTML_TAGS:
            self.handle_starttag(tag, attrs)
            if normalized_tag in self.CDATA_CONTENT_ELEMENTS:
                self.set_cdata_mode(normalized_tag)
            elif normalized_tag in self.RCDATA_CONTENT_ELEMENTS:
                self.set_cdata_mode(normalized_tag, escapable=True)
            return
        super().handle_startendtag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if not self._non_navigation_tags or self._non_navigation_tags[-1] == "plaintext":
            return
        if tag == self._non_navigation_tags[-1]:
            self._non_navigation_tags.pop()


def _walk_tokens(tokens: Iterable[Token]) -> Iterator[Token]:
    """Yield tokens and their descendants in document order."""
    for token in tokens:
        yield token
        if token.children and token.type != "image":
            yield from _walk_tokens(token.children)


def _has_visible_characters(text: str) -> bool:
    return any(not char.isspace() and category(char) != "Cf" for char in text)


class _TitleImageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.visible = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "img":
            self.visible = any(
                _has_visible_characters(value.replace(",", "") if name == "srcset" else value)
                for name, value in attrs
                if value is not None and name in {"src", "srcset", "alt"}
            )


def _has_visible_image_alt(image: Token) -> bool:
    for child in image.children or []:
        if child.type == "text" and _has_visible_characters(child.content):
            return True
        if child.type == "image" and _has_visible_image_alt(child):
            return True
    return False


def _title_token_visible(token: Token) -> bool:
    if token.type == "image":
        return _has_visible_characters(token.attrGet("src") or "") or _has_visible_image_alt(token)
    if token.type == "html_inline":
        if not token.content.lower().startswith("<img"):
            return False
        parser = _TitleImageParser()
        parser.feed(token.content)
        return parser.visible
    return _has_visible_characters(token.content)


def markdown_has_atx_title(body: str) -> bool:
    """Find a top-level ATX H1 containing visible text or an image source or fallback."""
    env: dict = {}  # the link definitions in the body, which its title can use
    tokens = _BLOCK_PARSER.parse(body, env)
    return any(
        token.type == "heading_open"
        and token.level == 0
        and token.tag == "h1"
        and token.markup == "#"
        and index + 1 < len(tokens)
        and any(
            _title_token_visible(child)
            for inline in _MARKDOWN_PARSER.parseInline(tokens[index + 1].content, env)
            for child in inline.children or []
        )
        for index, token in enumerate(tokens)
    )


def markdown_atx_sections(content: str, headings: Iterable[str]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Return the parsed section bodies and the first body under each exact configured heading."""
    frontmatter = FRONTMATTER_PATTERN.match(content)
    if frontmatter:
        content = frontmatter.group(2)
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = content.split("\n")
    tokens = _BLOCK_PARSER.parse(content)
    starts = [
        (token, tokens[index + 1].content)
        for index, token in enumerate(tokens)
        if token.type == "heading_open" and token.level == 0 and token.map is not None
    ]
    candidates: dict[str, list[str]] = {}
    for heading in dict.fromkeys(headings):
        candidates.setdefault(normalize("NFC", heading), []).append(heading)
    sections: dict[str, list[str]] = {}
    literal_sections: dict[str, str] = {}
    for index, (token, label) in enumerate(starts):
        name = normalize("NFC", f"{token.markup} {label}")
        if name not in candidates:
            continue
        stop = next(
            (starts[later][0].map[0] for later in range(index + 1, len(starts)) if starts[later][0].tag <= token.tag),
            len(lines),
        )
        body = "\n".join(lines[token.map[1] : stop])
        sections.setdefault(name, []).append(body)
        source_heading = lines[token.map[0]]
        if source_heading in candidates[name]:
            literal_sections.setdefault(source_heading, body)
    return {heading: bodies for name, bodies in sections.items() for heading in candidates[name]}, literal_sections


def markdown_has_list(content: str) -> bool:
    """Return whether Markdown contains an ordered or unordered list."""
    return any(token.type in {"bullet_list_open", "ordered_list_open"} for token in _BLOCK_PARSER.parse(content))


class MarkdownProse(NamedTuple):
    """The prose of one paragraph or table row, as :func:`markdown_prose` returns it."""

    text: str
    """The paragraph's text with each code span, HTML tag and image replaced by a space.
    It holds one line break for every line break in the source, so counting them up to
    an offset gives the line of that offset."""
    line: int
    """The 1-based line of the file on which the paragraph starts."""
    list_items: tuple[int, ...]
    """One id for each list item the paragraph is inside, outermost first."""
    section: int = 0
    """The heading boundary active for this paragraph."""


def _prose_text(inline: Token) -> str:
    """Join a paragraph's text, leaving out code spans, HTML tags and images."""
    parts: list[str] = []
    code_depth = 0
    for child in inline.children or []:
        if child.type == "html_inline":
            if code := _INLINE_CODE_TAG_RE.match(child.content):
                if code[1]:
                    code_depth = max(0, code_depth - 1)
                elif not child.content.endswith("/>"):
                    code_depth += 1
            parts.append(" " + "\n" * _prose_line_breaks(child))
        elif code_depth:
            parts.append("\n" * _prose_line_breaks(child))
        elif child.type == "text":
            # Decoded character references can introduce display-only line breaks.
            parts.append(child.content.replace("\n", " ").replace("\r", " "))
        elif child.type in {"code_inline", "image"}:
            parts.append(" " + "\n" * _prose_line_breaks(child))
        elif child.type in {"softbreak", "hardbreak", "link_close"}:
            parts.append("\n" * _prose_line_breaks(child))
    return "".join(parts)


def _table_cells_upper_bound(content: str) -> int:
    """Return at least as many cells as the table rule would create for *content*, in one pass.

    Every line up to the next blank line is taken to hold one cell for each column of the
    widest delimiter row seen since the last blank line. A table can end and another begin
    without a blank line between them, so each line is looked at as a delimiter row. That
    counts lines the rule would leave out of a table, never fewer cells than it creates.
    """
    cells = 0
    columns = 0
    previous = ""
    for line in content.split("\n"):
        stripped = line.lstrip(" \t>")
        if not stripped:
            columns = 0
        else:
            if "-" in stripped and ("|" in stripped or "|" in previous) and _TABLE_DELIMITER_CHARS.issuperset(stripped):
                width = stripped.count("|") + 1
                if width > columns:
                    # The header row above this delimiter row is as wide.
                    cells += width - columns
                    columns = width
            cells += columns
        previous = stripped
    return cells


def markdown_prose(content: str) -> list[MarkdownProse]:
    """Return the prose paragraphs of a Markdown document in document order.

    Frontmatter, headings, fenced and indented code blocks and HTML blocks are left out.
    A paragraph inside a list item or a block quote is returned like any other.
    """
    first_line = 1
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    if frontmatter := FRONTMATTER_PATTERN.match(content):
        first_line += content.count("\n", 0, frontmatter.start(2))
        content = frontmatter.group(2)

    prose: list[MarkdownProse] = []
    list_items: list[int] = []
    sections = [0]
    next_section = 0
    row: list[str] = []
    row_line = 0
    # Without table structure a row is a line of its paragraph, as any other text.
    env = {"_track_prose_content_lines": True}
    tokens = None
    if _table_cells_upper_bound(content) <= _MAX_PROSE_TABLE_CELLS:
        try:
            # The table rule reads past the end of a document that ends inside a block quote
            # without a line break, so give it one. Line numbers do not change.
            tokens = _PROSE_PARSER.parse(content if content.endswith("\n") else f"{content}\n", env)
        except Exception:
            # A fault of the table rule must not stop the check: read without table structure.
            tokens = None
    if tokens is None:
        tokens = _MARKDOWN_PARSER.parse(content, env)
    for index, token in enumerate(tokens):
        if token.type in {"list_item_open", "blockquote_open"}:
            sections.append(sections[-1])
            if token.type == "list_item_open":
                list_items.append(index)
        elif token.type in {"list_item_close", "blockquote_close"}:
            sections.pop()
            if token.type == "list_item_close":
                list_items.pop()
        elif token.type == "heading_open":
            next_section += 1
            sections[-1] = next_section
        elif token.type == "tr_open" and token.map:
            row_line = first_line + token.map[0]
        elif token.type == "tr_close":
            # End the scope of a table's conditions at each physical row.
            prose.append(MarkdownProse(f" {TABLE_CELL_BORDER} ".join(row), row_line, (), sections[-1]))
            row.clear()
            row_line = 0
        elif token.type == "inline" and token.map:
            # A unit separator in the document itself is no cell border.
            text = _prose_text(token).replace(TABLE_CELL_BORDER, " ")
            if row_line:
                row.append(text)
            elif tokens[index - 1].type == "paragraph_open":
                content_line = token.meta.get("content_line", token.map[0])
                prose.append(MarkdownProse(text, first_line + content_line, tuple(list_items), sections[-1]))
    return prose


def markdown_link_targets(content: str, *, include_images: bool = False) -> list[str]:
    """Return parser-normalized Markdown destinations in document order."""
    frontmatter = FRONTMATTER_PATTERN.match(content)
    markdown_content = content
    if frontmatter:
        try:
            frontmatter_data = load_bounded_yaml(frontmatter.group(1), last_key_wins=True)
        except (StructuredDataError, RecursionError):
            frontmatter_data = None
        if isinstance(frontmatter_data, dict):
            markdown_content = frontmatter.group(2)

    return _link_targets(_MARKDOWN_PARSER.parse(markdown_content), include_images=include_images)


def _link_targets(tokens: Iterable[Token], *, include_images: bool = False) -> list[str]:
    html_parts: list[str] = []
    for token in _walk_tokens(tokens):
        if token.type == "link_open":
            href = token.attrGet("href")
            if isinstance(href, str):
                html_parts.append(f'<a href="{escape(href, quote=True)}"></a>')
        elif include_images and token.type == "image":
            source = token.attrGet("src")
            if isinstance(source, str):
                html_parts.append(f'<a href="{escape(source, quote=True)}"></a>')
        elif token.type in {"html_inline", "html_block"}:
            html_parts.append(token.content)

    html_parser = _AnchorHrefParser()
    html_parser.feed("".join(html_parts))
    html_parser.close()
    return html_parser.targets


def markdown_single_line_link_targets(content: str) -> dict[int, list[str]]:
    """Return the destinations of links in single-line Markdown blocks."""
    first_line = 1
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    if frontmatter := FRONTMATTER_PATTERN.match(content):
        first_line += content.count("\n", 0, frontmatter.start(2))
        content = frontmatter.group(2)

    return {
        first_line + token.map[0]: _link_targets([token])
        for token in _MARKDOWN_PARSER.parse(content)
        if token.type == "inline" and token.map and token.map[1] == token.map[0] + 1
    }
