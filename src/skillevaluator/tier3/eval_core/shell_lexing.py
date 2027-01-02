# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shell lexical rules shared by host checks and the staged verifier."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from typing import Any

_ATTACHED_DESCRIPTOR_RE = re.compile(r"(\d+)(>>|>\||>&|<&|<>|>|<)(?![<])")
_BRACED_IDENTIFIER_RE = re.compile(r"\{(?:\\\n)*[A-Za-z_](?:(?:\\\n)*[A-Za-z0-9_])*(?:\\\n)*\}")


# Words the walk reads as shell syntax when they stand unquoted. Quoted or
# escaped, each is an ordinary word: `'done'` is a command named done, and
# `printf "("` prints a parenthesis. The tokenizer drops quotes, so such a
# word is prefixed with a private-use character before tokenizing and the
# prefix is removed wherever a word is read as a value.
_QUOTED_SYNTAX_MARK = "\ue000"
_SYNTAX_WORDS = frozenset(
    {
        "for",
        "select",
        "while",
        "until",
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "do",
        "done",
        "case",
        "esac",
        "in",
        "!",
        "{",
        "}",
        "(",
        ")",
        "--",
        ";",
        ";;",
        "&",
        "&&",
        "|",
        "||",
        "<",
        ">",
        ">>",
        ">|",
        "<<",
        "<<<",
        "<&",
        ">&",
        "&>",
        "&>>",
        "<>",
    }
)
_SHELL_METACHARS = ";&|()<>"
# A quoted word made of metacharacters (``';|'``, ``'2>'``, ``'<<-'``) would be
# split into operators after tokenizing; it is marked like a listed word.
_SYNTAX_SHAPE_RE = re.compile(r"\d*[;&|<>(){}]+-?|!|--")


def _mark_quoted_syntax(text: str) -> str:
    """Prefix each quoted or escaped word that would otherwise read as syntax.

    Words are delimited as the shell delimits them: at unquoted whitespace
    and unquoted metacharacters. A word that contains a quote or an escape
    and whose unquoted text is in ``_SYNTAX_WORDS`` or shaped like syntax
    gets the mark; every other character is copied through unchanged,
    quotes included, so the tokenizer still sees the original quoting. A
    mark character already present in the text is doubled first, so the
    reader can tell a mark (one, at the start of a word) from data (always
    two), and a file whose name carries that character keeps its identity.
    """
    text = text.replace(_QUOTED_SYNTAX_MARK, _QUOTED_SYNTAX_MARK * 2)
    out = []
    raw = []
    plain = []
    quoted = False
    quote = None
    index = 0

    def flush() -> None:
        nonlocal quoted
        if raw:
            if quoted and ("".join(plain) in _SYNTAX_WORDS or _SYNTAX_SHAPE_RE.fullmatch("".join(plain))):
                out.append(_QUOTED_SYNTAX_MARK)
            out.extend(raw)
            raw.clear()
            plain.clear()
        quoted = False

    while index < len(text):
        char = text[index]
        if quote:
            raw.append(char)
            if char == quote:
                quote = None
            elif char == "\\" and quote == '"' and index + 1 < len(text) and text[index + 1] in '"\\':
                raw.append(text[index + 1])
                plain.append(text[index + 1])
                index += 1
            else:
                plain.append(char)
            index += 1
            continue
        if char in "'\"":
            quote = char
            quoted = True
            raw.append(char)
            index += 1
            continue
        if char == "\\" and index + 1 < len(text):
            quoted = True
            raw.append(char)
            raw.append(text[index + 1])
            plain.append(text[index + 1])
            index += 2
            continue
        if char.isspace() or char in _SHELL_METACHARS:
            flush()
            out.append(char)
            index += 1
            continue
        raw.append(char)
        plain.append(char)
        index += 1
    flush()
    return "".join(out)


def _keep_attached_descriptors(text: str) -> str:
    """Quote ``2>`` so the lexer keeps the descriptor with its operator.

    The lexer splits every ``>`` and ``<`` into its own token, so ``2>/dev/null``
    and ``2 > numeric.out`` arrive as the same tokens. In the shell they are
    not the same command: the first sends standard error away, the second
    passes ``2`` as an argument and redirects standard output. Only a digit
    run written flush against its operator is a descriptor, so that pairing
    is fixed here, before the text is tokenized, by quoting it. Text inside
    quotes is data and is left alone.
    """
    out = []
    quote = None
    index = 0
    at_word_start = True
    while index < len(text):
        char = text[index]
        if quote:
            out.append(char)
            if char == "\\" and quote == '"' and index + 1 < len(text):
                out.append(text[index + 1])
                index += 1
            elif char == quote:
                quote = None
            index += 1
            continue
        if char == "\\" and index + 1 < len(text):
            out.append(text[index : index + 2])
            index += 2
            at_word_start = False
            continue
        if char in "'\"":
            quote = char
            out.append(char)
            index += 1
            at_word_start = False
            continue
        if at_word_start and char.isdigit():
            match = _ATTACHED_DESCRIPTOR_RE.match(text, index)
            if match:
                out.append("'" + match.group(1) + match.group(2) + "'")
                index = match.end()
                # An operand written flush against the operator
                # (``0<run.py``) would concatenate onto the quoted
                # operator as one word, hiding the filename from the
                # walk. A space splits it into its own token, as the
                # spaced form already tokenizes.
                if index < len(text) and not text[index].isspace() and text[index] not in ";&|(){}<>":
                    out.append(" ")
                at_word_start = False
                continue
        out.append(char)
        at_word_start = char.isspace() or char in ";&|(){}"
        index += 1
    return "".join(out)


def _without_shell_comment_text(text: str, *, shell: str | None = None) -> str | None:
    """Strip comment text only when its quote context can be modelled.

    A misparsed expansion can only move a comment boundary that comes after it,
    so a comment ahead of every such expansion is stripped; a comment after one
    leaves the command unmodelled.
    """
    out = []
    quote = None
    word_start = True
    unmodelled_expansion = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and quote != "'" and index + 1 < len(text):
            pair = text[index : index + 2]
            out.append(pair)
            if quote is None and pair != "\\\n":
                word_start = False
            index += 2
            continue
        if quote not in {"'", "ansi-c"}:
            if char == "`":
                unmodelled_expansion = True
            if char == "$":
                following = index + 1
                if shell != "zsh":
                    # Bash removes continuations before recognizing an opener;
                    # Zsh does not join these into a substitution.
                    while text.startswith("\\\n", following):
                        following += 2
                if text.startswith("(", following) or (
                    text.startswith("{", following) and not _BRACED_IDENTIFIER_RE.match(text, following)
                ):
                    # A plain identifier cannot nest quotes. Other expansions
                    # can: do not guess comment boundaries inside their words.
                    unmodelled_expansion = True
        if quote is not None:
            out.append(char)
            if char == ("'" if quote == "ansi-c" else quote):
                quote = None
            index += 1
            continue
        if char == "#" and word_start:
            if unmodelled_expansion:
                return None
            out.append(char)
            end = text.find("\n", index)
            if end < 0:
                break
            index = end
            continue
        if char == "$" and text.startswith("'", index + 1):
            quote = "ansi-c"
            word_start = False
            out.append(text[index : index + 2])
            index += 2
            continue
        if char in "'\"`":
            quote = char
            word_start = False
        else:
            word_start = char in " \t\n" or char in _SHELL_METACHARS
        out.append(char)
        index += 1
    # With no comment removed, keep the original spelling and the existing
    # status attribution, including expansions next to a quoted literal hash.
    return "".join(out)


def _strip_line_continuations(text: str, *, include_crlf: bool = False) -> str:
    """Remove POSIX ``\\`` + newline continuations outside single quotes and comments.

    Outside quotes and inside double quotes, an unescaped backslash followed by
    LF joins the two lines without a separator. An escaped
    backslash before a newline stays a literal backslash and a real newline.
    Single quotes (``'...'``), ANSI-C quotes (``$'...'``), and ``#`` comments
    never treat backslash-newline as a line continuation. Only conservative
    command scans opt into joining CRLF as well.
    """
    if "\\\n" not in text and not (include_crlf and "\\\r\n" in text):
        return text
    return _read_continued_text(text, include_crlf=include_crlf)[0]


def _read_continued_text(
    text: str, start: int = 0, *, one_line: bool = False, include_crlf: bool = False
) -> tuple[str, int]:
    """Join continuations, optionally stopping at a logical line's original LF offset.

    Heredoc headers need both the joined command and the start of the body in
    the untouched source. A comment always ends at the next physical LF.
    """
    out: list[str] = []
    quote: str | None = None
    word_start = True
    index = start
    length = len(text)
    while index < length:
        char = text[index]
        if one_line and char == "\n" and quote is None:
            return "".join(out), index
        if quote == "'":
            out.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if quote == "ansi-c":
            if char == "\\" and index + 1 < length:
                out.append(text[index : index + 2])
                index += 2
                continue
            out.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if char == "\\" and index + 1 < length:
            nxt = text[index + 1]
            if nxt == "\n":
                index += 2
                continue
            if include_crlf and nxt == "\r" and index + 2 < length and text[index + 2] == "\n":
                index += 3
                continue
            out.append(text[index : index + 2])
            if quote is None:
                word_start = False
            index += 2
            continue
        if quote is None:
            if char == "#" and word_start:
                end = text.find("\n", index)
                if end < 0:
                    out.append(text[index:])
                    break
                if one_line:
                    out.append(text[index:end])
                    return "".join(out), end
                out.append(text[index : end + 1])
                word_start = True
                index = end + 1
                continue
            if char == "$" and text.startswith("'", index + 1):
                quote = "ansi-c"
                word_start = False
                out.append(text[index : index + 2])
                index += 2
                continue
            if char in "'\"":
                quote = char
                word_start = False
            else:
                word_start = char in " \t\n\r" or char in _SHELL_METACHARS
        elif char == quote:
            quote = None
        out.append(char)
        index += 1
    return "".join(out), -1


def _shell_tokens(cmd: Any, *, strip_comment_text: bool = False, _shell: str | None = None) -> list[str]:
    source = str(cmd)
    if strip_comment_text and "#" in source:
        # Bash and Zsh recognize different expansion openers across a
        # continuation. Resolve comments while the original spelling is visible.
        uncommented = _without_shell_comment_text(source, shell=_shell)
        if uncommented is None:
            return []
        source = uncommented
    # Join only genuine LF continuations before normalizing line endings.
    normalized = _strip_line_continuations(source).replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\n", " ; ")
    normalized = _keep_attached_descriptors(_mark_quoted_syntax(normalized))
    lexer = shlex.shlex(normalized, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        try:
            return shlex.split(source, posix=True)
        except ValueError:
            return []


# A cd, a SKILL.md named without a folder, and what ends the ``&&`` list or subshell a cd is in.
_CD_STEP_RE = re.compile(
    r"(?P<cd>(?<![\w/.-])cd(?![\w/.-]))|(?P<skill>(?<![^\s'\"<=])[./]*skill\.md)|[;|)]|(?<!&&)(?<!\\)\n",
    re.IGNORECASE,
)
# The shell's error for a cd: ``bash: line 1: cd: x: No such file``, ``zsh:cd:1: no such file``.
_CD_ERROR_RE = re.compile(r"(?<![\w/.-])cd:")
# A whole command that reads no file, with the filters it pipes to.
_NO_READ = (
    r"(?::|\[|test|true|false|echo|printf|exit|return|find|ls|pwd)(?![\w/.-])(?!(?:[^;&|\n]|>&)*-(?:exec|ok))"
    r"(?:[^;&|\n()`>]|>&|>(?!&)|(?<![$<>])\([^;&|\n()`]*\)|\|[ \t]*(?:grep|head|sort|tail|wc))*(?=[;&\n)]|\|\||$)"
)
# A ``||`` that may read a skill unseen, as in ``|| cat x/*``: it runs neither such a command, nor a group of them that
# is not piped on, nor a read that names its SKILL.md.
_FALLBACK_RE = re.compile(
    rf"\|\|(?!\s*{_NO_READ})"
    rf"(?!\s*[{{(]\s*{_NO_READ}(?:[;&\n][;&\s]*{_NO_READ})*[;\s]*[)}}](?!(?:[^;&|\n]|>&)*\|(?!\|)))"
    r"(?!\s*(?:awk|bat|cat|head|less|more|nl|sed|tail)\b[^;&|\n(`]*skill\.md)",
    re.IGNORECASE,
)
# A line that can come before the ``name`` in a frontmatter: another key, a nested or list line, a comment or a blank.
_YAML_LINE_RE = re.compile(r"[\w-]+:|[ \t#-]|$")


def _frontmatter_names(output: str) -> set[str]:
    """Return the ``name``, in lower case, of each frontmatter in ``output``, also behind ``cat -n`` line numbers.

    A loop or a function can run one read in several folders, so there can be several. A ``name:`` line in the text
    of a skill does not count.
    """
    names: set[str] = set()
    inside = heading = False
    for line in re.sub(r"^[ \t]*\d+[ \t]", "", output, flags=re.MULTILINE).splitlines():
        if line.rstrip().endswith("---"):  # The file before it may not end in a newline.
            inside = True
        elif inside and line.startswith("name:"):
            names.add(line[5:].split(" #")[0].strip(" \t'\"").lower())
        elif not _YAML_LINE_RE.match(line) or (heading and not line.strip()):
            inside = False
        heading = line.startswith("#")  # A comment, unless a blank line follows.
    return names


def _cd_may_have_failed(cmd: str, output: str, one_file: bool) -> bool:
    """Return whether ``cmd`` names a SKILL.md without a folder after a ``cd`` that may not have moved the shell there.

    A ``cd`` joined to the SKILL.md by ``&&`` worked. When ``cmd`` reads several files, one ``cd`` is taken to have
    worked unless ``output`` shows its error: ``cd x; cat SKILL.md; cat y/SKILL.md`` is common.
    """
    trusted = 0 if one_file or _CD_ERROR_RE.search(output) else 1
    cds, joined = 0, True
    for step in _CD_STEP_RE.finditer(cmd):
        if step["cd"]:
            cds, joined = cds + 1, True
        elif not step["skill"]:
            joined = False
        elif not joined and cds > trusted:
            return True
        elif trusted:
            cds = 0
    return False


# Words that open, split or close a group, subshell, compound command or ``[[`` test. The ``;``, ``|``, ``&&`` and
# ``||`` around them may belong to the inner commands, so the pipelines of such a line cannot be told apart.
_GROUP_WORDS = frozenset({"{", "}", "(", ")", "[[", "]]", "do", "done", "then", "else", "elif", "fi", "esac"})


def _strict_serial_prefix(tokens: list[str], invokes: Callable[[str], bool]) -> str:
    """Return the commands joined by ``;`` or ``&&`` before the first invocation, stopping at any other operator."""
    prefix: list[str] = []
    start = 0
    for end, separator in enumerate([*tokens, ";"]):
        if separator not in {";", "&&", "||", "|", "|&", "&"}:
            continue
        command = shlex.join(word.removeprefix(_QUOTED_SYNTAX_MARK) for word in tokens[start:end])
        if invokes(command):
            return " ".join(prefix[:-1])
        # A conditional fallback, pipeline or background job cannot prove sequential order.
        if separator not in {";", "&&"} or (separator == "&&" and command == "false"):
            break
        prefix.extend((command, separator))
        start = end + 1
    return ""


def _serial_prefix(tokens: list[str], invokes: Callable[[str], bool]) -> str:
    """Return the pipelines that finished before the first invocation, preserving cd and assignments.

    A pipeline finishes before the next ``;``, ``&&`` or ``||``. A pipeline on the
    right of ``||``, one run in the background, and the invocation's own pipeline
    may not have finished first, so they are left out. A line with a group or a
    compound command keeps the stricter rule of :func:`_strict_serial_prefix`.
    """
    if _GROUP_WORDS.intersection(tokens):
        return _strict_serial_prefix(tokens, invokes)
    done: list[str] = []  # Pipelines of and-or lists that ended with ";".
    chain: list[str] = []  # Pipelines of the current and-or list that ran.
    pipeline: list[str] = []
    joiner = ";"
    start = 0
    for end, separator in enumerate([*tokens, ";"]):
        if separator not in {";", "&&", "||", "|", "|&", "&"}:
            continue
        pipeline.append(shlex.join(word.removeprefix(_QUOTED_SYNTAX_MARK) for word in tokens[start:end]))
        start = end + 1
        if separator in {"|", "|&"}:
            continue
        commands, pipeline = pipeline, []
        if any(invokes(command) for command in commands):
            # After "||" the script runs only if its own and-or list failed.
            return " ; ".join(done if joiner == "||" else [*done, *chain])
        if separator == "&&" and commands == ["false"]:
            break
        if joiner != "||":
            chain.append(" | ".join(commands))
        if separator == "&":
            chain = []  # The whole and-or list ran in the background.
        elif separator == ";":
            done.extend(chain)
            chain = []
        joiner = separator
    return ""
