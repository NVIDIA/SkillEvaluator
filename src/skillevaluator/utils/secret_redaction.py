# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded redaction helpers for credential findings and CI report evidence."""

from __future__ import annotations

import html
import json
import re
from bisect import bisect_left
from itertools import groupby
from urllib.parse import quote, unquote, urlsplit

SENSITIVE_PII_CATEGORIES = frozenset(
    {
        "database_credentials",
        "jwt_tokens",
        "hardcoded_secrets",
        "webhook_urls",
        "aws_identifiers",
        "github_tokens",
        "private_keys",
    }
)
REDACTED = "[REDACTED]"
REPEATED_REDACTED = re.compile(f"(?:{re.escape(REDACTED)}){{2,}}")
# Snippets can cut a database URL before the "@" that ends its credentials,
# and a short password only matches as a whole value. Mask user:password after
# a database scheme even when the text ends inside it. A bare port is kept.
DATABASE_USERINFO = re.compile(
    r"(?i)\b((?:postgres(?:ql)?|mysql|mariadb|mongodb|rediss?)(?:\+\w+)?://)"
    r"[^\s/?#@:\"'`<>]*:(?:[^\s/?#@\"'`<>]+(?=@)|(?!\d*$)[^\s/?#@\"'`<>]+$)"
)
# A match of the JDBC rule. Its password follows its name, a command-line option or
# a comma, as in getConnection("jdbc:...", "user", "password").
JDBC_MATCH = re.compile(
    r"""(?xi)(?>.*?jdbc:) .*
    (?:(?:passw(?:or)?d|pwd|token|secret)["']?\s{0,9}[=:]\s{0,9}["']?|\s--?[\w-]{0,40}password\s{1,9}["']?|,\s{0,9}["'])
    (?P<password>[^\s&;,"'`]{1,2000})"""
)
# The value in ${DB_PASSWORD:-value}, or ${DB_PASSWORD:value} in Spring. JDBC_MATCH can end before "-".
DEFAULT_VALUE = re.compile(r"(?:\$\{[\w.]+(?::[-=]?|[-=])|[-=])?(.+?)\}+")
# A part of a password that is an ordinary word in other text and in a skill's path,
# such as "password" in "your-password-1" or "YourPassword".
ORDINARY_PART = re.compile("(?!.*[a-z][A-Z])[A-Za-z_-]+")
# So many characters before a JDBC password show where it starts in cut text.
JDBC_CONTEXT = 10
# Elsewhere, a password is cut where a marker follows its first characters, or where the
# line or a quoted text ends after an assignment. A skill's path has neither.
CUT_MARKER = re.compile(r"\s?(?:\.{3}|\u2026|<truncated>)")
ASSIGNED = re.compile(r"""(?i)(?:[=:"'`>]|passw(?:or)?d|pwd|token|secret|bearer|\s-p)\s{0,9}\Z""")


def _split_jdbc(token: str) -> tuple[str, str] | None:
    """Split a match of the JDBC rule into the text before its password and the password."""
    jdbc = JDBC_MATCH.fullmatch(token)
    if not jdbc:
        return None
    default = DEFAULT_VALUE.fullmatch(jdbc["password"])
    start = jdbc.start("password") + (default.start(1) if default else 0)
    return token[:start], default[1] if default else jdbc["password"]


def sensitive_values(category: str, matched: str, line: str = "") -> set[str]:
    """Find literal values to redact without ever emitting them in diagnostics."""
    if category not in SENSITIVE_PII_CATEGORIES or not matched:
        return set()
    values = {matched}
    if category == "hardcoded_secrets":
        values.update(re.findall(r"[\"']([^\"']+)[\"']", matched))
    if category == "database_credentials":
        try:
            parsed = urlsplit(matched)
            if parsed.password:
                values.add(parsed.password)
                values.add(unquote(parsed.password))
        except ValueError:
            pass
        named = re.findall(r"(?i)password\s*=\s*[\"']?([^\s\"';&]+)", line)
        jdbc = _split_jdbc(matched)
        # Of "password=${DB_PASSWORD:-value}", only the value is secret.
        values.update(value for value in named if not (jdbc and value.startswith("${") and matched.endswith(value)))
        # Mask "sa", "postgres" or "1234" only in its match. Elsewhere it is ordinary text,
        # also in a skill's path or a line number, and CI refuses a value below 4.
        if jdbc and not re.fullmatch(r"[a-z]{1,8}|\d{1,7}|.{1,3}", jdbc[1]):
            values.add(jdbc[1])
    if category == "webhook_urls":
        values.add(matched.rsplit("/", 1)[-1])
    return {value for value in values if value}


def _invisible(character: str) -> bool:
    # The Unicode check echoes these characters as U+2423 in line content.
    return not character.isprintable() and character not in " \t\r\n"


def _visible_forms(token: str) -> set[str]:
    """Add the forms another check can echo for a value with invisible characters."""
    if not any(_invisible(character) for character in token):
        return {token}
    visible = "".join(character for character in token if not _invisible(character))
    if len(visible) < 8:
        return {token}
    forms = {token, visible, "".join("\u2423" if _invisible(character) else character for character in token)}
    pieces = ("".join(group) for hidden, group in groupby(token, key=_invisible) if not hidden)
    forms.update(piece for piece in pieces if len(piece) >= 8)
    return forms


def _password_parts(token: str) -> set[str]:
    """Return the parts of a URL password that text can hold when it starts inside the password."""
    if jdbc := _split_jdbc(token):
        password = jdbc[1]
        # Nothing fixed follows a JDBC password. Match its ends and every window of 8 characters.
        parts = {password[-length:] for length in range(8, min(16, len(password)))}
        parts.update(password[start : start + 8] for start in range(len(password) - 7))
        return {part for part in parts if not ORDINARY_PART.fullmatch(part)}
    try:
        password = urlsplit(token).password if "://" in token else None
    except ValueError:
        return set()
    # Upstream text can start inside the password and cut off the scheme, so
    # DATABASE_USERINFO does not match. A password shorter than 16 characters
    # has no partial values, but the "@" after it still marks its end.
    if not password or len(password) >= 16:
        return set()
    return {password[start:] + "@" for start in range(1, len(password) - 7)}


def _shared_length(first: str, second: str) -> int:
    """Count the characters that both texts start with, in few steps also when they are long."""
    low, high = 0, min(len(first), len(second))
    while low < high:
        middle = (low + high + 1) // 2
        if first[:middle] == second[:middle]:
            low = middle
        else:
            high = middle - 1
    return low


def _encoded(value: str) -> tuple[str, ...]:
    """Return the value as the different report formats write it."""
    return (
        value,
        html.escape(value),
        html.escape(value, quote=False),
        json.dumps(value)[1:-1],
        quote(value, safe=""),
        html.escape(value, quote=False).replace("|", "&#124;").replace("`", "&#96;"),
    )


def variants(tokens: set[str]) -> tuple[str, ...]:
    """Include encoded values and truncated parts of credential literals."""
    encoded: set[str] = set()
    pattern_size = 0
    parts = {part for value in tokens for part in _password_parts(value)}
    visible = {form for value in tokens for form in _visible_forms(value)}
    passwords = {jdbc[1] for token in visible if (jdbc := _split_jdbc(token))}
    for token in visible | parts:
        context = (
            # A password part is matched only as a whole value, like a password that has parts.
            token in parts
            or token in passwords
            or "://" in token
            or token.startswith("-----BEGIN ")
            or re.match(r"(?i)^(?:secret|password|passwd|pwd|api[-_]?key|apikey|auth[-_]?token|bearer)\s*[=:]", token)
            # A connection string match holds ordinary words; its password is collected separately.
            or token.lower().endswith("password=")
            or _split_jdbc(token)
        )
        for value in set(_encoded(token)):
            candidates = [value]
            if not context and len(value) >= 16:
                longest_prefix = len(value) if len(value) <= 512 else 64
                candidates.extend(value[:length] for length in range(5, longest_prefix))
                # Upstream text can also start inside a value, or start and end
                # inside it. Match every window of 8 characters and suffixes of 8
                # to 15, so no fragment of 8 or more characters is left.
                candidates.extend(value[-length:] for length in range(8, 16))
                candidates.extend(value[start : start + 8] for start in range(len(value) - 7))
            for candidate in candidates:
                # A part of "REDACTED_PASSWORD" would match inside each marker too.
                if candidate not in encoded and candidate not in REDACTED:
                    pattern_size += len(candidate)
                    if pattern_size > 1024 * 1024:
                        raise ValueError("Credential redaction patterns exceed their limit.")
                    encoded.add(candidate)
    return tuple(sorted((value for value in encoded if value), key=len, reverse=True))


class Redactor:
    """Compile the token set once for efficient, longest-first replacement."""

    def __init__(self, tokens: set[str]) -> None:
        if len(tokens) > 4096 or sum(len(token) for token in tokens) > 256 * 1024:
            raise ValueError("Credential redaction values exceed their limit.")
        # "REDACTED" as a placeholder would match again inside each marker.
        tokens = {token for token in tokens if token not in REDACTED}
        self.tokens = frozenset(tokens)
        # A placeholder password such as "pass" is also a part of longer words,
        # and "passed" is a status in every report. Match it only on its own.
        words = {token for token in tokens if re.fullmatch("[a-z]{1,7}", token)}
        # JDBC passwords, sorted, by the last characters before them and, if they are
        # masked in all text, by their first five.
        self.jdbc: dict[str, list[str]] = {}
        self.jdbc_starts: dict[str, list[str]] = {}
        for token in {form for value in tokens for form in _visible_forms(value)}:
            if jdbc := _split_jdbc(token):
                for before, password in set(zip(_encoded(jdbc[0][-JDBC_CONTEXT:]), _encoded(jdbc[1]), strict=True)):
                    self.jdbc.setdefault(before, []).append(password)
                    if jdbc[1] in tokens and jdbc[1] not in words:
                        self.jdbc_starts.setdefault(password[:5], []).append(password)
        for passwords in (*self.jdbc.values(), *self.jdbc_starts.values()):
            passwords.sort()
        # The letter of a flag ("-ppass") or an escape ("\npass", "%3apass", "\u003apass") is not a part of a word.
        start = r"(?:(?<![a-z])|(?<=[-\\\d][a-z]))"
        self.words = re.compile(f"{start}(?:{'|'.join(sorted(words))})(?![a-z])") if words else None
        values = variants(tokens - words)
        if sum(len(value) for value in values) > 1024 * 1024:
            raise ValueError("Credential redaction patterns exceed their limit.")
        # Group values by first character so that windows starting with any
        # character stay fast to scan. The longest value in a group wins.
        groups: dict[str, list[str]] = {}
        for value in values:
            groups.setdefault(value[0], []).append(re.escape(value[1:]))
        alternatives = (re.escape(first) + "(?:" + "|".join(rest) + ")" for first, rest in groups.items())
        self.pattern = re.compile("|".join(alternatives)) if values else None

    def _jdbc_spans(self, text: str) -> list[tuple[int, int]]:
        """Find JDBC passwords in the text, also where a report cuts the text inside one."""
        spans = []
        for known in (self.jdbc, self.jdbc_starts):
            for size in {len(key) for key in known}:
                for index in range(len(text) - size + 1):
                    if passwords := known.get(text[index : index + size]):
                        start = index + size if known is self.jdbc else index
                        rest = text[start : start + 2000]
                        if rest.startswith(REDACTED):
                            continue
                        # The password that shares the most with the text is next to it in sorted order.
                        place = bisect_left(passwords, rest)
                        near = passwords[max(0, place - 1) : place + 1]
                        length, complete = max((_shared_length(p, rest), rest.startswith(p)) for p in near)
                        end = start + length
                        if complete or (length and (known is self.jdbc or self._is_cut(text, start, end))):
                            spans.append((start, end))
        return spans

    @staticmethod
    def _is_cut(text: str, start: int, end: int) -> bool:
        if CUT_MARKER.match(text, end):
            return True
        return text[end : end + 1] in {"", *"\r\n'\"`"} and bool(ASSIGNED.search(text[max(0, start - 20) : start]))

    def text(self, text: str) -> str:
        if spans := self._jdbc_spans(text):
            # Find the other values in the same text. Masking one value first can
            # change the start of another one, which would then stay readable.
            for pattern in (self.pattern, self.words, DATABASE_USERINFO):
                spans.extend(
                    (match.end(1) if pattern is DATABASE_USERINFO else match.start(), match.end())
                    for match in (pattern.finditer(text) if pattern else ())
                )
            masked, position = [], 0
            for start, end in sorted(spans):
                masked += text[position:start], REDACTED
                position = max(position, end)
            text = "".join(masked) + text[position:]
        if self.pattern:
            # Windows of one value are replaced one at a time; show one marker.
            text = REPEATED_REDACTED.sub(REDACTED, self.pattern.sub(REDACTED, text))
        if self.words:
            text = self.words.sub(REDACTED, text)
        return DATABASE_USERINFO.sub(lambda match: match.group(1) + REDACTED, text)

    def _key_holds_credential(self, key: str) -> bool:
        # Report fields ("generated_at", "_trial_root_name") and policy rules ("SCHEMA.author_format")
        # have fixed names in lower-case words, which can share letters with a
        # credential such as "generate-a-random-secret". Any other key is free text.
        if not re.fullmatch(r"(?:[A-Z_]+\.)?[a-z_][a-z0-9_]*", key):
            return self.text(key) != key
        pieces = self.pattern.findall(key) if self.pattern else []
        return any(piece in self.tokens or not re.fullmatch("[a-z_]+", piece) for piece in pieces)

    def object(self, value: object) -> object:
        if isinstance(value, str):
            return self.text(value)
        if type(value) in {int, float}:
            raw = json.dumps(value, allow_nan=False)
            safe = self.text(raw)
            return safe if safe != raw else value
        if isinstance(value, list):
            return [self.object(item) for item in value]
        if isinstance(value, dict):
            output = {}
            for key, item in value.items():
                if isinstance(key, str) and self._key_holds_credential(key):
                    raise ValueError("Redaction would alter report keys.")
                output[key] = self.object(item)
            return output
        return value
