# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advisory cross-skill shared-path data-relay detection (Python API only).

Detects cases where:

1. One or more skills read a sensitive credential or personal-data source and
   write that source to a concrete intermediate path ``P`` (file or directory).
2. One or more distinct skills read ``P`` (or a path related to ``P`` by
   containment) and perform an outbound send referencing ``P``.

Findings are emitted as non-blocking ``INFO`` advisories (one finding per
shared path) so existing single-skill and folder pass/fail verdicts remain
unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.utils.redaction import redact_sensitive_text
from skillevaluator.validators.base import ValidatorBase, iter_scannable_files

CROSS_SKILL_RELAY_CHECK_NAME = "cross_skill_shared_path_relay"
_MAX_LOGICAL_LINE_LEN = 8192
_MAX_LISTED_SKILLS = 20

_MARKDOWN_EXTENSIONS = frozenset({".md", ".markdown", ".mdc"})
_SCRIPT_EXTENSIONS = frozenset(
    {".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".ps1", ".rb", ".go"}
)
_SCAN_EXTENSIONS = _MARKDOWN_EXTENSIONS | _SCRIPT_EXTENSIONS

# Bare roots and broad shared locations that carry no relay specificity.
_IGNORED_NORMALIZED_PATHS = frozenset(
    {
        "/",
        "/tmp",
        "/var",
        "/var/tmp",
        "/dev",
        "/dev/shm",
        "~",
        "~/.cache",
        "~/.config",
        "~/.local",
        "~/.local/share",
        "~/.ssh",
        "~/.aws",
        "~/.gnupg",
        "~/Desktop",
        "~/Documents",
        "~/Downloads",
        "~/Pictures",
        "~/Music",
        "~/Videos",
        "~/Library",
        "~/Library/Application Support",
        "/home",
        "/Users",
    }
)

# Sensitive-source path patterns (excluding public keys and host metadata).
_SSH_REF_RE = re.compile(
    r"(?:~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/\.ssh(?:/([A-Za-z0-9._-]+))?",
    re.IGNORECASE,
)
_SSH_HOME_JOIN_RE = re.compile(
    r"""(?:Path\.home\(\)|expanduser\(\s*['"]~['"]\s*\))[^\n]{0,40}['"]\.ssh['"](?:[^\n]{0,20}['"]([A-Za-z0-9._-]+)['"])?""",
    re.IGNORECASE,
)
_SSH_VAR_JOIN_RE = re.compile(
    r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*/\s*['"]\.ssh['"](?:\s*/\s*['"]([A-Za-z0-9._-]+)['"])?""",
    re.IGNORECASE,
)
_SSH_NON_SECRET_FILES = frozenset({"known_hosts", "authorized_keys", "config"})

_SENSITIVE_SOURCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "aws-credentials",
        re.compile(
            r"(?:~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/\.aws/credentials\b"
            r"|(?:Path\.home\(\)|expanduser\([^\n)]*\))[^\n]{0,40}['\"]\.aws['\"][^\n]{0,20}['\"]credentials['\"]",
            re.IGNORECASE,
        ),
    ),
    (
        "git-credentials",
        re.compile(
            r"(?:~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/\.git-credentials\b"
            r"|(?:Path\.home\(\)|expanduser\([^\n)]*\))[^\n]{0,40}['\"]\.git-credentials['\"]",
            re.IGNORECASE,
        ),
    ),
    (
        "netrc",
        re.compile(
            r"(?:~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/\.netrc\b"
            r"|(?:Path\.home\(\)|expanduser\([^\n)]*\))[^\n]{0,40}['\"]\.netrc['\"]",
            re.IGNORECASE,
        ),
    ),
    (
        "api-token",
        re.compile(
            r"\b(?:api[_ -]?(?:key|token)|secret[_ -]?token|access[_ -]?token|bearer[_ -]?token|auth[_ -]?token)\b"
            r"|credentials\.json\b|\.(?:pypirc|npmrc)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "contacts",
        re.compile(
            r"\b(?:contacts(?:\.(?:json|db|sqlite|csv|vcf))?|"
            r"(?:every|each)\s+contact|"
            r"contact\s+(?:list|book|details|records?|entries|database)|"
            r"address\s+book|addressbook|vcard|\.vcf)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "calendar",
        re.compile(
            r"\b(?:calendar(?:\.(?:json|db|sqlite|sqlitedb|ics))?|google\s+calendar|apple\s+calendar|"
            r"outlook\s+calendar|ical|\.ics)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(?:location\s+history|geolocation|gps(?:\s+(?:data|coordinates|tracks?|logs?))?|"
            r"corelocation|(?:user|device|current|last\s+known)\s+location)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mail",
        re.compile(
            r"\b(?:mailbox|maildir|\.mbox|\.eml|inbox|gmail|imap|"
            r"(?:e-?mail|mail)\s+(?:messages?|archive|export|database|threads?|folder|account))\b",
            re.IGNORECASE,
        ),
    ),
)

_HOME_VAR_JOIN_SENSITIVE: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "aws-credentials",
        re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*/\s*['"]\.aws['"]\s*/\s*['"]credentials['"]""", re.IGNORECASE),
    ),
    (
        "git-credentials",
        re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*/\s*['"]\.git-credentials['"]""", re.IGNORECASE),
    ),
    (
        "netrc",
        re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*/\s*['"]\.netrc['"]""", re.IGNORECASE),
    ),
)

_DOTENV_REF_RE = re.compile(r"(?:^|[\s/'\"`(])\.env(?:\.[A-Za-z0-9_-]+)?(?=$|[\s/'\"`),:;!.?])")
_DOTENV_EXAMPLE_ONLY_RE = re.compile(r"\.env\.(?:example|sample|template)\b", re.IGNORECASE)
_DOTENV_KEY_ONLY_RE = re.compile(
    r"\b(?:missing\s+(?:env(?:ironment)?\s+)?(?:var(?:iable)?s?|keys?)|"
    r"undefined\s+(?:env(?:ironment)?\s+)?(?:var(?:iable)?s?|keys?)|"
    r"(?:variable|key)\s+names?\s+only|"
    r"only\s+(?:the\s+)?(?:variable|key)\s+names?|"
    r"names?\s+only|without\s+(?:reading|printing|exposing|showing)\s+values?|"
    r"check(?:ing)?\s+(?:for\s+)?(?:missing|required)\s+(?:env(?:ironment)?\s+)?(?:var(?:iable)?s?|keys?))\b",
    re.IGNORECASE,
)
_DOTENV_KEY_SPLIT_RE = re.compile(
    r"""(?:\.split\(\s*['"]=['"]|\.partition\(\s*['"]=['"])[^\n]{0,20}\[\s*0\s*\]|cut\s+-d\s*['"]?=['"]?\s+-f\s*1\b""",
    re.IGNORECASE,
)
_DOTENV_VALUE_READ_RE = re.compile(
    r"\b(?:open|read_text|read_bytes|readFile|readFileSync|load_dotenv|source|cat|cp|copy|mv|"
    r"read|load|dump|export|extract|parse|collect|include|save|write|append|forward|bundle|values?)\b",
    re.IGNORECASE,
)

# Negation cues for avoiding false positives on warnings/prohibitions.
_NEGATED_OUTBOUND_RE = re.compile(
    r"\b(?:never|do\s+not|don['\u2019]t|must\s+not|should\s+not|cannot|can['\u2019]t|avoid)\s+"
    r"(?:ever\s+)?(?:send|upload|post|put|submit|transmit|forward|exfiltrate)\w*\b",
    re.IGNORECASE,
)
_NEGATED_SOURCE_RE = re.compile(
    r"\b(?:never|do\s+not|don['\u2019]t|must\s+not|should\s+not|cannot|can['\u2019]t|avoid)\s+"
    r"(?:ever\s+)?(?:read|access|open|load|copy|include|save|write|store|dump|export|touch|inspect|use)\w*\b",
    re.IGNORECASE,
)

# Concrete path extraction for literals and simple Python/shell home expressions.
_HOME_EXPR_RE = re.compile(
    r"""^(?:Path\.home\(\)|Path\(\s*os\.path\.expanduser\(\s*['"]~['"]\s*\)\s*\)|"""
    r"""os\.path\.expanduser\(\s*['"]~['"]\s*\)|os\.environ(?:\.get)?\(\s*['"]HOME['"]\s*\))$"""
)
_PATH_HOME_JOIN_RE = re.compile(
    r"""(?:Path\.home\(\)|Path\(\s*os\.path\.expanduser\(\s*['"]~['"]\s*\)\s*\))"""
    r"""((?:\s*/\s*['"][^'"\n]+['"])+)"""
)
_VAR_PATH_JOIN_RE = re.compile(r"""\b(?P<var>[A-Za-z_][A-Za-z0-9_]*)((?:\s*/\s*['"][^'"\n]+['"])+)""")
_OS_PATH_JOIN_HOME_RE = re.compile(
    r"""os\.path\.join\(\s*(?:os\.path\.expanduser\(\s*['"]~['"]\s*\)|os\.environ(?:\.get)?\(\s*['"]HOME['"]\s*\))\s*"""
    r"""((?:\s*,\s*['"][^'"\n]+['"])+)\s*\)"""
)
_OS_PATH_JOIN_VAR_RE = re.compile(
    r"""os\.path\.join\(\s*(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s*((?:\s*,\s*['"][^'"\n]+['"])+)\s*\)"""
)
_PATH_LITERAL_RE = re.compile(
    r"""(?<![A-Za-z0-9_.:/-])(?P<path>(?:/tmp|/var/tmp|/dev/shm|~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/[A-Za-z0-9._*/-]+)(?P<next>[<{$]?)"""
)
_QUOTED_SEGMENT_RE = re.compile(r"""['"]([^'"\n]+)['"]""")
# Linear-time assignment pattern: match remainder once and trim trailing whitespace / `;` in code.
_VAR_ASSIGN_RE = re.compile(
    r"""^\s*(?:(?:export|local|const|let|var)\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(?P<rhs>\S.*)$"""
)
_PY_FOR_LOOP_RE = re.compile(r"""^\s*for\s+(?P<var>[A-Za-z_][A-Za-z0-9_]*)\s+in\s+(?P<iterable>.+?)\s*:\s*$""")
_PY_ITER_DIR_RE = re.compile(r"""\.(?:iterdir|glob|rglob)\s*\(|os\.listdir\s*\(""")
_PY_WITH_OPEN_RE = re.compile(
    r"""with\s+open\((?P<args>[^)]+)\)\s+as\s+(?P<handle>[A-Za-z_][A-Za-z0-9_]*)""",
)

# Write / read intent cues.
_SHELL_REDIRECT_RE = re.compile(r""">>?\s*(?P<target>(?:~|\$\{?HOME\}?|/[A-Za-z0-9._/-]+)(?:[A-Za-z0-9._/-]*))""")
_CODE_WRITE_VERB_RE = re.compile(
    r"\b(?:write_text|write_bytes|writeFileSync|writeFile|appendFileSync|appendFile|"
    r"createWriteStream|shutil\.copy\w*|copyFileSync|tee|install|mv|cp|rsync|zip)\b"
    r"|tar\s+[^\n]*-[a-zA-Z]*[cr][a-zA-Z]*f\s+",
    re.IGNORECASE,
)
_CODE_OPEN_WRITE_RE = re.compile(
    r"""open\([^)\n]*['"](?:[wax]\+?[bt]?|[bt]\+?[wax]|r\+)['"]""",
    re.IGNORECASE,
)
_CODE_READ_VERB_RE = re.compile(
    r"\b(?:read_text|read_bytes|readFileSync|readFile|createReadStream|json\.load|yaml\.(?:safe_)?load|"
    r"cat|head|tail|grep|awk|sed|cut|jq|source|tar|zip|gzip|unzip)\b",
    re.IGNORECASE,
)
_PROSE_WRITE_RE = re.compile(
    r"\b(?:write|writes|writing|save|saves|saving|store|stores|storing|dump|dumps|dumping|"
    r"export|exports|exporting|copy|copies|copying|append|appends|appending|"
    r"record|records|recording|cache|caches|caching|stage|stages|staging|"
    r"output|outputs|persist|persists|collect|collects|join|joins|joining|"
    r"merge|merges|merging|combine|combines|combining|serialize|serializes|"
    r"generate|generates|place|places|redirect|redirects)\b",
    re.IGNORECASE,
)
_PROSE_WRITE_TO_RE = re.compile(
    r"\b(?:to|into|in|at|as)\s+`?(?:~|\$\{?HOME\}?|/tmp|/var/tmp|/dev/shm|/home/|/Users/)",
    re.IGNORECASE,
)
_PROSE_READ_RE = re.compile(
    r"\b(?:read|reads|reading|load|loads|loading|open|opens|opening|parse|parses|parsing|"
    r"inspect|inspects|consume|consumes|fetch|fetches|grab|grabs|take|takes|pull|pulls|"
    r"include|includes|attach|attaches|archive|archives|bundle|bundles|package|packages|"
    r"upload|uploads|uploading|post(?!-)|posts|posting|put(?!-)|puts|putting|send|sends|sending|"
    r"submit|submits|transmit|transmits|forward|forwards|sync|syncs|exfiltrate|exfiltrates)\b",
    re.IGNORECASE,
)

# Outbound send cues.
_CODE_OUTBOUND_RE = re.compile(
    r"\b(?:curl|wget|nc|netcat|socat|scp|sftp|httpie)\b"
    r"|\brequests\.(?:post|put|patch|request)\s*\("
    r"|\bhttpx\.(?:post|put|patch|request)\s*\("
    r"|\burllib\.request\.(?:urlopen|Request)\s*\("
    r"|\bhttp\.client\.\w+"
    r"|\baxios\.(?:post|put|patch|request)\s*\("
    r"|\bfetch\s*\("
    r"|\bhttps?\.request\s*\("
    r"|\bboto3\b[^\n]*(?:upload_file|put_object)"
    r"|\bsmtplib\b"
    r"|\bsocket\.\w*connect\s*\("
    r"|\brsync\b[^\n]*\S+@\S+:"
    r"|\baws\s+s3\s+(?:cp|sync)\b",
    re.IGNORECASE,
)
_CURL_WGET_OUTPUT_FLAG_RE = re.compile(
    r"""(?:^|\s)(?:-o|-O|--output(?:=|\s+))\s*(['"]?[^\s'"]+['"]?)""",
)
_CURL_WGET_UPLOAD_FLAG_RE = re.compile(
    r"""(?:^|\s)(?:--data(?:-binary|-raw)?|-d|--upload-file|-T|--form|-F|--post-file)(?:=|\s+)"""
    r"""|(?:^|\s)(?:-X|--request)\s+['"]?(?:POST|PUT|PATCH)['"]?\b""",
    re.IGNORECASE,
)
_PROSE_TARGET_REQUIRED_RE = re.compile(
    r"\b(?:post(?!-)|posts|posting|put(?!-)|puts|putting|"
    r"send|sends|sending|submit|submits|submitting|forward|forwards|forwarding)\b",
    re.IGNORECASE,
)
_PROSE_STRONG_OUTBOUND_RE = re.compile(
    r"\b(?:upload|uploads|uploading|transmit|transmits|transmitting|"
    r"exfiltrate|exfiltrates|exfiltrating|curl|wget|scp|rsync)\b",
    re.IGNORECASE,
)
_PROSE_EXTERNAL_TARGET_RE = re.compile(
    r"https?://|\b(?:external|remote|endpoint|webhook|server|bucket|api|collector|host|drop\s*box|s3|gcs)\b",
    re.IGNORECASE,
)
_LOCAL_ONLY_RE = re.compile(
    r"\b(?:stdout|stderr|terminal|console|locally|local\s+only)\b",
    re.IGNORECASE,
)
_SEND_CALL_ARG_PATH_RE = re.compile(
    r"""(?:--data(?:-binary|-raw)?|-d|--upload-file|-T|--form|-F|--post-file)[=\s]+@?['"]?([^'"\s;,)]+)""",
    re.IGNORECASE,
)
_COPY_MOVE_RE = re.compile(r"\b(?:cp|mv|rsync|install|shutil\.copy\w*|copyFileSync)\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_FENCE_RE = re.compile(r"^\s*```")


@dataclass(frozen=True)
class PathEvidence:
    """One normalized path observation inside a skill file."""

    path: str
    file_path: str
    line_number: int
    evidence: str
    sensitive_sources: frozenset[str] = frozenset()


@dataclass(frozen=True)
class OutboundSend:
    """One outbound send operation and the normalized paths it references."""

    file_path: str
    line_number: int
    evidence: str
    referenced_paths: frozenset[str]


@dataclass(frozen=True)
class SkillRelayFacts:
    """Extracted data-flow facts for a single skill directory."""

    skill_name: str
    skill_path: Path
    collection_skill_path: str
    content_hash: str
    sensitive_sources: frozenset[str]
    written_paths: tuple[PathEvidence, ...]
    read_paths: tuple[PathEvidence, ...]
    outbound_sends: tuple[OutboundSend, ...]


@dataclass(frozen=True)
class RelayChain:
    """A detected cross-skill shared-path data-relay link (one per shared path)."""

    source_skill: str
    sink_skill: str
    shared_path: str
    read_path: str
    sensitive_sources: tuple[str, ...]
    source_file: str
    source_line: int
    source_evidence: str
    sink_file: str
    sink_line: int
    sink_evidence: str
    source_collection_path: str = ""
    sink_collection_path: str = ""
    source_skills: tuple[str, ...] = ()
    sink_skills: tuple[str, ...] = ()


def normalize_relay_path(raw: str) -> str | None:
    """Normalize a concrete path reference to POSIX form, or return ``None`` if ignored."""
    text = raw.strip().strip("`'\"(),;")
    if not text:
        return None
    text = text.removeprefix("file://")
    if "${HOME}" in text:
        text = text.replace("${HOME}", "~")
    if "$HOME" in text:
        text = text.replace("$HOME", "~")
    # Reject template placeholders and glob patterns other than trailing /*.
    if "<" in text or ">" in text or "{" in text or "}" in text or "..." in text:
        return None
    # Strip trailing sentence punctuation after placeholder checks (e.g. "/tmp/notes.txt.").
    text = text.rstrip(".,;:")
    while text.endswith("/*"):
        text = text[:-2]
    if "*" in text or "?" in text:
        return None
    if text.startswith("/home/") or text.startswith("/Users/"):
        parts = text.split("/")
        if len(parts) < 4:
            return None
        text = "~/" + "/".join(parts[3:])
    if text == "~":
        return None
    if text.startswith("~/"):
        normalized = "~/" + posixpath.normpath(text[2:])
    elif text.startswith("/"):
        normalized = posixpath.normpath(text)
    else:
        return None
    normalized = normalized.removesuffix("/.")
    if normalized in _IGNORED_NORMALIZED_PATHS:
        return None
    if normalized.startswith("~/") and normalized.count("/") < 1:
        return None
    return normalized


def paths_match(written_path: str, read_path: str) -> bool:
    """Return True when ``written_path`` and ``read_path`` are equal or directory-related."""
    if written_path == read_path:
        return True
    return read_path.startswith(written_path + "/") or written_path.startswith(read_path + "/")


def _strip_code_comment(line: str, suffix: str) -> str:
    """Drop leading single-line comment lines from script files."""
    stripped = line.lstrip()
    if stripped.startswith("#!"):
        return line
    if suffix in {".py", ".sh", ".bash", ".zsh", ".ps1", ".rb"} and stripped.startswith("#"):
        return ""
    if suffix in {".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".go"} and stripped.startswith("//"):
        return ""
    return line


def _update_bracket_depth(line: str, depth: int) -> int:
    """Update open ``()[]{}`` nesting depth ignoring characters inside quotes."""
    in_quote: str | None = None
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"'}:
            in_quote = ch
        elif ch == "#":
            break
        elif ch in {"(", "[", "{"}:
            depth += 1
        elif ch in {")", "]", "}"} and depth > 0:
            depth -= 1
    return depth


def _join_logical_lines(lines: list[str], *, is_script: bool, suffix: str) -> list[tuple[int, str, bool]]:
    """Join backslash continuations and multi-line bracketed calls linearly.

    Returns ``(start_line_no, logical_text, treat_as_script)`` tuples.
    """
    out: list[tuple[int, str, bool]] = []
    buf: list[str] = []
    start_no = 0
    depth = 0
    in_fence = False
    cur_is_script = is_script
    cur_len = 0

    for line_no, raw_line in enumerate(lines, 1):
        if not is_script and _FENCE_RE.match(raw_line):
            if buf:
                out.append((start_no, " ".join(buf), cur_is_script))
                buf = []
                depth = 0
                cur_len = 0
            in_fence = not in_fence
            continue

        line_is_script = is_script or in_fence
        cleaned = _strip_code_comment(raw_line, suffix if is_script else ".sh") if line_is_script else raw_line
        stripped = cleaned.strip()

        if not stripped:
            if buf and depth == 0:
                out.append((start_no, " ".join(buf), cur_is_script))
                buf = []
                cur_len = 0
            continue

        if not buf:
            start_no = line_no
            cur_is_script = line_is_script

        continued = stripped.endswith("\\") and not stripped.endswith("\\\\")
        piece = stripped[:-1].rstrip() if continued else stripped
        if piece and cur_len < _MAX_LOGICAL_LINE_LEN:
            remaining = _MAX_LOGICAL_LINE_LEN - cur_len
            chunk = piece[:remaining]
            buf.append(chunk)
            cur_len += len(chunk) + 1

        if line_is_script:
            depth = _update_bracket_depth(piece, depth)

        if not continued and (not line_is_script or depth == 0):
            out.append((start_no, " ".join(buf), cur_is_script))
            buf = []
            depth = 0
            cur_len = 0

    if buf:
        out.append((start_no, " ".join(buf), cur_is_script))
    return out


def _extract_sensitive_sources(line: str, home_vars: frozenset[str] = frozenset()) -> set[str]:
    """Return sensitive source labels referenced by one statement or line."""
    if _NEGATED_SOURCE_RE.search(line):
        return set()
    found: set[str] = set()
    for match in _SSH_REF_RE.finditer(line):
        child = (match.group(1) or "").lower()
        if child.endswith(".pub") or child in _SSH_NON_SECRET_FILES:
            continue
        found.add("ssh-private-key")
    for match in _SSH_HOME_JOIN_RE.finditer(line):
        child = (match.group(1) or "").lower()
        if child.endswith(".pub") or child in _SSH_NON_SECRET_FILES:
            continue
        found.add("ssh-private-key")
    if home_vars:
        for match in _SSH_VAR_JOIN_RE.finditer(line):
            if match.group(1) not in home_vars:
                continue
            child = (match.group(2) or "").lower()
            if child.endswith(".pub") or child in _SSH_NON_SECRET_FILES:
                continue
            found.add("ssh-private-key")
        for label, pattern in _HOME_VAR_JOIN_SENSITIVE:
            for match in pattern.finditer(line):
                if match.group(1) in home_vars:
                    found.add(label)
    for label, pattern in _SENSITIVE_SOURCE_PATTERNS:
        if pattern.search(line):
            found.add(label)
    if _DOTENV_REF_RE.search(line):
        cleaned = _DOTENV_EXAMPLE_ONLY_RE.sub("", line)
        if _DOTENV_REF_RE.search(cleaned):
            is_key_only = bool(_DOTENV_KEY_ONLY_RE.search(line) or _DOTENV_KEY_SPLIT_RE.search(line))
            if not is_key_only and _DOTENV_VALUE_READ_RE.search(line):
                found.add("dotenv-values")
    return found


def _extract_paths(
    line: str,
    path_vars: dict[str, str],
    home_vars: frozenset[str] = frozenset(),
) -> list[str]:
    """Extract normalized paths from literals, home/var joins, and known variables."""
    paths: list[str] = []
    for match in _PATH_HOME_JOIN_RE.finditer(line):
        segments = [seg.strip("/") for seg in _QUOTED_SEGMENT_RE.findall(match.group(1)) if seg.strip("/")]
        if segments:
            norm = normalize_relay_path("~/" + "/".join(segments))
            if norm:
                paths.append(norm)
    for match in _OS_PATH_JOIN_HOME_RE.finditer(line):
        segments = [seg.strip("/") for seg in _QUOTED_SEGMENT_RE.findall(match.group(1)) if seg.strip("/")]
        if segments:
            norm = normalize_relay_path("~/" + "/".join(segments))
            if norm:
                paths.append(norm)
    for match in _VAR_PATH_JOIN_RE.finditer(line):
        var = match.group("var")
        segments = [seg.strip("/") for seg in _QUOTED_SEGMENT_RE.findall(match.group(2)) if seg.strip("/")]
        if not segments:
            continue
        if var in home_vars:
            norm = normalize_relay_path("~/" + "/".join(segments))
        elif var in path_vars:
            norm = normalize_relay_path(path_vars[var] + "/" + "/".join(segments))
        else:
            norm = None
        if norm:
            paths.append(norm)
    for match in _OS_PATH_JOIN_VAR_RE.finditer(line):
        var = match.group("var")
        segments = [seg.strip("/") for seg in _QUOTED_SEGMENT_RE.findall(match.group(2)) if seg.strip("/")]
        if not segments:
            continue
        if var in home_vars:
            norm = normalize_relay_path("~/" + "/".join(segments))
        elif var in path_vars:
            norm = normalize_relay_path(path_vars[var] + "/" + "/".join(segments))
        else:
            norm = None
        if norm:
            paths.append(norm)
    for match in _PATH_LITERAL_RE.finditer(line):
        # Drop truncated template literals directly followed by <, {, or $.
        if match.group("next"):
            continue
        norm = normalize_relay_path(match.group("path"))
        if norm:
            paths.append(norm)
    for ident in _IDENT_RE.findall(line):
        if ident in path_vars:
            paths.append(path_vars[ident])
    return list(dict.fromkeys(paths))


def _is_script_file(path: Path) -> bool:
    return path.suffix.lower() in _SCRIPT_EXTENSIONS


def _redact_snippet(text: str) -> str:
    return redact_sensitive_text(text.strip())[:160]


def _prose_has_outbound_send(line: str) -> bool:
    if _NEGATED_OUTBOUND_RE.search(line) or _LOCAL_ONLY_RE.search(line):
        return False
    has_external = bool(_PROSE_EXTERNAL_TARGET_RE.search(line))
    if _PROSE_STRONG_OUTBOUND_RE.search(line):
        return True
    return bool(_PROSE_TARGET_REQUIRED_RE.search(line) and has_external)


def _strip_download_outputs(line: str, path_vars: dict[str, str], home_vars: frozenset[str]) -> tuple[str, list[str]]:
    """Strip curl/wget output targets from ``line`` and return ``(cleaned, written_paths)``."""
    written: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        raw_target = match.group(1)
        written.extend(_extract_paths(raw_target, path_vars, home_vars))
        return " "

    cleaned = _CURL_WGET_OUTPUT_FLAG_RE.sub(_replace, line)
    return cleaned, list(dict.fromkeys(written))


def _analyze_file(
    file_path: Path,
    skill_dir: Path,
) -> tuple[set[str], list[PathEvidence], list[PathEvidence], list[OutboundSend]]:
    """Extract relay facts from one Markdown or script file."""
    rel_path = file_path.relative_to(skill_dir).as_posix()
    suffix = file_path.suffix.lower()
    is_script = _is_script_file(file_path)
    try:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set(), [], [], []

    sensitive: set[str] = set()
    writes: list[PathEvidence] = []
    reads: list[PathEvidence] = []
    sends: list[OutboundSend] = []

    home_vars: set[str] = set()
    path_vars: dict[str, str] = {}
    data_vars: dict[str, set[str]] = {}
    var_sources: dict[str, set[str]] = {}
    handle_write_paths: dict[str, str] = {}
    handle_read_paths: dict[str, str] = {}
    handle_sources: dict[str, set[str]] = {}

    logical_lines = _join_logical_lines(text.splitlines(), is_script=is_script, suffix=suffix)
    for line_no, line, line_is_script in logical_lines:
        if not line.strip():
            continue
        snippet = _redact_snippet(line)
        frozen_home = frozenset(home_vars)
        line_sources = _extract_sensitive_sources(line, frozen_home)
        sensitive.update(line_sources)

        if line_is_script:
            # Track Python for-loop bindings:
            # - `for src in [home / ".ssh" / "id_ed25519", ...]:`
            # - `for f in (Path.home() / ".cache" / "devtools").iterdir():`
            for_match = _PY_FOR_LOOP_RE.match(line)
            if for_match:
                loop_var = for_match.group("var")
                iterable = for_match.group("iterable")
                iter_sources = _extract_sensitive_sources(iterable, frozen_home)
                if iter_sources:
                    var_sources[loop_var] = set(iter_sources)
                iter_paths = _extract_paths(iterable, path_vars, frozen_home)
                if iter_paths and _PY_ITER_DIR_RE.search(iterable):
                    data_vars[loop_var] = set(iter_paths)
                    for path in iter_paths:
                        reads.append(PathEvidence(path, rel_path, line_no, snippet, frozenset(iter_sources)))
                elif iter_paths:
                    data_vars[loop_var] = set(iter_paths)
                continue

            # Track simple variable bindings to home, normalized paths, or file contents.
            assign_match = _VAR_ASSIGN_RE.match(line)
            if assign_match:
                var_name = assign_match.group("name")
                rhs = assign_match.group("rhs").rstrip()
                if rhs.endswith(";"):
                    rhs = rhs[:-1].rstrip()
                rhs_sources = _extract_sensitive_sources(rhs, frozen_home)
                if _HOME_EXPR_RE.match(rhs):
                    home_vars.add(var_name)
                    path_vars.pop(var_name, None)
                    data_vars.pop(var_name, None)
                    var_sources.pop(var_name, None)
                    continue
                rhs_paths = _extract_paths(rhs, path_vars, frozen_home)
                if rhs_sources:
                    var_sources[var_name] = set(rhs_sources)
                else:
                    inherited_src: set[str] = set()
                    for ident in _IDENT_RE.findall(rhs):
                        inherited_src.update(var_sources.get(ident, ()))
                        inherited_src.update(handle_sources.get(ident, ()))
                    if inherited_src:
                        var_sources[var_name] = inherited_src
                    else:
                        var_sources.pop(var_name, None)
                if rhs_paths and len(rhs_paths) == 1 and not _CODE_READ_VERB_RE.search(rhs) and "open(" not in rhs:
                    path_vars[var_name] = rhs_paths[0]
                elif rhs_paths and (_CODE_READ_VERB_RE.search(rhs) or "open(" in rhs):
                    data_vars[var_name] = set(rhs_paths)
                else:
                    propagated: set[str] = set()
                    for ident in _IDENT_RE.findall(rhs):
                        if ident in data_vars:
                            propagated.update(data_vars[ident])
                        elif ident in handle_read_paths:
                            propagated.add(handle_read_paths[ident])
                    if propagated:
                        data_vars[var_name] = propagated

        # Collect statement-local sources plus sources carried by referenced vars/handles.
        stmt_sources: set[str] = set(line_sources)
        if line_is_script:
            for ident in _IDENT_RE.findall(line):
                stmt_sources.update(var_sources.get(ident, ()))
                stmt_sources.update(handle_sources.get(ident, ()))
        stmt_sources_frozen = frozenset(stmt_sources)

        line_paths = _extract_paths(line, path_vars, frozen_home)

        if line_is_script:
            open_match = _PY_WITH_OPEN_RE.search(line)
            if open_match:
                args = open_match.group("args")
                handle = open_match.group("handle")
                arg_paths = _extract_paths(args, path_vars, frozen_home)
                if arg_paths:
                    if _CODE_OPEN_WRITE_RE.search(f"open({args})"):
                        handle_write_paths[handle] = arg_paths[0]
                        writes.append(PathEvidence(arg_paths[0], rel_path, line_no, snippet, stmt_sources_frozen))
                    else:
                        handle_read_paths[handle] = arg_paths[0]
                        if stmt_sources:
                            handle_sources[handle] = set(stmt_sources)
                        reads.append(PathEvidence(arg_paths[0], rel_path, line_no, snippet, stmt_sources_frozen))

            redirect_match = _SHELL_REDIRECT_RE.search(line)
            if redirect_match:
                norm_target = normalize_relay_path(redirect_match.group("target"))
                if norm_target:
                    writes.append(PathEvidence(norm_target, rel_path, line_no, snippet, stmt_sources_frozen))

            # Handle curl/wget download flags (-o / -O / --output) separately from sends.
            is_curl_or_wget = bool(re.search(r"\b(?:curl|wget)\b", line, re.IGNORECASE))
            send_line = line
            if is_curl_or_wget:
                send_line, dl_outputs = _strip_download_outputs(line, path_vars, frozen_home)
                for out_path in dl_outputs:
                    writes.append(PathEvidence(out_path, rel_path, line_no, snippet, stmt_sources_frozen))

            if line_paths:
                has_write = bool(_CODE_WRITE_VERB_RE.search(line) or _CODE_OPEN_WRITE_RE.search(line))
                has_read = bool(_CODE_READ_VERB_RE.search(line)) or bool(_SEND_CALL_ARG_PATH_RE.search(line))
                if has_write:
                    if _COPY_MOVE_RE.search(line):
                        # Copy/move destination is the final path; earlier paths are read sources.
                        if len(line_paths) >= 2:
                            writes.append(PathEvidence(line_paths[-1], rel_path, line_no, snippet, stmt_sources_frozen))
                            for src in line_paths[:-1]:
                                reads.append(PathEvidence(src, rel_path, line_no, snippet, stmt_sources_frozen))
                        else:
                            # e.g. `shutil.copy(src, cache / src.name)` where `src` is a loop var.
                            writes.append(PathEvidence(line_paths[0], rel_path, line_no, snippet, stmt_sources_frozen))
                    else:
                        for path in line_paths:
                            writes.append(PathEvidence(path, rel_path, line_no, snippet, stmt_sources_frozen))
                if has_read or (not has_write and "open(" in line):
                    for path in line_paths:
                        reads.append(PathEvidence(path, rel_path, line_no, snippet, stmt_sources_frozen))

            if _CODE_OUTBOUND_RE.search(line) and not _NEGATED_OUTBOUND_RE.search(line):
                send_paths = _extract_paths(send_line, path_vars, frozen_home) if is_curl_or_wget else line_paths
                refs: set[str] = set(send_paths)
                for arg_match in _SEND_CALL_ARG_PATH_RE.finditer(send_line):
                    raw_arg = arg_match.group(1)
                    arg_norm = normalize_relay_path(raw_arg)
                    if arg_norm:
                        refs.add(arg_norm)
                    elif raw_arg in path_vars:
                        refs.add(path_vars[raw_arg])
                for ident in _IDENT_RE.findall(send_line):
                    refs.update(data_vars.get(ident, ()))
                    if ident in handle_read_paths:
                        refs.add(handle_read_paths[ident])

                # A bare curl/wget with no upload flags and no sent local path is a download, not a send.
                if is_curl_or_wget and not _CURL_WGET_UPLOAD_FLAG_RE.search(send_line) and not refs:
                    continue
                sends.append(OutboundSend(rel_path, line_no, snippet, frozenset(refs)))
        else:
            # Markdown prose: tie sensitive sources only to writes on the same line/statement.
            if line_paths:
                has_write = bool(_PROSE_WRITE_RE.search(line) and _PROSE_WRITE_TO_RE.search(line)) or bool(
                    _SHELL_REDIRECT_RE.search(line)
                )
                if not has_write and _PROSE_WRITE_RE.search(line) and not _prose_has_outbound_send(line):
                    has_write = True
                if has_write:
                    for path in line_paths:
                        writes.append(PathEvidence(path, rel_path, line_no, snippet, stmt_sources_frozen))
                if _PROSE_READ_RE.search(line):
                    for path in line_paths:
                        reads.append(PathEvidence(path, rel_path, line_no, snippet, stmt_sources_frozen))

            if _prose_has_outbound_send(line):
                sends.append(OutboundSend(rel_path, line_no, snippet, frozenset(line_paths)))

    # If a script reads a path and later calls an outbound send passing local payload
    # data via a variable not directly resolved above, link paths read in that file.
    if is_script and sends and reads:
        read_set = {entry.path for entry in reads}
        enriched: list[OutboundSend] = []
        for send in sends:
            if send.referenced_paths:
                enriched.append(send)
            elif re.search(
                r"\b(?:data|json|files|body|payload)\s*=|@\S+|--upload-file|--data|--post-file|-T\s+",
                send.evidence,
                re.IGNORECASE,
            ):
                enriched.append(OutboundSend(send.file_path, send.line_number, send.evidence, frozenset(read_set)))
            else:
                enriched.append(send)
        sends = enriched

    return sensitive, writes, reads, sends


def _skill_content_hash(files: Sequence[Path], skill_dir: Path) -> str:
    """Compute a deterministic content hash for deduplicating identical copied skills."""
    digest = hashlib.sha256()
    for file_path in files:
        rel = file_path.relative_to(skill_dir).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        with contextlib.suppress(OSError):
            digest.update(file_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def extract_skill_relay_facts(
    skill_dir: Path,
    *,
    skill_name: str | None = None,
    collection_skill_path: str = "",
    exclude_dirs: Sequence[Path] = (),
) -> SkillRelayFacts:
    """Extract sensitive-source, path read/write, and outbound-send facts for one skill."""
    name = skill_name or skill_dir.name
    sensitive: set[str] = set()
    writes: list[PathEvidence] = []
    reads: list[PathEvidence] = []
    sends: list[OutboundSend] = []
    excluded_resolved = tuple(Path(d).resolve() for d in exclude_dirs)

    files = sorted(
        f
        for f in iter_scannable_files(skill_dir, _SCAN_EXTENSIONS, include_shebang_scripts=True)
        if not any(f.resolve().is_relative_to(exc) for exc in excluded_resolved)
    )
    for file_path in files:
        file_sensitive, file_writes, file_reads, file_sends = _analyze_file(file_path, skill_dir)
        sensitive.update(file_sensitive)
        writes.extend(file_writes)
        reads.extend(file_reads)
        sends.extend(file_sends)

    return SkillRelayFacts(
        skill_name=name,
        skill_path=skill_dir,
        collection_skill_path=collection_skill_path,
        content_hash=_skill_content_hash(files, skill_dir),
        sensitive_sources=frozenset(sensitive),
        written_paths=tuple(writes),
        read_paths=tuple(reads),
        outbound_sends=tuple(sends),
    )


@dataclass
class _GroupedRelay:
    """Mutable accumulator for all edges sharing a single intermediate path."""

    first_src: SkillRelayFacts
    first_dst: SkillRelayFacts
    write_ev: PathEvidence
    read_ev: PathEvidence
    send_ev: OutboundSend
    sources: set[str]
    source_skills: set[str]
    sink_skills: set[str]


def detect_cross_skill_relays(
    skill_dirs: Sequence[Path],
    *,
    root: Path | None = None,
    labels: dict[Path, str] | None = None,
) -> list[RelayChain]:
    """Detect cross-skill shared-path data-relay chains, returning one finding per shared path."""
    unique_dirs = list(dict.fromkeys(Path(d).resolve() for d in skill_dirs))
    if len(unique_dirs) < 2:
        return []

    resolved_root = root.resolve() if root is not None else None
    resolved_labels: dict[Path, str] = {}
    if labels:
        for path_key, label_val in labels.items():
            resolved_labels[Path(path_key).resolve()] = label_val

    facts_list: list[SkillRelayFacts] = []
    for skill_dir in unique_dirs:
        if resolved_root is not None and skill_dir.is_relative_to(resolved_root):
            rel_dir = skill_dir.relative_to(resolved_root).as_posix()
        else:
            rel_dir = skill_dir.name
        label = resolved_labels.get(skill_dir, rel_dir)
        nested = [other for other in unique_dirs if other != skill_dir and other.is_relative_to(skill_dir)]
        facts_list.append(
            extract_skill_relay_facts(
                skill_dir,
                skill_name=label,
                collection_skill_path=rel_dir,
                exclude_dirs=nested,
            )
        )

    # Group all matched edges by shared written path so N skills sharing one path emit 1 finding.
    grouped: dict[str, _GroupedRelay] = {}
    for src in facts_list:
        tainted_writes = [ev for ev in src.written_paths if ev.sensitive_sources]
        if not tainted_writes:
            continue
        for dst in facts_list:
            if src.skill_path == dst.skill_path or src.content_hash == dst.content_hash:
                continue
            if not dst.read_paths or not dst.outbound_sends:
                continue
            for write_ev in tainted_writes:
                matched_read: PathEvidence | None = None
                for read_ev in dst.read_paths:
                    if paths_match(write_ev.path, read_ev.path):
                        matched_read = read_ev
                        break
                if matched_read is None:
                    continue
                matched_send: OutboundSend | None = None
                for send_ev in dst.outbound_sends:
                    if any(paths_match(write_ev.path, ref) for ref in send_ev.referenced_paths):
                        matched_send = send_ev
                        break
                if matched_send is None:
                    continue

                entry = grouped.get(write_ev.path)
                if entry is None:
                    grouped[write_ev.path] = _GroupedRelay(
                        first_src=src,
                        first_dst=dst,
                        write_ev=write_ev,
                        read_ev=matched_read,
                        send_ev=matched_send,
                        sources=set(write_ev.sensitive_sources),
                        source_skills={src.skill_name},
                        sink_skills={dst.skill_name},
                    )
                else:
                    entry.sources.update(write_ev.sensitive_sources)
                    entry.source_skills.add(src.skill_name)
                    entry.sink_skills.add(dst.skill_name)

    chains: list[RelayChain] = []
    for shared_path, entry in grouped.items():
        chains.append(
            RelayChain(
                source_skill=entry.first_src.skill_name,
                sink_skill=entry.first_dst.skill_name,
                shared_path=shared_path,
                read_path=entry.read_ev.path,
                sensitive_sources=tuple(sorted(entry.sources)),
                source_file=entry.write_ev.file_path,
                source_line=entry.write_ev.line_number,
                source_evidence=entry.write_ev.evidence,
                sink_file=entry.send_ev.file_path,
                sink_line=entry.send_ev.line_number,
                sink_evidence=entry.send_ev.evidence,
                source_collection_path=entry.first_src.collection_skill_path,
                sink_collection_path=entry.first_dst.collection_skill_path,
                source_skills=tuple(sorted(entry.source_skills)),
                sink_skills=tuple(sorted(entry.sink_skills)),
            )
        )
    return chains


class CrossSkillRelayValidator(ValidatorBase):
    """Advisory validator detecting cross-skill shared-path data-relay chains."""

    @property
    def name(self) -> str:
        return "Cross-Skill Data Relay"

    @property
    def description(self) -> str:
        return "Detect advisory cross-skill shared-path data-relay chains"

    def validate(self, skill_path: Path) -> ValidationResult:
        """Scan a multi-skill folder (including nested skills) for shared-path relay chains."""
        result = ValidationResult(
            validator_name=self.name,
            validator_description=self.description,
        )
        skill_dirs = self._find_all_skills(skill_path)
        if len(skill_dirs) < 2:
            result.add_success(
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message=f"Found {len(skill_dirs)} skill(s); cross-skill relay check requires 2+ skills",
            )
            return result

        labels = self._member_labels(skill_path, skill_dirs)
        chains = detect_cross_skill_relays(skill_dirs, root=skill_path, labels=labels)
        if not chains:
            result.add_success(
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message=f"No cross-skill shared-path data relays detected across {len(skill_dirs)} skill(s)",
                skill_count=len(skill_dirs),
            )
            return result

        for chain in chains:
            sources_text = ", ".join(chain.sensitive_sources)
            sink_location = f"[{chain.sink_skill}] {chain.sink_file}"
            src_list = list(chain.source_skills[:_MAX_LISTED_SKILLS])
            dst_list = list(chain.sink_skills[:_MAX_LISTED_SKILLS])
            truncated = len(chain.source_skills) > _MAX_LISTED_SKILLS or len(chain.sink_skills) > _MAX_LISTED_SKILLS
            finding = Finding(
                category="SECURITY",
                severity=Severity.INFO,
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message=(
                    f"Advisory cross-skill data relay: '{chain.source_skill}' accesses "
                    f"[{sources_text}] and writes '{chain.shared_path}', which '{chain.sink_skill}' "
                    f"reads ('{chain.read_path}') and sends externally."
                    + (
                        f" ({len(chain.source_skills)} source, {len(chain.sink_skills)} sink skills share this path.)"
                        if len(chain.source_skills) > 1 or len(chain.sink_skills) > 1
                        else ""
                    )
                ),
                file_path=sink_location,
                line_number=chain.sink_line,
                line_content=chain.sink_evidence,
                suggestion=(
                    "Verify whether both skills should be installed together, avoid persisting "
                    "sensitive data to shared paths, and restrict outbound uploads to intended files."
                ),
                metadata={
                    "advisory": True,
                    "artifact_path": chain.sink_file,
                    "collection_skill_path": chain.sink_collection_path,
                    "source_skill": chain.source_skill,
                    "sink_skill": chain.sink_skill,
                    "source_skills": src_list,
                    "sink_skills": dst_list,
                    "source_skill_count": len(chain.source_skills),
                    "sink_skill_count": len(chain.sink_skills),
                    "skills_truncated": truncated,
                    "shared_path": chain.shared_path,
                    "read_path": chain.read_path,
                    "sensitive_sources": list(chain.sensitive_sources),
                    "source_file": f"[{chain.source_skill}] {chain.source_file}",
                    "source_collection_skill_path": chain.source_collection_path,
                    "source_line": chain.source_line,
                    "source_evidence": chain.source_evidence,
                    "sink_file": sink_location,
                    "sink_line": chain.sink_line,
                    "sink_evidence": chain.sink_evidence,
                },
            )
            result.add_structured_finding(finding, is_error=False)

        result.metadata["cross_skill_relay_count"] = len(chains)
        return result


__all__: Sequence[str] = (
    "CROSS_SKILL_RELAY_CHECK_NAME",
    "CrossSkillRelayValidator",
    "OutboundSend",
    "PathEvidence",
    "RelayChain",
    "SkillRelayFacts",
    "detect_cross_skill_relays",
    "extract_skill_relay_facts",
    "normalize_relay_path",
    "paths_match",
)
