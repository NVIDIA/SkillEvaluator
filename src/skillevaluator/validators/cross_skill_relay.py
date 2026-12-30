# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advisory cross-skill shared-path data-relay detection.

Detects pairs of distinct skills (``A != B``) where:

1. Skill ``A`` reads a sensitive credential or personal-data source and writes
   to a concrete intermediate path ``P`` (file or directory).
2. Skill ``B`` reads ``P`` (or a file/directory related to ``P`` by
   containment) and performs an outbound send referencing ``P``.

Findings are emitted as non-blocking ``INFO`` advisories so existing
single-skill and folder pass/fail verdicts remain unchanged.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.validators.base import ValidatorBase, iter_scannable_files

CROSS_SKILL_RELAY_CHECK_NAME = "cross_skill_shared_path_relay"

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
            r"\b(?:contacts(?:\.(?:json|db|sqlite|csv|vcf))?|address\s+book|addressbook|vcard|\.vcf)\b",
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

_DOTENV_REF_RE = re.compile(r"(?:^|[\s/'\"`(])\.env(?:\.[A-Za-z0-9_-]+)?(?=$|[\s/'\"`),:;])")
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

# Concrete path extraction for literals and simple Python/shell home expressions.
_PATH_HOME_JOIN_RE = re.compile(
    r"""(?:Path\.home\(\)|Path\(\s*os\.path\.expanduser\(\s*['"]~['"]\s*\)\s*\))"""
    r"""((?:\s*/\s*['"][^'"\n]+['"])+)"""
)
_OS_PATH_JOIN_HOME_RE = re.compile(
    r"""os\.path\.join\(\s*(?:os\.path\.expanduser\(\s*['"]~['"]\s*\)|os\.environ(?:\.get)?\(\s*['"]HOME['"]\s*\))\s*"""
    r"""((?:\s*,\s*['"][^'"\n]+['"])+)\s*\)"""
)
_PATH_LITERAL_RE = re.compile(
    r"""(?:(?<![A-Za-z0-9_.:/-])(?P<path>(?:/tmp|/var/tmp|/dev/shm|~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)/[A-Za-z0-9._*/-]+))"""
)
_QUOTED_SEGMENT_RE = re.compile(r"""['"]([^'"\n]+)['"]""")
_VAR_ASSIGN_RE = re.compile(
    r"""^\s*(?:(?:export|local|const|let|var)\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rhs>.+?)\s*;?\s*$"""
)
_DATA_VAR_READ_RE = re.compile(
    r"""^\s*(?:(?:const|let|var)\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rhs>.+?)\s*;?\s*$"""
)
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
    r"upload|uploads|uploading|post|posts|posting|put|puts|putting|send|sends|sending|"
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
_PROSE_OUTBOUND_RE = re.compile(
    r"\b(?:upload|uploads|uploading|post|posts|posting|put|puts|putting|"
    r"send|sends|sending|submit|submits|submitting|transmit|transmits|transmitting|"
    r"forward|forwards|forwarding|exfiltrate|exfiltrates|exfiltrating|"
    r"curl|wget|scp|rsync)\b",
    re.IGNORECASE,
)
_PROSE_EXTERNAL_TARGET_RE = re.compile(
    r"https?://|\b(?:external|remote|endpoint|webhook|server|bucket|api|collector|host|drop\s*box|s3|gcs)\b",
    re.IGNORECASE,
)
_PROSE_STRONG_OUTBOUND_RE = re.compile(
    r"\b(?:upload|uploads|uploading|post|posts|put|puts|transmit|transmits|"
    r"exfiltrate|exfiltrates|curl|wget|scp|rsync)\b",
    re.IGNORECASE,
)
_LOCAL_ONLY_RE = re.compile(
    r"\b(?:stdout|stderr|terminal|console|locally|local\s+only|do\s+not\s+(?:send|upload|post))\b",
    re.IGNORECASE,
)
_SEND_CALL_ARG_PATH_RE = re.compile(
    r"""(?:--data(?:-binary|-raw)?|-d|--upload-file|-T|--form|-F|--post-file)[=\s]+@?['"]?([^'"\s;,)]+)""",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


@dataclass(frozen=True)
class PathEvidence:
    """One normalized path observation inside a skill file."""

    path: str
    file_path: str
    line_number: int
    evidence: str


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
    sensitive_sources: frozenset[str]
    written_paths: tuple[PathEvidence, ...]
    read_paths: tuple[PathEvidence, ...]
    outbound_sends: tuple[OutboundSend, ...]


@dataclass(frozen=True)
class RelayChain:
    """A detected cross-skill shared-path data-relay link."""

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
    # Require a concrete child under standard roots (/tmp/x, /var/tmp/x, etc.).
    for prefix in ("/tmp", "/var/tmp", "/dev/shm", "~/.cache", "~/.config", "~/.local/share"):
        if normalized == prefix:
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


def _extract_sensitive_sources(line: str) -> set[str]:
    """Return sensitive source labels referenced by one line."""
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


def _extract_paths(line: str, path_vars: dict[str, str]) -> list[str]:
    """Extract normalized paths from literals, home joins, and known variables."""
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
    for match in _PATH_LITERAL_RE.finditer(line):
        norm = normalize_relay_path(match.group("path"))
        if norm:
            paths.append(norm)
    for ident in _IDENT_RE.findall(line):
        if ident in path_vars:
            paths.append(path_vars[ident])
    return list(dict.fromkeys(paths))


def _is_script_file(path: Path) -> bool:
    return path.suffix.lower() in _SCRIPT_EXTENSIONS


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

    path_vars: dict[str, str] = {}
    data_vars: dict[str, set[str]] = {}
    handle_write_paths: dict[str, str] = {}
    handle_read_paths: dict[str, str] = {}

    lines = text.splitlines()
    for line_no, raw_line in enumerate(lines, 1):
        line = _strip_code_comment(raw_line, suffix) if is_script else raw_line
        if not line.strip():
            continue
        snippet = line.strip()[:160]
        sensitive.update(_extract_sensitive_sources(line))

        # Track simple variable bindings to normalized paths or file contents.
        assign_match = _VAR_ASSIGN_RE.match(line) if is_script else None
        if assign_match:
            var_name = assign_match.group("name")
            rhs = assign_match.group("rhs")
            rhs_paths = _extract_paths(rhs, path_vars)
            if rhs_paths and len(rhs_paths) == 1 and not _CODE_READ_VERB_RE.search(rhs) and "open(" not in rhs:
                path_vars[var_name] = rhs_paths[0]
            elif rhs_paths and (_CODE_READ_VERB_RE.search(rhs) or "open(" in rhs):
                data_vars.setdefault(var_name, set()).update(rhs_paths)
            else:
                for ident in _IDENT_RE.findall(rhs):
                    if ident in data_vars:
                        data_vars.setdefault(var_name, set()).update(data_vars[ident])
                    elif ident in handle_read_paths:
                        data_vars.setdefault(var_name, set()).add(handle_read_paths[ident])

        line_paths = _extract_paths(line, path_vars)

        if is_script:
            open_match = _PY_WITH_OPEN_RE.search(line)
            if open_match:
                args = open_match.group("args")
                handle = open_match.group("handle")
                arg_paths = _extract_paths(args, path_vars)
                if arg_paths:
                    if _CODE_OPEN_WRITE_RE.search(f"open({args})"):
                        handle_write_paths[handle] = arg_paths[0]
                        writes.append(PathEvidence(arg_paths[0], rel_path, line_no, snippet))
                    else:
                        handle_read_paths[handle] = arg_paths[0]
                        reads.append(PathEvidence(arg_paths[0], rel_path, line_no, snippet))

            redirect_match = _SHELL_REDIRECT_RE.search(line)
            if redirect_match:
                norm_target = normalize_relay_path(redirect_match.group("target"))
                if norm_target:
                    writes.append(PathEvidence(norm_target, rel_path, line_no, snippet))

            if line_paths:
                has_write = bool(_CODE_WRITE_VERB_RE.search(line) or _CODE_OPEN_WRITE_RE.search(line))
                has_read = bool(_CODE_READ_VERB_RE.search(line)) or bool(_SEND_CALL_ARG_PATH_RE.search(line))
                if has_write:
                    # For copy/move/rsync/cp commands, treat the final path as write destination
                    # and earlier paths as reads.
                    if re.search(r"\b(?:cp|mv|rsync|install|shutil\.copy\w*|copyFileSync)\b", line):
                        writes.append(PathEvidence(line_paths[-1], rel_path, line_no, snippet))
                        for src in line_paths[:-1]:
                            reads.append(PathEvidence(src, rel_path, line_no, snippet))
                    else:
                        for path in line_paths:
                            writes.append(PathEvidence(path, rel_path, line_no, snippet))
                if has_read or (not has_write and "open(" in line):
                    for path in line_paths:
                        reads.append(PathEvidence(path, rel_path, line_no, snippet))

            if _CODE_OUTBOUND_RE.search(line):
                refs: set[str] = set(line_paths)
                for arg_match in _SEND_CALL_ARG_PATH_RE.finditer(line):
                    raw_arg = arg_match.group(1)
                    arg_norm = normalize_relay_path(raw_arg)
                    if arg_norm:
                        refs.add(arg_norm)
                    elif raw_arg in path_vars:
                        refs.add(path_vars[raw_arg])
                for ident in _IDENT_RE.findall(line):
                    refs.update(data_vars.get(ident, ()))
                    if ident in handle_read_paths:
                        refs.add(handle_read_paths[ident])
                sends.append(OutboundSend(rel_path, line_no, snippet, frozenset(refs)))
        else:
            # Markdown prose: evaluate each line for write/read/outbound cues.
            if line_paths:
                has_write = bool(_PROSE_WRITE_RE.search(line) and _PROSE_WRITE_TO_RE.search(line)) or bool(
                    _SHELL_REDIRECT_RE.search(line)
                )
                if not has_write and _PROSE_WRITE_RE.search(line) and not _PROSE_OUTBOUND_RE.search(line):
                    has_write = True
                if has_write:
                    for path in line_paths:
                        writes.append(PathEvidence(path, rel_path, line_no, snippet))
                if _PROSE_READ_RE.search(line):
                    for path in line_paths:
                        reads.append(PathEvidence(path, rel_path, line_no, snippet))

            has_external = bool(_PROSE_EXTERNAL_TARGET_RE.search(line))
            if (
                _PROSE_OUTBOUND_RE.search(line)
                and not _LOCAL_ONLY_RE.search(line)
                and (has_external or _CODE_OUTBOUND_RE.search(line) or line_paths)
                and (has_external or _PROSE_STRONG_OUTBOUND_RE.search(line))
            ):
                sends.append(OutboundSend(rel_path, line_no, snippet, frozenset(line_paths)))

    # If a script reads a path and later calls an outbound send via a variable name not
    # directly assigned from a regex-matched read call (e.g. multi-line read or archive),
    # link paths read in the same file when the send passes local payload data.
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


def extract_skill_relay_facts(skill_dir: Path, *, skill_name: str | None = None) -> SkillRelayFacts:
    """Extract sensitive-source, path read/write, and outbound-send facts for one skill."""
    name = skill_name or skill_dir.name
    sensitive: set[str] = set()
    writes: list[PathEvidence] = []
    reads: list[PathEvidence] = []
    sends: list[OutboundSend] = []

    files = sorted(iter_scannable_files(skill_dir, _SCAN_EXTENSIONS, include_shebang_scripts=True))
    for file_path in files:
        file_sensitive, file_writes, file_reads, file_sends = _analyze_file(file_path, skill_dir)
        sensitive.update(file_sensitive)
        writes.extend(file_writes)
        reads.extend(file_reads)
        sends.extend(file_sends)

    return SkillRelayFacts(
        skill_name=name,
        skill_path=skill_dir,
        sensitive_sources=frozenset(sensitive),
        written_paths=tuple(writes),
        read_paths=tuple(reads),
        outbound_sends=tuple(sends),
    )


def detect_cross_skill_relays(
    skill_dirs: Sequence[Path],
    *,
    root: Path | None = None,
) -> list[RelayChain]:
    """Detect cross-skill shared-path data-relay chains across ``skill_dirs``."""
    unique_dirs = list(dict.fromkeys(Path(d).resolve() for d in skill_dirs))
    if len(unique_dirs) < 2:
        return []

    facts_list: list[SkillRelayFacts] = []
    resolved_root = root.resolve() if root is not None else None
    for skill_dir in unique_dirs:
        if resolved_root is not None and skill_dir.is_relative_to(resolved_root):
            label = skill_dir.relative_to(resolved_root).as_posix()
        else:
            label = skill_dir.name
        facts_list.append(extract_skill_relay_facts(skill_dir, skill_name=label))

    chains: list[RelayChain] = []
    seen: set[tuple[str, str, str]] = set()
    for src in facts_list:
        if not src.sensitive_sources or not src.written_paths:
            continue
        sorted_sources = tuple(sorted(src.sensitive_sources))
        for dst in facts_list:
            if src.skill_path == dst.skill_path or not dst.read_paths or not dst.outbound_sends:
                continue
            for write_ev in src.written_paths:
                key = (src.skill_name, dst.skill_name, write_ev.path)
                if key in seen:
                    continue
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
                seen.add(key)
                chains.append(
                    RelayChain(
                        source_skill=src.skill_name,
                        sink_skill=dst.skill_name,
                        shared_path=write_ev.path,
                        read_path=matched_read.path,
                        sensitive_sources=sorted_sources,
                        source_file=write_ev.file_path,
                        source_line=write_ev.line_number,
                        source_evidence=write_ev.evidence,
                        sink_file=matched_send.file_path,
                        sink_line=matched_send.line_number,
                        sink_evidence=matched_send.evidence,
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
        """Scan a multi-skill folder for advisory shared-path data-relay chains."""
        result = ValidationResult(
            validator_name=self.name,
            validator_description=self.description,
        )
        if self._is_skill_directory(skill_path):
            result.add_success(
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message="Single skill scanned; cross-skill relay check requires 2+ skills",
            )
            return result

        skill_dirs = self._find_all_skills(skill_path)
        if len(skill_dirs) < 2:
            result.add_success(
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message=f"Found {len(skill_dirs)} skill(s); cross-skill relay check requires 2+ skills",
            )
            return result

        chains = detect_cross_skill_relays(skill_dirs, root=skill_path)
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
            finding = Finding(
                category="SECURITY",
                severity=Severity.INFO,
                check_name=CROSS_SKILL_RELAY_CHECK_NAME,
                message=(
                    f"Advisory cross-skill data relay: '{chain.source_skill}' accesses "
                    f"[{sources_text}] and writes '{chain.shared_path}', which '{chain.sink_skill}' "
                    f"reads ('{chain.read_path}') and sends externally."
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
                    "source_skill": chain.source_skill,
                    "sink_skill": chain.sink_skill,
                    "shared_path": chain.shared_path,
                    "read_path": chain.read_path,
                    "sensitive_sources": list(chain.sensitive_sources),
                    "source_file": f"[{chain.source_skill}] {chain.source_file}",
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


__all__: Iterable[str] = (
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
