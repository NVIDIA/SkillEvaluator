# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load harness profiles, compute skill facts and evaluate profile rules."""

from __future__ import annotations

import ast
import copy
import errno
import functools
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any

import pathspec
import yaml

from skillevaluator.constants import (
    DESCRIPTION_TRIGGER_PATTERN,
    SCAN_EXCLUDED_DIRS,
    SKILL_MANIFEST_VARIANTS,
    SKILL_NOT_SHIPPED_DIRS,
)
from skillevaluator.utils.structured_data import (
    ScalarConstructionError,
    StructuredDataError,
    StructuredDataSyntaxError,
    load_bounded_yaml,
)
from skillevaluator.validators.frontmatter_parser import FRONTMATTER_PATTERN
from skillevaluator.validators.schema import _duplicate_frontmatter_keys

PROFILES_DIR = Path(__file__).parent / "profiles"
# Stands for "no target": a path outside every skills folder that should not exist. Every path has the same fact names.
_NO_TARGET = Path(os.sep).resolve() / "no-such-target"
HARNESS_STATUSES = ("loads", "degraded", "not_loaded")
_EFFECT_RANK = {"advisory": 0, "degraded": 1, "not_loaded": 2}
_LISTING_FACTS = {"text_fact": str, "size_fact": int, "chars_fact": int, "dropped_when": object, "hidden_when": object}
_TRIGGER_RE = re.compile(DESCRIPTION_TRIGGER_PATTERN, re.IGNORECASE)
# The same text is read again for every skill, so it is parsed once. Callers share the result and must not change it.
_parse_profile = functools.cache(lambda text: yaml.load(text, Loader=yaml.SafeLoader))
_parse_rule = functools.cache(ast.parse)
_parse_frontmatter = functools.lru_cache(maxsize=4096)(functools.partial(load_bounded_yaml, last_key_wins=True))
_CLAUDE_ONLY_FIELDS = (
    "argument-hint",
    "when_to_use",
    "context",
    "agent",
    "model",
    "hooks",
)
_KNOWN_FIELDS = frozenset(
    (
        "name",
        "description",
        "license",
        "compatibility",
        "metadata",
        "allowed-tools",
        "disable-model-invocation",
        "user-invocable",
        "platforms",
        "version",
        "author",
        "tags",
        *_CLAUDE_ONLY_FIELDS,
    )
)
_FACT_RE = re.compile(r"\{([a-z0-9_]+)\}")
_DOLLAR_N_RE = re.compile(r"(?<!\\)\$(\d+)(?!\w)")
# Always a price: cents or thousands ($4.00), "per"/"each"/USD ($5 per month), a billing unit ($5/month),
# or a spaced slash before another amount ($4 / $20).
_PRICE_TAIL_RE = re.compile(
    r"[.,]\d|\s+(?:per|each|usd)\b|\s*/\s*(?:mo(?:nth)?|y(?:ea)?r|day|week|h(?:ou)?r|user|seat|m?tok)\b(?!/)|\s+/\s+[$\d]",
    re.IGNORECASE,
)
_PRICE_HEAD_RE = re.compile(r"\$\d[\d.,]*\s+/\s+$")
# A bare $N past this index ($5, $20) is an amount, not an argument, unless a path or a closing quote/brace follows.
_MAX_ARG_INDEX = 3
_ARG_TAIL_RE = re.compile(r"\s*(?:/[^\s$\d]|~)|[\"'`}\]]")
_KNOWN_ROOTS = (
    ".agents/skills",
    ".claude/skills",
    ".codex/skills",
    ".github/skills",
    ".opencode/skills",
    ".opencode/skill",
    ".hermes/skills",
    ".copilot/skills",
    ".openclaw/skills",
    ".config/opencode/skills",
    ".pi/skills",
    ".pi/agent/skills",
)


class ProfileError(ValueError):
    """A harness profile this version cannot read. The message names the file or the profile, and the problem."""


@dataclass
class HarnessResult:
    harness: str
    display_name: str
    status: str
    version: str
    verified_date: str
    findings: list[dict[str, str]] = field(default_factory=list)
    listed: dict[str, Any] = field(default_factory=dict)
    catalog: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "listed": self.listed,
            "harness": self.harness,
            "display_name": self.display_name,
            "status": self.status,
            "verified_version": self.version,
            "verified_date": self.verified_date,
            "findings": self.findings,
            "catalog": self.catalog,
        }


def profile_names(profiles_dir: Path | None = None) -> list[str]:
    """Harness names of the profiles in a directory (their ``harness:`` field, which versions are keyed by).

    Each file is read on its own, so one that won't parse (or has no ``harness:``) is listed by its file name instead
    of failing the rest.
    """
    names = []
    for path in sorted((profiles_dir or PROFILES_DIR).glob("*.yaml")):
        try:
            data = _read_profile(path)
        except ProfileError:
            data = None
        harness = data.get("harness") if isinstance(data, dict) else None
        names.append(harness if isinstance(harness, str) and harness else path.stem)
    return names


def load_profiles(names: str | list[str] = "all", profiles_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load profiles by name (comma list or ``all``); unknown names raise ``ValueError``.

    A selected file this version cannot read, or a folder with no profile files, raises ``ProfileError``.
    """
    directory = profiles_dir or PROFILES_DIR
    available = {p.stem: p for p in sorted(directory.glob("*.yaml"))}
    if not available:
        raise ProfileError(f"No harness profiles (*.yaml) found in {directory}")
    requested = names.split(",") if isinstance(names, str) else list(names)
    requested = [n.strip() for n in requested if n.strip()]
    if not requested or requested == ["all"]:
        requested = list(available)
    unknown = [n for n in requested if n not in available]
    if unknown:
        raise ValueError(f"Unknown harness: {', '.join(unknown)}. Supported: {', '.join(available)}")
    return [_check_profile(_read_profile(available[name]), available[name].name) for name in requested]


def _read_profile(path: Path) -> Any:
    """The YAML document in one profile file; ``ProfileError`` when the file cannot be read or parsed."""
    try:
        return copy.deepcopy(_parse_profile(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, RecursionError, yaml.YAMLError) as exc:
        mark = getattr(exc, "problem_mark", None)
        reason = f"line {mark.line + 1}: {exc.problem}" if mark else " ".join(str(exc).split())
        raise ProfileError(f"{path.name}: cannot read the file ({reason})") from exc


def _check_rules(rules: Any, names: dict[str, Any], label: str, where: str = "rules") -> None:
    """Raise ``ProfileError`` unless ``rules`` is a list of rules this version can evaluate with ``names``."""
    if not isinstance(rules, list):
        raise ProfileError(f"{label}: {where} must be a list")
    for index, rule in enumerate(rules, 1):
        if not isinstance(rule, dict) or not isinstance(rule.get("id"), str) or not rule["id"]:
            raise ProfileError(f"{label}: {where} entry {index} must be a mapping with a text id")
        about = f"{label}: rule {rule['id']}"
        for key in ("when", "message", "effect"):
            # A list or a mapping is not text. Read as text, a list in ``when`` would be a rule that always fires.
            if isinstance(rule.get(key), (list, dict, type(None))) or not str(rule[key]).strip():
                raise ProfileError(f"{about} has no text for {key!r}")
        if not isinstance(rule["effect"], str) or rule["effect"] not in _EFFECT_RANK:
            raise ProfileError(f"{about} has the unknown effect {rule['effect']!r} (known: {', '.join(_EFFECT_RANK)})")
        try:
            _Rule.evaluate(str(rule["when"]), names, strict=True)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ProfileError(f"{about} has a when expression this version cannot read: {rule['when']!r}") from exc
        except (KeyError, AttributeError, TypeError) as exc:
            raise _rule_error(label, rule, exc) from exc


def _check_profile(profile: Any, label: str) -> dict[str, Any]:
    """Return a profile document the code can evaluate, or raise ``ProfileError`` with ``label`` naming the profile.

    Rules are checked without a target: each one is evaluated in full against the facts of a path that does not exist.
    """
    if not isinstance(profile, dict):
        raise ProfileError(f"{label}: the profile {'is empty' if profile is None else 'must be a mapping'}")
    if not isinstance(profile.get("harness"), str) or not profile["harness"].strip():
        raise ProfileError(f"{label}: the profile has no harness name (harness:)")
    # These sections are read as mappings, and the two root groups as lists of text. An empty listing is read as none.
    for key in ("roots", "verified", "config_defaults", "listing"):
        section = profile.get(key, {})
        if not isinstance(section, dict) and (section or key != "listing"):
            raise ProfileError(f"{label}: {key} must be a mapping")
    for key in ("project", "user"):
        roots = profile.get("roots", {}).get(key, [])
        if not isinstance(roots, list) or not all(isinstance(root, str) for root in roots):
            raise ProfileError(f"{label}: roots.{key} must be a list of text")
    listing = profile.get("listing") or {}
    numbers = {
        "config_defaults": (profile.get("config_defaults", {}), ("custom_provider_context_tokens",)),
        "listing": (listing, ("cut", "name_only_over", "drop_over_utf16")),
        "listing.budget": (listing.get("budget") or {}, ("cut", "skills", "desc_chars", "chars_per_context_token")),
    }
    for where, (section, keys) in numbers.items():
        if not isinstance(section, dict):
            raise ProfileError(f"{label}: {where} must be a mapping")
        for key in keys:
            # A share of the context window may be a fraction. Every other limit is a whole number. All are finite.
            kinds, what = ((int, float), "a number") if key == "chars_per_context_token" else ((int,), "a whole number")
            if key in section and (type(section[key]) not in kinds or not abs(section[key]) < 1e15):
                raise ProfileError(f"{label}: {where}.{key} must be {what}, not {section[key]!r}")
    _setup, facts, names = _rule_context(profile, _no_target_facts(), None)
    _check_rules(profile.get("rules", []), names, label)
    for key, kind in _LISTING_FACTS.items():
        name, what = listing.get(key), {str: "text ", int: "number "}.get(kind, "")
        if key in listing and not (isinstance(name, str) and name in facts and isinstance(facts[name], kind)):
            raise ProfileError(f"{label}: listing.{key} is {name!r}, not a {what}fact this version provides")
    from skillevaluator.harness.plugin import check_plugin_section  # plugin.py imports this module

    check_plugin_section(profile, label)
    return profile


def _link_location_parts(path: Path) -> tuple[str, ...]:
    # Like os.path.normpath, but ".." after a symlink steps to the link target's parent, as the filesystem does.
    parts: list[str] = []
    for part in path.absolute().parts:
        if part != "..":
            parts.append(part)
            continue
        here = Path(*parts)
        if here.is_symlink():
            parts = list(here.resolve().parent.parts)
        elif len(parts) > 1:
            parts.pop()
    return tuple(parts)


def _same_directory(actual: Path, expected: Path) -> bool:
    """True when both paths name one folder.

    A cased alias on a case-insensitive volume counts (`.PI/skills` is where pi's lowercase default lands), while a
    distinct folder on a case-sensitive volume does not.
    """
    try:
        return expected.samefile(actual)
    except OSError:
        return False


def _same_root(window: tuple[str, ...], root: str, above: tuple[str, ...]) -> bool:
    """Whether *window* names the known *root*, by name or by being the same folder spelled differently."""
    if "/".join(window) == root:
        return True
    words = root.split("/")
    if tuple(word.casefold() for word in window) != tuple(word.casefold() for word in words):
        return False
    return _same_directory(Path(*above, *window), Path(*above, *words))


def _install_root(skill_path: Path) -> tuple[str | None, int]:
    # Harnesses scan the folder a skill is installed in, so a symlinked skill counts where the link is.
    parts = _link_location_parts(skill_path)
    try:
        home = Path.home()
        homes = {_link_location_parts(home), home.resolve().parts}
    except (KeyError, RuntimeError):
        homes = set()
    for root in sorted(_KNOWN_ROOTS, key=lambda r: -len(r.split("/"))):
        size = len(root.split("/"))
        # index + size == len(parts): the skill dir is the root itself (pi's
        # loose manifests); that counts as installed at the root, depth 0.
        for index in range(len(parts) - size, -1, -1):
            if _same_root(tuple(parts[index : index + size]), root, tuple(parts[:index])):
                user = parts[:index] in homes
                return f"~/{root}" if user else root, max(len(parts) - (index + size) - 1, 0)
    return None, 0


#: pi 1.6.0 discovery (collectSkillEntries modes "pi"/"agents"): a loose
#: manifest at the .pi skills roots loads with any .md name, a nested one only
#: as exact SKILL.md; under .agents/skills it is the other way around.
#: (path suffix, scan mode) of the roots pi discovers on its own.
_PI_ROOT_SUFFIXES = (
    ("/.pi/skills", "pi"),
    ("/.pi/agent/skills", "pi"),
    ("/.agents/skills", "agents"),
)

_PI_ROOT_FAMILIES = {
    ".pi/skills": "pi",
    ".pi/agent/skills": "pi",
    ".agents/skills": "agents",
}


def _pi_manifest_ignored(skill_path: Path) -> bool:
    """Whether pi skips a non-SKILL.md manifest at this depth under its roots.

    Verified against the pinned loader's default-root discovery (``collectSkillEntries``
    in dist/core/package-manager.js): a loose ``.md`` file loads directly in a ``.pi``
    root only, and nested under ``.agents/skills`` only. A directory pi is given
    explicitly instead (``loadSkillsFromDirInternal`` in dist/core/skills.js) loads loose
    files at its own root.
    """
    parts = _link_location_parts(skill_path)
    for root, family in _PI_ROOT_FAMILIES.items():
        size = len(root.split("/"))
        for index in range(len(parts) - size, -1, -1):
            if _same_root(tuple(parts[index : index + size]), root, tuple(parts[:index])):
                return (family == "pi") != (index + size == len(parts))  # the skill dir is the root: loose
    return False


def _pi_ignored_by_rules(skill_path: Path) -> tuple[str, str] | None:
    """The ``(ignore file, line)`` excluding this path from pi's scan under a pi root, both as written.

    Ignore files (matched case-insensitively) are read per folder from the root down, each folder's
    ``.gitignore``, ``.ignore`` and ``.fdignore`` in turn. pi checks a folder before its contents and never
    re-enters an excluded one, so every folder on the way down is tested before the file itself.
    """
    try:
        posix = skill_path.absolute().as_posix()
        roots = [root for root in _PI_ROOT_FAMILIES if "/" + root + "/" in posix + "/" or posix.endswith("/" + root)]
        if not roots:
            return None
        root = max(roots, key=len)
        base = Path(posix[: posix.rindex(root) + len(root)])
        folders = []
        folder = skill_path.absolute().parent
        while True:
            folders.append(folder)
            if folder in (base, folder.parent):
                break
            folder = folder.parent
        rules: list[tuple[str, str, bool, pathspec.GitIgnoreSpec]] = []  # ignore file, line, negated, matcher
        for folder in reversed(folders):
            prefix = "" if folder == base else folder.relative_to(base).as_posix() + "/"
            for name in PI_IGNORE_FILES:
                path = folder / name
                if path.is_file():
                    try:
                        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                    except OSError:
                        continue
                    for line in lines:
                        added: list[str] = []
                        _pi_add_ignore_line(added, line, prefix)
                        if added:
                            # A negated line is matched by its positive form: a lone "!" pattern never
                            # answers True from match_file().
                            negated = added[0].startswith("!")
                            rules.append(
                                (prefix + name, line, negated, pathspec.GitIgnoreSpec.from_lines([added[0][negated:]]))
                            )
        if not rules:
            return None
        absolute = skill_path.absolute()
        folders_on_the_way = absolute.relative_to(base).as_posix().lower().split("/")[:-1]
        candidates = ["/".join(folders_on_the_way[:i]) + "/" for i in range(1, len(folders_on_the_way) + 1)]
        candidates.append(absolute.relative_to(base).as_posix().lower() + ("/" if skill_path.is_dir() else ""))
        for candidate in candidates:
            reason = None  # gitignore: the last line that matches decides
            for ignore_file, line, negated, matcher in rules:
                if matcher.match_file(candidate):
                    reason = None if negated else (ignore_file, line)
            if reason:
                return reason
        return None
    except (ValueError, OSError):
        return None  # outside any recognizable pi root


# OpenClaw 2026.10.9 cjk-chars.ts: CJK code points cost 4-16 chars, every other UTF-16 unit 1.
_OPENCLAW_CJK = (
    (3, ((0xB7, 0xB7), (0x3000, 0x319F), (0x4E00, 0x9FA5), (0xAC00, 0xD7AF), (0xFF01, 0xFF60))),
    (
        11,
        (
            (0x1100, 0x11FF),
            (0x2E80, 0x2FFF),
            (0x31A0, 0x4DFF),
            (0x9FA6, 0x9FFF),
            (0xA000, 0xA4FF),
            (0xA700, 0xA707),
            (0xA960, 0xA97F),
            (0xD7B0, 0xD7FF),
            (0xF900, 0xFAFF),
        ),
    ),
    (
        7,
        (
            (0x2C7, 0x2C7),
            (0x2C9, 0x2CB),
            (0x2D9, 0x2D9),
            (0x2EA, 0x2EB),
            (0x305, 0x305),
            (0x323, 0x323),
            (0xFE10, 0xFE4F),
            (0xFF61, 0xFFDC),
            (0xFFE0, 0xFFE6),
        ),
    ),
    (10, ((0x1D360, 0x1D371),)),
    (
        14,
        (
            (0x16FE0, 0x16FFF),
            (0x1AFF0, 0x1AFFF),
            (0x1B000, 0x1B16F),
            (0x1F200, 0x1F2FF),
            (0x20000, 0x2FA1F),
            (0x30000, 0x3347F),
        ),
    ),
)
# Room OpenClaw keeps for its truncation notice; the skills_read path adds a JSON wrapper and cuts ~1% sooner.
_OPENCLAW_READ_OVERHEAD = 73


def _openclaw_read_chars(text: str) -> int:
    """SKILL.md size as OpenClaw's tool-result cap measures it."""
    wide = map(ord, re.findall(r"[^\x00-\x7f]", text))
    extra = sum(next((w for w, rs in _OPENCLAW_CJK if any(a <= cp <= b for a, b in rs)), 0) for cp in wide)
    return _OPENCLAW_READ_OVERHEAD + len(text.encode("utf-16-le", "surrogatepass")) // 2 + extra


def _read_manifest(skill_path: Path, explicit: Path | None = None) -> tuple[Path, bytes, str, str, dict[str, Any]]:
    if explicit is not None:
        # An explicitly selected manifest stands for its folder; never rediscover
        # a differently cased sibling (distinct only on case-sensitive filesystems).
        manifest = explicit
    else:
        # Pick the variant by its real on-disk name: a case-insensitive filesystem
        # answers exists() for every spelling, which would construct a path that
        # no longer identifies the actual file.
        present = {p.name: p for p in skill_path.iterdir()} if skill_path.is_dir() else {}
        manifest = (
            skill_path
            if skill_path.is_file()
            else next((present[n] for n in SKILL_MANIFEST_VARIANTS if n in present), skill_path / "SKILL.md")
        )
        if not manifest.is_file() and skill_path.is_dir():
            # pi 1.6.0 also loads a mixed-case Skill.md (loose at the .pi skills
            # roots, nested under .agents/skills); an explicit-file check can point
            # at a directory whose only manifest is that casing. The extension
            # itself is compared exactly, so SKILL.MD is never a manifest.
            manifest = next(
                (
                    p
                    for p in sorted(skill_path.iterdir())
                    if p.is_file() and p.name.endswith(".md") and p.name.casefold() == "skill.md"
                ),
                manifest,
            )
    if manifest.parent.is_dir() and not os.access(manifest.parent, os.X_OK):
        # Nothing in a folder that cannot be searched can be opened; Python 3.14 answers is_file() with False there.
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(manifest))
    raw = manifest.read_bytes() if manifest.is_file() else b""
    text = raw.decode("utf-8-sig", errors="replace")
    match = FRONTMATTER_PATTERN.match(text)
    fm_yaml = match.group(1) if match else ""
    try:
        data = _parse_frontmatter(fm_yaml) if match else None
    except StructuredDataError:
        data = None
    return manifest, raw, text, fm_yaml, data if isinstance(data, dict) else {}


def _skill_name(skill_path: Path, data: dict[str, Any]) -> str:
    name = data.get("name")
    return name.strip() if isinstance(name, str) and name.strip() else skill_path.name


def _tab_indent_breaks_yaml(fm_yaml: str) -> bool:
    """A tab in a line's indentation that makes the frontmatter invalid YAML (a tab inside a block scalar is fine)."""
    if not any("\t" in line[: len(line) - len(line.lstrip())] for line in fm_yaml.splitlines()):
        return False
    try:
        load_bounded_yaml(fm_yaml, last_key_wins=True)
    except StructuredDataSyntaxError as exc:
        return isinstance(exc.__cause__, yaml.YAMLError) and not isinstance(exc.__cause__, ScalarConstructionError)
    except StructuredDataError:
        return False
    return False


def _is_true(value: Any) -> bool:
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


def _pi_top_level_bool(fm_yaml: str, key: str) -> bool | None:
    """Resolve ``key`` at the top level the way pi 1.6.0's parser does (eemeli/yaml, YAML 1.2 core).

    An implicit ``<<`` stays an ordinary key — eemeli/yaml does not resolve it —
    but an explicitly tagged ``!!merge`` key merges its mapping, and an explicit
    top-level key still beats a merged copy. Only the top level is read: pi
    never looks at a ``metadata`` copy. Returns ``None`` when the key is
    absent, ``False`` when present but not pi's ``true``; the last duplicate wins.
    """
    from yaml.events import ScalarEvent

    parsed = _pi_frontmatter(fm_yaml)
    if parsed is None:
        return None
    root, anchors = parsed
    if root[0] != "mapping":
        return None

    def scalar_bool(event: ScalarEvent) -> bool:
        if event.tag == "tag:yaml.org,2002:bool":
            # An explicit !!bool resolves even a quoted scalar.
            return event.value in ("true", "True", "TRUE")
        if event.style is not None or event.tag is not None:
            return False  # quoted, or explicitly tagged (e.g. !!str): a string
        return event.value in ("true", "True", "TRUE")  # plain scalar, core schema

    def node_bool(node: tuple) -> bool:
        # An alias resolves to its anchored node the way pi's parser does.
        target = node if node[0] == "scalar" else anchors.get(node[1]) if node[0] == "alias" else None
        return bool(target and target[0] == "scalar" and scalar_bool(target[1]))

    value: bool | None = None
    merged: list[tuple] = []
    for key_node, value_node in root[1]:
        event = key_node[1]
        if not isinstance(event, ScalarEvent):
            continue
        if event.tag == "tag:yaml.org,2002:merge":
            # The value's own tag tells the placements apart: `<<: !!merge [...]`
            # (tag on value) warns and never merges sequences; `!!merge <<: [...]`
            # (tag on key) merges entries first-wins (verified against pi 1.6.0).
            tag = value_node[3] if len(value_node) > 3 else None
            merged.append((value_node, tag != "tag:yaml.org,2002:merge"))
        elif event.value == key and event.tag in (None, "tag:yaml.org,2002:str"):
            value = node_bool(value_node)
    if value is None:
        # A !!merge value may be one mapping or an alias to it. A sequence is
        # NOT merged: pi's parser warns "merge used for seq collection" and
        # keeps the key literal (verified against 1.6.0), so only mappings count.
        stack = list(reversed(merged))
        while stack and value is None:
            candidate, seq_ok = stack.pop()
            if candidate[0] == "alias":
                candidate = anchors.get(candidate[1]) or ("missing",)
            if candidate[0] == "sequence":
                if seq_ok:
                    stack.extend((item, True) for item in reversed(candidate[1]))
                continue
            if candidate[0] != "mapping":
                continue
            for key_node, value_node in candidate[1]:
                event = key_node[1]
                if (
                    isinstance(event, ScalarEvent)
                    and event.value == key
                    and event.tag in (None, "tag:yaml.org,2002:str")
                ):
                    value = node_bool(value_node)
                    break
            if value is not None:
                break
    return value


def _shipped_paths(skill_path: Path) -> list[Path]:
    """Files and symlinks a skill ships, without descending into VCS or cache folders."""
    found = []
    for folder, dirs, files in os.walk(skill_path):
        if not os.access(folder, os.X_OK):
            continue  # listed or not, nothing in a folder that cannot be searched can be opened
        dirs[:] = [d for d in dirs if d not in SKILL_NOT_SHIPPED_DIRS]
        here = Path(folder)
        found.extend(here / name for name in files)
        found.extend(here / name for name in dirs if (here / name).is_symlink())
    return sorted(found)


def _bundle_files(skill_path: Path, manifest: Path) -> list[Path]:
    return [path for path in _shipped_paths(skill_path) if path != manifest]


_HERMES_LINKED_DIRS = ("references", "templates", "assets", "scripts")


def _paths(items: list[str]) -> str:
    return ", ".join(items[:3]) + (f" +{len(items) - 3} more" if len(items) > 3 else "")


def _read_text(path: Path) -> tuple[int, list[str]] | None:
    """Size and lines of a text file a harness could read; None for binary data and files that can't be read.

    The check is advisory, so anything odd is skipped instead of raised: binary data (a NUL byte in the
    first 8 KiB), a pipe or device that would block, a broken or looping link, a file without permission.
    """
    try:
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            head = handle.read(8192)
            if b"\0" in head:
                return None
            data = head + handle.read()
    except OSError:
        return None
    return len(data), data.decode("utf-8", "replace").splitlines()


def _bundle_facts(skill_path: Path, manifest: Path) -> dict[str, Any]:
    base = skill_path.resolve()
    links, escapes, sizes, long_lines, unlisted = [], [], [], [], []
    for path in _bundle_files(skill_path, manifest):
        rel = path.relative_to(skill_path).as_posix()
        if path.is_symlink():
            links.append(rel)
            target = Path(os.path.realpath(path))  # unlike Path.resolve(), no error on a symlink loop
            if target == base or base in target.parents:
                continue  # counted under its own path
            escapes.append(rel)  # OpenCode follows it, so what it points to is read (and cut) like any file
        elif rel.split("/", 1)[0] not in _HERMES_LINKED_DIRS:
            unlisted.append(rel)
        text = _read_text(path)
        if text is not None:
            size, lines = text
            sizes.append((rel, size, len(lines)))
            long_lines += [rel] * sum(len(line) > 2000 for line in lines)
    largest = max(sizes, key=lambda item: item[1], default=("", 0, 0))
    paged = [rel for rel, size, count in sizes if size > 51200 or count > 2000]
    # Only OpenCode is known to follow symlinks to files outside the skill; OpenClaw's reads are not tested there.
    multi_read = [rel for rel, size, _ in sizes if size > 64000 and rel not in escapes]
    return {
        "resource_symlinks": len(links),
        "resource_symlink_paths": _paths(links),
        "resource_symlink_escapes": len(escapes),
        "resource_symlink_escape_paths": _paths(escapes),
        "largest_resource": largest[0],
        "largest_resource_bytes": largest[1],
        "largest_resource_lines": largest[2],
        "files_over_51200": len(paged),
        "files_over_51200_paths": _paths(paged),
        "files_over_64000": len(multi_read),
        "files_over_64000_paths": _paths(multi_read),
        "long_line_count": len(long_lines),
        "long_line_files": _paths(list(dict.fromkeys(long_lines))),
        "hermes_unlisted_files": len(unlisted),
        "hermes_unlisted_dirs": _paths(list(dict.fromkeys(rel.split("/", 1)[0] for rel in unlisted))),
    }


def _is_price(line: str, match: re.Match[str]) -> bool:
    """A price ($4.00, $5 per month, $20 on its own) rather than an argument ($1, $1 /path/to/project)."""
    if _PRICE_TAIL_RE.match(line, match.end()) or _PRICE_HEAD_RE.search(line, 0, match.start()):
        return True
    return int(match.group(1)) > _MAX_ARG_INDEX and not _ARG_TAIL_RE.match(line, match.end())


def _dollar_n(body: str, first_line: int) -> dict[str, Any]:
    """Count ``$<number>`` tokens: price-like ones ($4.00, $5, $4 / $20 per MTok) versus placeholders ($1, $1 /path)."""
    prices, placeholders, lines = 0, 0, []
    for number, line in enumerate(body.splitlines(), first_line):
        for match in _DOLLAR_N_RE.finditer(line):
            if _is_price(line, match):
                prices += 1
                if number not in lines:
                    lines.append(number)
            else:
                placeholders += 1
    shown = ", ".join(map(str, lines[:5])) + (f" +{len(lines) - 5} more" if len(lines) > 5 else "")
    return {"dollar_literal_count": prices, "dollar_literal_lines": shown, "dollar_placeholder_count": placeholders}


def _codex_implicit_disabled(skill_path: Path) -> bool:
    policy_file = skill_path / "agents" / "openai.yaml"
    try:
        # Bounded: the file ships with the skill, and merge keys or aliases expand inside plain ``safe_load``.
        text = policy_file.read_text(encoding="utf-8") if policy_file.is_file() else None
        data = load_bounded_yaml(text, last_key_wins=True) if text is not None else None
    except (OSError, UnicodeDecodeError, StructuredDataError):
        return False
    policy = data.get("policy") if isinstance(data, dict) else None
    return isinstance(policy, dict) and policy.get("allow_implicit_invocation") is False


_HERMES_OS = {"linux": "linux", "macos": "darwin", "windows": "win32"}


def _excluded_os(platforms: Any) -> str:
    """Operating systems Hermes hides the skill on (it maps names, then prefix-matches sys.platform)."""
    if not platforms:
        return ""
    wanted = [str(p).lower().strip() for p in (platforms if isinstance(platforms, list) else [platforms])]
    mapped = [_HERMES_OS.get(p, p) for p in wanted]
    return ", ".join(os for os, sys_name in _HERMES_OS.items() if not any(sys_name.startswith(m) for m in mapped))


def _openclaw_gates(data: dict[str, Any]) -> str:
    metadata = data.get("metadata")
    claw = metadata.get("openclaw") if isinstance(metadata, dict) else None
    if not isinstance(claw, dict):
        return ""
    requires = claw.get("requires") if isinstance(claw.get("requires"), dict) else {}
    gates = [
        f"{key} {', '.join(map(str, value)) if isinstance(value, list) else value}"
        for key in ("bins", "anyBins", "env", "config")
        if (value := requires.get(key))
    ]
    if claw.get("os"):
        gates.append(f"os {', '.join(map(str, claw['os'])) if isinstance(claw['os'], list) else claw['os']}")
    return "; ".join(gates)


_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_CLAUDE_SHELLS = ("bash", "powershell")


def _claude_ignored_values(data: dict[str, Any]) -> list[str]:
    """Claude Code skill fields whose value it ignores, each with what it accepts."""
    ignored = []
    effort = data.get("effort")
    text = str(effort).strip().lower()
    whole_number = isinstance(effort, int) and not isinstance(effort, bool)
    whole_number = whole_number or (isinstance(effort, float) and effort.is_integer())
    numeric = whole_number or text.isdigit()
    if effort is not None and not numeric and text not in _CLAUDE_EFFORTS:
        ignored.append(f"effort '{effort}' (use {', '.join(_CLAUDE_EFFORTS)} or a number)")
    shell = data.get("shell")
    if shell is not None and str(shell).strip().lower() not in ("", *_CLAUDE_SHELLS):
        ignored.append(f"shell '{shell}' (use bash or powershell; Claude Code falls back to bash)")
    if _is_true(data.get("background")) and data.get("context") != "fork":
        ignored.append("background without context: fork")
    if "maxTurns" in data:
        ignored.append("maxTurns (an agent field, not a skill field)")
    return ignored


def skill_facts(
    skill_path: Path,
    catalog: Catalog | None = None,
    manifest: Path | None = None,
    canonical: Catalog | None = None,
) -> dict[str, Any]:
    """Compute the facts profile rules refer to (see profiles README).

    ``catalog`` describes the other skills installed alongside this one; without it the
    catalog facts are zero and catalog rules are skipped. ``manifest`` overrides
    manifest discovery when the check selected an explicit manifest file.
    """
    manifest, raw, text, fm_yaml, data = _read_manifest(skill_path, manifest)
    description = data.get("description")
    tools = data.get("allowed-tools")
    trigger = _TRIGGER_RE.search(description) if isinstance(description, str) else None
    when_to_use = data.get("when_to_use")
    # Claude Code lists "<description> - <when_to_use>" and cuts that whole text.
    claude_listing = (description if isinstance(description, str) else "") + (
        f" - {when_to_use}" if when_to_use is not None and str(when_to_use) else ""
    )
    root, depth = _install_root(skill_path)
    target = "none"
    if skill_path.is_symlink():
        resolved = skill_path.resolve()
        base = (Path(*_link_location_parts(skill_path)).parents[depth] if root else skill_path.parent).resolve()
        target = "inside_root" if base in resolved.parents else "outside_root"
    names = {p.name for p in skill_path.iterdir()} if skill_path.is_dir() else set()
    nested = (
        [p for p in _shipped_paths(skill_path) if p.name in SKILL_MANIFEST_VARIANTS and p.parent != skill_path]
        if skill_path.is_dir()
        else []
    )
    match = FRONTMATTER_PATTERN.match(text)
    body = match.group(2) if match else text
    custom = {k: v for k, v in data.items() if str(k) not in _KNOWN_FIELDS}
    platforms = data.get("platforms")
    name = _skill_name(skill_path, data)
    # pi compares real entry names; on a case-insensitive filesystem the
    # discovered manifest path carries the canonical spelling while the
    # entry is cased differently, so resolve the actual name first.
    actual_manifest_name = (
        manifest.name
        if manifest.name in names
        else next((n for n in names if n.casefold() == manifest.name.casefold()), manifest.name)
    )
    duplicate_keys = bool(_duplicate_frontmatter_keys(fm_yaml))
    tab_indent = _tab_indent_breaks_yaml(fm_yaml)
    # pi's YAML parser (eemeli/yaml) rejects duplicate keys and tab indentation,
    # so the skill is dropped and hidden findings must not suggest /skill:name.
    pi_dropped = duplicate_keys or tab_indent
    # The description as pi 1.6.0 resolves it (YAML 1.2 core: plain yes/on are strings).
    pi_description = _pi_description(fm_yaml)
    pi_hidden = _pi_top_level_bool(fm_yaml, "disable-model-invocation")
    # A file pi never discovers cannot hide the skill or need a value fix.
    # The ignore rules match the file pi reads, not the folder an explicit check selects.
    pi_ignore = _pi_ignored_by_rules(manifest if manifest is not None else skill_path)
    pi_rule_ignored = pi_ignore is not None
    # pi's scan of the root stops at the first SKILL.md above this skill, so it never sees the file
    # (a check of that manifest file itself selects the skill pi does load).
    selected = skill_path.absolute()
    pi_cutoff = (
        next((c for c in catalog.cutoffs if c != selected and c.parent in selected.parents), None) if catalog else None
    )
    # pi skips an ignored entry, or stops above it, before it ever compares the manifest name.
    pi_manifest_ignored = (
        not pi_rule_ignored
        and pi_cutoff is None
        and actual_manifest_name != "SKILL.md"
        and ("SKILL.md" in names or not actual_manifest_name.endswith(".md") or _pi_manifest_ignored(skill_path))
    )
    duplicates = catalog.duplicates(manifest, name) if catalog else []
    # Non-pi harnesses never discover pi's loose manifests: their name clashes
    # come from the canonical catalog (SKILL.md folders) only.
    canonical_dups = canonical.duplicates(manifest, name) if canonical is not None else duplicates
    lookalikes = (
        (canonical if canonical is not None else catalog).lookalikes(manifest)
        if canonical is not None or catalog
        else []
    )
    listed_catalog = canonical if canonical is not None else catalog
    return {
        "skill_name": name,
        "description_text": description if isinstance(description, str) else "",
        "install_root": root,
        "workspace_skills": root is None and skill_path.absolute().parent.name == "skills",
        "grouping_depth": depth,
        "manifest_name_exact": "SKILL.md" in names,
        "pi_manifest_ignored": pi_manifest_ignored,
        "pi_ignored_by_rules": pi_rule_ignored,
        "pi_ignore_file": pi_ignore[0] if pi_ignore else "",
        "pi_ignore_rule": pi_ignore[1] if pi_ignore else "",
        "pi_ancestor_manifest": pi_cutoff.relative_to(catalog.base).as_posix() if pi_cutoff else "",
        "pi_hidden_by_ancestor": pi_cutoff is not None,
        "nested_skill_md": bool(nested),
        "nested_skill_md_exact": any(p.name == "SKILL.md" and not p.is_symlink() for p in nested),
        "skill_md_symlink": manifest.is_symlink(),
        "skill_dir_symlink_target": target,
        "skill_md_bytes": len(raw),
        "skill_md_lines": len(text.splitlines()),
        "openclaw_read_chars": _openclaw_read_chars(text),
        # OpenCode strips front matter and wraps the body before its tool-output cut.
        "opencode_body_output_bytes": len(f'<skill_content name="{name}">\n# Skill: {name}\n\n{body.strip()}'.encode()),
        "opencode_body_output_lines": 3 + len(body.strip().splitlines()),
        "frontmatter_missing": manifest.is_file() and FRONTMATTER_PATTERN.match(text) is None,
        "description_missing": "description" not in data,
        "description_empty": isinstance(description, str) and not description.strip(),
        "description_type": type(description).__name__ if description is not None else "none",
        "description_codepoints": len(description) if isinstance(description, str) else 0,
        "claude_listing_text": claude_listing,
        "claude_listing_codepoints": len(claude_listing),
        "description_has_quote": isinstance(description, str) and '"' in description,
        "description_utf16_units": _utf16_units(description),
        "trigger_end": trigger.end() if trigger else None,
        "name_missing": "name" not in data,
        "frontmatter_bom": raw.startswith(b"\xef\xbb\xbf"),
        "frontmatter_duplicate_keys": duplicate_keys,
        "frontmatter_tab_indent": tab_indent,
        "allowed_tools_shape": "none"
        if tools is None
        else {str: "string", list: "list", dict: "map"}.get(type(tools), "other"),
        "disable_model_invocation": _is_true(data.get("disable-model-invocation")),
        "pi_disable_model_invocation": pi_hidden is True
        and not pi_dropped
        and not pi_rule_ignored
        and not pi_manifest_ignored,
        "pi_hidden_value_invalid": pi_hidden is False
        and not pi_dropped
        and not pi_rule_ignored
        and not pi_manifest_ignored
        and pi_cutoff is None
        and _is_true(data.get("disable-model-invocation")),
        "codex_implicit_disabled": _codex_implicit_disabled(skill_path),
        "claude_only_fields": ", ".join(f for f in _CLAUDE_ONLY_FIELDS if f in data),
        "claude_ignored_values": "; ".join(_claude_ignored_values(data)),
        "custom_fields": ", ".join(map(str, custom)),
        "custom_field_chars": sum(len(v) if isinstance(v, str) else len(yaml.safe_dump(v)) for v in custom.values()),
        "platforms": ", ".join(map(str, platforms)) if isinstance(platforms, list) else str(platforms or ""),
        "platforms_excluded": _excluded_os(platforms),
        "openclaw_gates": _openclaw_gates(data),
        "skill_md_chars": len(text),
        "skill_md_tokens": len(raw) // 4,
        "description_over": max(0, (len(description) if isinstance(description, str) else 0) - 1024),
        "utf16_over": max(0, (_utf16_units(description)) - 1024),
        # Hermes skill_view returns JSON (ensure_ascii=False, budget in code points): SKILL.md + description + ~400 chars.
        "hermes_view_chars": len(json.dumps(text, ensure_ascii=False))
        + len(json.dumps(description if isinstance(description, str) else "", ensure_ascii=False))
        + 400,
        **_dollar_n(body, text[: match.start(2)].count("\n") + 1 if match else 1),
        "uses_arguments_placeholder": "$ARGUMENTS" in body,
        "uses_claude_skill_dir": "${CLAUDE_SKILL_DIR}" in body,
        **_bundle_facts(skill_path, manifest),
        # Listing budgets follow what the harness actually scans: the canonical
        # catalog, not pi's census (which also holds pi-only loose manifests).
        "catalog_size": listed_catalog.size if listed_catalog else 0,
        "catalog_desc_chars": listed_catalog.desc_chars if listed_catalog else 0,
        # What this harness's own scan saw (pi census counts, Codex/Claude scan counts).
        "census_size": catalog.size if catalog else 0,
        "census_desc_chars": catalog.desc_chars if catalog else 0,
        "catalog_base": str(catalog.base) if catalog and catalog.base else "",
        "duplicate_name": bool(canonical_dups),
        "duplicate_paths": ", ".join(canonical_dups[:3]),
        "pi_duplicate_name": bool(duplicates),
        "pi_duplicate_paths": ", ".join(duplicates[:3]),
        "pi_description_text": pi_description or "",
        "pi_description_invalid": pi_description is None and not pi_dropped,
        "pi_not_loaded": (
            pi_dropped or pi_rule_ignored or pi_manifest_ignored or pi_cutoff is not None or pi_description is None
        ),
        "lookalike_names": ", ".join(lookalikes[:3]),
    }


_LOOKALIKE_OVERLAP = 0.95
_LOOKALIKE_MIN_WORDS = 4
_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "this",
        "that",
        "to",
        "use",
        "used",
        "user",
        "uses",
        "when",
        "with",
        "you",
        "your",
    ]
)


# Scripts written without spaces between words (Han, kana, Thai, Lao): compared as character pairs.
_UNSPACED_RUN = re.compile(r"([\u0e00-\u0eff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+)")


def _is_word_char(char: str) -> bool:
    return char.isalnum() or unicodedata.category(char).startswith("M")


@functools.lru_cache(maxsize=4096)
def _description_words(text: str) -> frozenset[str]:
    """Letters and digits in any script, lowercased, split on everything else, minus common English words."""
    words: set[str] = set()
    for keep, chars in groupby(unicodedata.normalize("NFKC", text).casefold(), _is_word_char):
        if not keep:
            continue
        for i, piece in enumerate(_UNSPACED_RUN.split("".join(chars))):
            if i % 2:
                words.update({piece[j : j + 2] for j in range(len(piece) - 1)} or {piece})
            elif piece and piece not in _STOP_WORDS:
                words.add(piece)
    return frozenset(words)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return 0.0 if a.isdisjoint(b) else len(a & b) / len(a | b)


@dataclass
class Catalog:
    """The skills installed together in one folder: what list budgets and name clashes depend on."""

    names: dict[Path, str]
    size: int
    desc_chars: int
    base: Path | None = None
    descriptions: dict[Path, str] | None = None
    # pi's scan of the folder stopped at these manifests: nothing below them is discovered.
    cutoffs: tuple[Path, ...] = ()

    @classmethod
    def of(
        cls,
        skills: list[Path],
        base: Path | None = None,
        manifests: dict[Path, Path] | None = None,
        pi_resolved: bool = False,
        cutoffs: list[Path] | None = None,
    ) -> Catalog:
        """Count the skills in one folder; ``pi_resolved`` measures descriptions as pi's parser resolves them."""
        names, descriptions, chars, unread = {}, {}, 0, 0
        for skill in skills:
            try:
                # Loose manifest files (pi's root .md skills) stand for their folder;
                # entries key on the manifest file so an explicit check can match it.
                folder = skill.parent if skill.is_file() else skill
                # A file entry is its own explicit manifest; a folder entry only uses
                # the manifest an explicit check selected for it.
                manifest, _, _, fm_yaml, data = _read_manifest(
                    folder, skill if skill.is_file() else (manifests or {}).get(folder.resolve())
                )
            except OSError:
                # A harness cannot list a skill it cannot open, so it is left out like any unreadable copy.
                unread += 1
                continue
            names[manifest.resolve()] = _skill_name(folder, data)
            description = data.get("description")
            if pi_resolved:
                # pi lists what its YAML 1.2 core parser resolves: plain yes and on stay strings.
                description = _pi_description(fm_yaml)
            chars += len(description) if isinstance(description, str) else 0
            descriptions[manifest.resolve()] = description if isinstance(description, str) else ""
        return cls(
            names=names,
            size=len(skills) - unread,
            desc_chars=chars,
            base=base,
            descriptions=descriptions,
            cutoffs=tuple(cutoffs or ()),
        )

    def lookalikes(self, manifest: Path) -> list[str]:
        """Other skills here whose description has nearly the same words as this one's."""
        descriptions = self.descriptions or {}
        own = manifest.resolve()
        words = _description_words(descriptions.get(own, ""))
        if len(words) < _LOOKALIKE_MIN_WORDS:
            return []
        return [
            self.names[other]
            for other, text in descriptions.items()
            if _jaccard(words, _description_words(text)) >= _LOOKALIKE_OVERLAP
            and other != own
            and self.names.get(other) != self.names.get(own)
        ]

    def duplicates(self, manifest: Path, name: str) -> list[str]:
        own = manifest.resolve()
        return [self._display(other) for other, other_name in self.names.items() if other_name == name and other != own]

    def _display(self, path: Path) -> str:
        base = (self.base or path.parent).resolve()
        return path.relative_to(base).as_posix() if base in path.parents else str(path)


def _find_skills(folder: Path) -> list[Path]:
    """Skill folders under ``folder``, symlinked ones included (Claude Code and Codex load those)."""
    found: set[Path] = set()
    for here, dirs, files in os.walk(folder, followlinks=True):
        path = Path(here).absolute()
        if path.is_symlink() and path.resolve() in {parent.resolve() for parent in path.parents}:
            dirs.clear()  # a link back to one of its own parent folders
            continue
        dirs[:] = [d for d in dirs if d not in SCAN_EXCLUDED_DIRS]
        if any(n in files for n in SKILL_MANIFEST_VARIANTS):
            found.add(Path(here))
    return sorted(s for s in found if not any(parent in found for parent in s.parents))


def _catalog_base(skill: Path) -> Path | None:
    """The skills folder a skill is installed in: a harness root, or a workspace ``skills/`` folder (OpenClaw)."""
    root, depth = _install_root(skill)
    if root is not None:
        # A skill sitting directly at the skills root (pi's loose manifests)
        # scans that root itself; parents[0] would start one folder above it.
        parts = _link_location_parts(skill)
        if "/".join(parts[-len(root.removeprefix("~/").split("/")) :]) == root.removeprefix("~/"):
            return skill.absolute()
        return skill.absolute().parents[depth]
    parent = skill.absolute().parent
    return parent if parent.name == "skills" else None


def _on_disk_spelling(path: Path, listdir: Any = os.listdir) -> Path:
    """*path* re-spelled component by component as the filesystem stores the names.

    On a case-insensitive volume the same file can be reached with a cased alias (macOS APFS keeps the alias
    through resolve()), which breaks every folder comparison and catalog key. Missing components stay as typed.
    """
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        try:
            names = listdir(current)
        except OSError:
            return absolute
        spelled = part if part in names else next((n for n in names if n.casefold() == part.casefold()), None)
        if spelled is None:
            return absolute
        current /= spelled
    return current


def _pi_skills_mode(base: Path) -> str | None:
    """How pi 1.6.0 scans *base*: "pi" roots keep loose .md files at the root, .agents/skills keeps them only nested.

    A root stored with other case (".PI/skills" on a case-insensitive volume) is the folder pi's lowercase default
    reaches, so a name that misses falls back to the folder identity, which keeps a distinct ".PI" apart from ".pi" on
    a case-sensitive volume.
    """
    absolute = base.absolute()
    posix = absolute.as_posix()
    for suffix, mode in _PI_ROOT_SUFFIXES:
        if posix.endswith(suffix):
            return mode
        words = suffix.strip("/").split("/")
        if len(absolute.parts) > len(words) and _same_directory(absolute, Path(*absolute.parts[: -len(words)], *words)):
            return mode
    return None


PI_IGNORE_FILES = (".gitignore", ".ignore", ".fdignore")


def _pi_add_ignore_line(patterns: list[str], line: str, prefix: str) -> None:
    """Add one .gitignore line the way pi's ignore setup does (dist/core/skills.js addIgnoreRules)."""
    trimmed = line.strip()
    if not trimmed or (trimmed.startswith("#") and not trimmed.startswith("\\#")):
        return
    pattern, negated = line, False
    if pattern.startswith("!"):
        negated, pattern = True, pattern[1:]
    elif pattern.startswith("\\!"):
        pattern = pattern[1:]
    pattern = pattern.removeprefix("/").lower()
    patterns.append(("!" if negated else "") + prefix.lower() + pattern)


# Plain scalars pi's parser (eemeli/yaml, YAML 1.2 core) resolves away from a
# string: booleans, null and numbers. YAML 1.1 words like "yes" stay strings.
_CORE_NON_STRING = re.compile(
    r"^(?:[+-]?(?:[0-9]+|[0-9]*\.[0-9]+)(?:[eE][+-]?[0-9]+)?|0x[0-9a-fA-F]+|0o[0-7]+|"
    r"true|True|TRUE|false|False|FALSE|null|Null|NULL|~)$"
)


def _pi_frontmatter(fm_yaml: str, *, reject_duplicate_keys: bool = False):
    """Parse frontmatter into a node tree the way pi's parser (eemeli/yaml, YAML 1.2 core) sees it.

    Raw parser events keep what the composer erases: explicit tags on plain
    scalars and on merge keys. Returns ``(root, anchors)`` or ``None`` when the
    text is not valid YAML (bad syntax, and, when ``reject_duplicate_keys``,
    a repeated top-level key).
    """
    from yaml.events import (
        AliasEvent,
        MappingEndEvent,
        MappingStartEvent,
        ScalarEvent,
        SequenceEndEvent,
        SequenceStartEvent,
    )

    try:
        events = list(yaml.parse(fm_yaml))
    except (yaml.YAMLError, RecursionError, ValueError, OverflowError):
        # ValueError, or OverflowError on Python 3.12: PyYAML's scanner raises on an escape outside Unicode
        # (``"\U00110000"``, ``"\UFFFFFFFF"``), which is unparseable frontmatter like any other syntax error.
        return None
    anchors: dict[str, tuple] = {}

    def walk(index: int) -> tuple[tuple, int]:
        event = events[index]
        index += 1
        if isinstance(event, ScalarEvent):
            node = ("scalar", event)
            if event.anchor:
                anchors[event.anchor] = node
            return node, index
        if isinstance(event, AliasEvent):
            return ("alias", event.anchor), index
        mapping = isinstance(event, MappingStartEvent)
        node: tuple = ("mapping" if mapping else "sequence", [], event.anchor, event.tag)
        if event.anchor:
            anchors[event.anchor] = node
        end = MappingEndEvent if mapping else SequenceEndEvent
        while not isinstance(events[index], end):
            if mapping:
                key_node, index = walk(index)
            value_node, index = walk(index)
            node[1].append((key_node, value_node) if mapping else value_node)
        return node, index + 1

    try:
        pos = 0
        while pos < len(events) and not isinstance(
            events[pos], (MappingStartEvent, SequenceStartEvent, ScalarEvent, AliasEvent)
        ):
            pos += 1
        root, _ = walk(pos)
    except (IndexError, RecursionError, yaml.YAMLError):
        return None
    if reject_duplicate_keys and root[0] == "mapping":
        seen: set[str] = set()
        for key_node, _ in root[1]:
            if key_node[0] == "scalar" and key_node[1].value in seen:
                return None  # duplicate keys make the document unparseable for pi
            if key_node[0] == "scalar":
                seen.add(key_node[1].value)
    return root, anchors


def _pi_node_string(node: tuple, anchors: dict[str, tuple]) -> str | None:
    """The string pi's YAML 1.2 core schema resolves *node* to, or ``None`` if it is not a string."""
    if node[0] == "alias":
        node = anchors.get(node[1]) or ("missing",)
    if node[0] != "scalar":
        return None
    event = node[1]
    if event.tag not in (None, "tag:yaml.org,2002:str"):
        return None  # an explicit bool/int/float/null tag resolves away from string
    if event.tag == "tag:yaml.org,2002:str" or event.style is not None:
        return event.value  # quoted or explicitly tagged strings stay strings
    return event.value if event.value and _CORE_NON_STRING.match(event.value) is None else None


def _pi_description(fm_yaml: str) -> str | None:
    """The description as pi resolves it: ``None`` when absent, non-string, or empty."""
    parsed = _pi_frontmatter(fm_yaml, reject_duplicate_keys=True) if fm_yaml else None
    if parsed is None or parsed[0][0] != "mapping":
        return None
    root, anchors = parsed
    for key_node, value_node in root[1]:
        if (
            key_node[0] == "scalar"
            and key_node[1].value == "description"
            and key_node[1].tag
            in (
                None,
                "tag:yaml.org,2002:str",
            )
        ):
            resolved = _pi_node_string(value_node, anchors)
            return resolved if resolved and resolved.strip() else None
    return None


def _pi_loadable(manifest: Path) -> bool:
    """Whether pi 1.6.0 loads *manifest*: valid frontmatter (no duplicate keys) with a non-empty description."""
    try:
        raw = manifest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    match = FRONTMATTER_PATTERN.match(raw)
    if match is None:
        return False
    return _pi_description(match.group(1)) is not None


def _pi_manifests(base: Path, cutoffs: list[Path] | None = None) -> list[Path]:
    """Manifest files pi 1.6.0 accepts under a skills root.

    ``cutoffs`` collects the exact ``SKILL.md`` files that stopped the scan; pi never looks below them.

    Default roots follow ``collectSkillEntries`` (dist/core/package-manager.js): a loose
    ``.md`` file (any name) loads directly in a ``.pi`` root (mode "pi") and nested under
    ``.agents/skills`` (mode "agents"). A directory pi is given explicitly keeps loose files
    at its own root instead (``loadSkillsFromDirInternal``, dist/core/skills.js), which is
    also how a non-default root is modelled here. A folder short-circuits on the exact
    ``SKILL.md`` spelling — a differently cased sibling is invisible to it — while subfolders
    recurse. Entries matched by the root's ignore files are skipped, and only files whose
    frontmatter parses with a description load.
    """
    mode = _pi_skills_mode(base) or "pi"

    def scan(folder: Path, root_level: bool, patterns: list[str]) -> list[Path]:
        if not os.access(folder, os.X_OK):
            return []  # listed or not, nothing in a folder that cannot be searched can be opened
        try:
            children = sorted(folder.iterdir())
        except OSError:
            return []
        prefix = "" if folder == base else folder.relative_to(base).as_posix() + "/"
        for name in PI_IGNORE_FILES:
            path = folder / name
            if path.is_file():
                try:
                    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for line in lines:
                    _pi_add_ignore_line(patterns, line, prefix)
        spec = pathspec.GitIgnoreSpec.from_lines(patterns)

        def ignored(child: Path, directory: bool) -> bool:
            rel = child.relative_to(base).as_posix().lower()
            return bool(spec.match_file(rel + "/" if directory else rel))

        # pi compares entry names exactly, so on a case-insensitive filesystem
        # skill.md is not the canonical spelling here.
        canonical = next((c for c in children if c.name == "SKILL.md"), None)
        if canonical is not None and canonical.is_file() and not ignored(canonical, False):
            if cutoffs is not None:
                cutoffs.append(canonical)
            return [canonical] if _pi_loadable(canonical) else []
        found: list[Path] = []
        for child in children:
            if child.name.startswith(".") or child.name == "node_modules":
                continue
            is_dir = child.is_dir()
            if ignored(child, is_dir):
                continue
            if is_dir:
                found.extend(scan(child, False, patterns))
            elif (
                child.is_file()
                and child.name.endswith(".md")
                and (mode == "agents") != root_level
                and _pi_loadable(child)
            ):
                found.append(child)
        return found

    return scan(base, True, [])


def _catalog_of(
    group: list[Path], manifests: dict[Path, Path] | None = None, cutoffs: list[Path] | None = None
) -> Catalog:
    base = _catalog_base(group[0])
    if base is not None:
        if _pi_skills_mode(base) is not None:
            # pi's own discovery: every loose .md file it loads is its own skill;
            # an empty census stands, ignore rules may exclude everything.
            return Catalog.of(_pi_manifests(base, cutoffs), base, manifests, pi_resolved=True, cutoffs=cutoffs)
        return Catalog.of(_find_skills(base) or group, base, manifests)
    return Catalog.of(
        group, Path(os.path.commonpath([s.resolve() for s in group])) if len(group) > 1 else None, manifests
    )


def facts_for(
    skills: list[Path],
    profiles: list[dict[str, Any]] | None = None,
    manifests: dict[Path, Path] | None = None,
    unreadable: dict[Path, OSError] | None = None,
) -> dict[Path, dict[str, Any]]:
    """Facts per skill, with the catalog they are installed in.

    A skill installed in a skills folder (e.g. ``.claude/skills``, or an OpenClaw workspace ``skills/``) is
    measured against everything installed in that folder, and skills in different folders are separate
    installations. Skills outside any skills folder that are given together form their own catalog.

    ``profiles`` are the harnesses being checked: only the user-level skills folders they read are searched for
    same-named copies (every known folder when omitted). ``manifests`` maps a skill folder
    to the manifest file an explicit check selected for it. ``unreadable`` collects each skill whose
    files cannot be read, with the error, in place of facts; without it that error is raised.
    """
    # A path spelled with a cased alias of the on-disk name is the same skill: compare and key by the stored spelling.
    spelled = functools.partial(_on_disk_spelling, listdir=functools.cache(os.listdir))  # skills share their parents
    on_disk = {skill: spelled(skill) for skill in skills}
    explicit = {spelled(folder).resolve(): spelled(file) for folder, file in (manifests or {}).items()}
    groups: dict[Path | None, list[Path]] = {}
    for skill in skills:
        base = _catalog_base(on_disk[skill])
        groups.setdefault(base.resolve() if base else None, []).append(on_disk[skill])
    catalogs: dict[Path, Catalog] = {}
    for group in groups.values():
        cutoffs: list[Path] = []
        catalogs.update(dict.fromkeys(group, _catalog_of(group, explicit, cutoffs)))
    user_roots = None if profiles is None else {r for p in profiles for r in p.get("roots", {}).get("user", [])}
    user_skills: dict[Path, dict[Path, str]] = {}
    # Canonical-catalog name clashes for non-pi harnesses sharing a pi-mode folder.
    canonical: dict[Path, Catalog] = {}
    for base_, members in groups.items():
        if base_ is not None and _pi_skills_mode(base_) is not None:
            canon = Catalog.of(_find_skills(base_) or members, base_, explicit)
            canonical.update(dict.fromkeys(members, canon))
    facts: dict[Path, dict[str, Any]] = {}
    for skill in skills:
        try:
            facts[skill] = skill_facts(
                on_disk[skill],
                catalogs[on_disk[skill]],
                explicit.get(on_disk[skill].resolve()),
                canonical.get(on_disk[skill]),
            )
        except OSError as exc:
            if unreadable is None:
                raise
            unreadable[skill] = exc
    for skill_facts_ in facts.values():
        skill_facts_["user_copies"] = _user_copies(skill_facts_, user_skills, user_roots)
    return facts


def _project_root(facts: dict[str, Any]) -> str | None:
    """The root a project skill is installed in: a harness root, or an OpenClaw workspace ``skills/`` folder."""
    return "skills" if facts["workspace_skills"] else facts["install_root"]


def _named_skills(folder: Path) -> dict[Path, str]:
    """Skills under a folder and their names; one that cannot be read is left out."""
    try:
        found = _find_skills(folder) if folder.is_dir() else []
    except OSError:
        return {}
    names = {}
    for skill in found:
        try:
            names[skill] = _skill_name(skill, _read_manifest(skill)[4])
        except OSError:
            continue
    return names


def _user_copies(
    facts: dict[str, Any], cache: dict[Path, dict[Path, str]], user_roots: set[str] | None = None
) -> list[tuple[str, str, int]]:
    """``(root, path, depth)`` of same-named skills in the user-level roots, for a skill installed in a project root.

    ``depth`` counts the grouping folders between the root and the copy. ``user_roots`` limits which roots are searched.
    """
    project_root = _project_root(facts)
    if project_root is None or project_root.startswith("~/"):
        return []
    try:
        home = Path.home()
    except (KeyError, RuntimeError):
        return []
    copies = []
    for root in _KNOWN_ROOTS:
        if user_roots is not None and f"~/{root}" not in user_roots:
            continue
        folder = home / root
        if folder not in cache:
            cache[folder] = _named_skills(folder)
        for skill, name in cache[folder].items():
            if name == facts["skill_name"]:
                parts = skill.relative_to(folder).parts
                copies.append((f"~/{root}", f"~/{root}/{'/'.join(parts)}", len(parts) - 1))
    return copies


def _utf16_units(value: Any) -> int:
    return len(value.encode("utf-16-le", "surrogatepass")) // 2 if isinstance(value, str) else 0


def listing_fact(profile: dict[str, Any], facts: dict[str, Any], key: str, default: str) -> str:
    """Fact name for this profile's catalog row counts (e.g. pi counts its own census)."""
    name = (profile.get("listing") or {}).get(key, default)
    return name if facts.get(name) is not None else default


def listed_description(profile: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """What the profile says this harness puts in the model's skill list for the description."""
    listing = profile.get("listing") or {}
    dropped_when = listing.get("dropped_when")
    if dropped_when and facts.get(dropped_when):
        # The harness never loaded this file (unparseable or undiscovered):
        # nothing is listed at all, and no invocation works either.
        return {"mode": "dropped", "text": ""}
    hidden_when = listing.get("hidden_when")
    if hidden_when and facts.get(hidden_when):
        # The harness omits the skill from the model list entirely; the explicit
        # invocation that still works is reported by its own finding.
        return {"mode": "hidden", "text": ""}
    text = facts[listing.get("text_fact", "description_text")]
    budget = listing.get("budget") or {}
    over_budget = facts["catalog_size"] and (
        facts["catalog_desc_chars"] > (facts.get("list_budget_chars") or budget.get("desc_chars", float("inf")))
        or facts["catalog_size"] > budget.get("skills", float("inf"))
    )
    limit = listing.get("drop_over_utf16")
    if limit and facts["description_utf16_units"] > limit:
        return {"mode": "dropped", "text": ""}
    if not text or (listing.get("name_only_over") and len(text) > listing["name_only_over"]):
        return {"mode": "name_only", "text": ""}
    cut = budget.get("cut") if over_budget else listing.get("cut")
    if over_budget and not cut:
        return {"mode": "shortened", "text": ""}
    if cut and len(text) > cut:
        return {"mode": "cut", "text": text[:cut], "limit": cut}
    return {"mode": "full", "text": text}


class _Rule:
    _ALLOWED = (
        ast.Expression,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.UnaryOp,
        ast.Not,
        ast.Compare,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Attribute,
        ast.List,
        ast.Tuple,
        ast.Eq,
        ast.NotEq,
        ast.Gt,
        ast.GtE,
        ast.Lt,
        ast.LtE,
        ast.In,
        ast.NotIn,
        ast.Is,
        ast.IsNot,
    )

    @classmethod
    def evaluate(cls, expression: str, names: dict[str, Any], strict: bool = False) -> bool:
        """Whether the expression holds. ``strict`` is the check without a target: every name must be known, every
        operand and every link of a chained comparison is evaluated, and an attribute needs a mapping."""
        tree = _parse_rule(expression, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, cls._ALLOWED):
                raise ValueError(f"Unsupported rule expression: {expression}")
            if strict and isinstance(node, ast.Name) and node.id not in names:
                raise KeyError(node.id)
        return bool(cls._eval(tree.body, names, strict))

    @classmethod
    def _eval(cls, node: ast.AST, names: dict[str, Any], strict: bool = False) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return names[node.id]
        if isinstance(node, ast.Attribute):
            value = cls._eval(node.value, names, strict)
            if strict and value is not None and not hasattr(value, "get"):
                raise AttributeError(f"a {type(value).__name__} value has no attribute {node.attr!r}")
            return (value or {}).get(node.attr, [])
        if isinstance(node, (ast.List, ast.Tuple)):
            return [cls._eval(e, names, strict) for e in node.elts]
        if isinstance(node, ast.UnaryOp):
            return not cls._eval(node.operand, names, strict)
        if isinstance(node, ast.BoolOp):
            values = (list if strict else iter)(cls._eval(v, names, strict) for v in node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare):
            left = cls._eval(node.left, names, strict)
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                right = cls._eval(comparator, names, strict)
                # No ordering or ``in`` holds when a side has no value. ``x not in fact`` does: nothing is in such a fact.
                if (left is None or right is None) and not isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                    ok = isinstance(op, ast.NotIn) and left is not None
                else:
                    ok = {
                        ast.Eq: lambda a, b: a == b,
                        ast.NotEq: lambda a, b: a != b,
                        ast.Gt: lambda a, b: a > b,
                        ast.GtE: lambda a, b: a >= b,
                        ast.Lt: lambda a, b: a < b,
                        ast.LtE: lambda a, b: a <= b,
                        ast.In: lambda a, b: a in b,
                        ast.NotIn: lambda a, b: a not in b,
                        ast.Is: lambda a, b: a is b,
                        ast.IsNot: lambda a, b: a is not b,
                    }[type(op)](left, right)
                if not (ok or strict):
                    return False
                left = right
            return True
        raise ValueError("Unsupported rule expression")


def model_config(profile: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve the user's setup for one profile: ``context_tokens`` (0 = unknown), ``custom_provider`` and
    ``explicit_invocation`` (skills are activated by an explicit mention rather than opened by the model) and
    ``headless`` (a non-interactive run, e.g. ``claude -p``, with default permissions) and ``native_root``
    (evaluate as if installed in each harness's own skills root, so root rules are skipped). ``plugin_skill``
    identifies a bundled plugin component so rules specific to installed skills can exclude it. ``harness_versions``
    maps a harness to the release the user runs; a release other than the profile's verified one adds an advisory.

    An unknown window falls back to the profile's ``config_defaults`` for a custom provider when one is set.
    """
    config = config or {}
    custom = bool(config.get("custom_provider", False))
    tokens = int(config.get("context_tokens") or 0)
    if not tokens and custom:
        tokens = int(profile.get("config_defaults", {}).get("custom_provider_context_tokens", 0))
    explicit = bool(config.get("explicit_invocation", False))
    headless = bool(config.get("headless", False))
    native_root = bool(config.get("native_root", False))
    versions = config.get("harness_versions") or {}
    return {
        "harness_version": str(versions.get(profile["harness"], "")),
        "context_tokens": tokens,
        "custom_provider": custom,
        "explicit_invocation": explicit,
        "headless": headless,
        "native_root": native_root,
        "plugin_skill": bool(config.get("plugin_skill", False)),
    }


def listing_budget_chars(profile: dict[str, Any], context_tokens: int) -> int:
    """Characters the harness reserves for the skill list: a share of the context window when the profile
    gives ``chars_per_context_token`` and the window is known, else the fixed ``desc_chars`` (0 = no budget)."""
    budget = (profile.get("listing") or {}).get("budget") or {}
    per_token = budget.get("chars_per_context_token")
    if per_token and context_tokens:
        return int(context_tokens * per_token)
    return int(budget.get("desc_chars", 0))


def version_finding(profile: dict[str, Any], declared: str) -> dict[str, str] | None:
    """Advisory for a harness release other than the one the profile was verified on."""
    checked = str(profile.get("verified", {}).get("version", ""))
    if not declared or declared == checked or checked.startswith(f"{declared} "):
        return None
    return {
        "id": "VERSION-UNVERIFIED",
        "effect": "advisory",
        "message": f"Profile verified on {checked}; you run {declared}, so its rules may not hold.",
        "fix": "Check the findings on that release, or run the version the profile was verified on.",
    }


def _rule_names(profile: dict[str, Any], facts: dict[str, Any], setup: dict[str, Any]) -> dict[str, Any]:
    """Everything a profile rule can name: skill facts, the model setup, ``always`` and ``roots`` (every root, with
    ``roots.project`` and ``roots.user`` for the groups)."""
    roots = profile.get("roots", {})
    all_roots = [*roots.get("project", []), *roots.get("user", [])]
    return {**facts, **setup, "always": True, "roots": _RootList(all_roots, roots)}


def _rule_fires(expression: str, names: dict[str, Any]) -> bool:
    if "install_root" in expression and (names["install_root"] is None or names["native_root"]):
        return False
    if "catalog_" in expression and not names["catalog_size"]:
        return False
    return expression == "always" or _Rule.evaluate(expression, names)


def _finds_at_depth(profile: dict[str, Any], names: dict[str, Any], root: str, depth: int) -> bool:
    """Whether the profile's grouping rules still let it find a skill ``depth`` folders below the user root ``root``.

    The rules read the same names as in :func:`evaluate_profile`, with the install root and depth of that copy.
    A rule that cannot be evaluated is ignored here so it cannot stop a user-copy lookup.
    """
    copy = {**names, "install_root": root, "workspace_skills": False, "grouping_depth": depth}
    for rule in profile.get("rules", []):
        if rule["effect"] != "not_loaded" or "grouping_depth" not in str(rule["when"]):
            continue
        try:
            if _rule_fires(str(rule["when"]), copy):
                return False
        except (KeyError, SyntaxError, TypeError, ValueError):
            continue
    return True


def _rule_context(
    profile: dict[str, Any], facts: dict[str, Any], config: dict[str, Any] | None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The model setup, the facts and the names that one profile's rules read for one skill."""
    roots = profile.get("roots", {})
    setup = model_config(profile, config)
    facts = {
        "user_copies": [],
        **facts,
        "list_budget_chars": listing_budget_chars(profile, setup["context_tokens"]),
        "user_copy": False,
        "user_copy_paths": "",
    }
    names = _rule_names(profile, facts, setup)
    user_copies = (
        [
            path
            for root, path, depth in facts.get("user_copies", [])
            if root in roots.get("user", []) and _finds_at_depth(profile, names, root, depth)
        ]
        if _project_root(facts) in roots.get("project", [])
        else []
    )
    facts = {**facts, "user_copy": bool(user_copies), "user_copy_paths": ", ".join(user_copies[:3])}
    return setup, facts, _rule_names(profile, facts, setup)


@functools.cache
def _no_target_facts() -> dict[str, Any]:
    """The facts of a skill that is not there, which every skill has. The two with no value there get a stand-in."""
    return {**skill_facts(_NO_TARGET), "install_root": "", "trigger_end": 0}


def _rule_error(label: str, rule: dict[str, Any], error: Exception) -> ProfileError:
    """The error for a rule that cannot be evaluated; ``label`` names the profile."""
    if isinstance(error, KeyError):
        return ProfileError(f"{label}: rule {rule['id']} reads the fact {error}, which this version does not provide")
    return ProfileError(f"{label}: cannot evaluate rule {rule['id']}: {error}")


def _rule_findings(
    label: str, rules: list[dict[str, Any]], names: dict[str, Any], facts: dict[str, Any], fires=_Rule.evaluate
) -> list[dict[str, str]]:
    """A finding for each rule whose ``when`` fires. A rule that cannot be evaluated raises ``ProfileError``."""
    findings = []
    for rule in rules:
        try:
            if not fires(str(rule["when"]), names):
                continue
        except (KeyError, AttributeError, TypeError) as exc:
            raise _rule_error(label, rule, exc) from exc
        finding = {"id": rule["id"], "effect": rule["effect"], "message": _fill(rule["message"], facts)}
        for key in ("fix", "versions", "outcome", "confidence"):
            if rule.get(key):
                finding[key] = _fill(rule[key], facts)
        findings.append(finding)
    return findings


def evaluate_profile(
    profile: dict[str, Any], facts: dict[str, Any], config: dict[str, Any] | None = None
) -> HarnessResult:
    """Evaluate one profile's rules against precomputed skill facts (stricter effect wins).

    ``config`` describes the user's model setup (see :func:`model_config`); rules read it as
    ``context_tokens``, ``custom_provider``, ``explicit_invocation`` and ``headless``. Without it, rules assume an
    unknown context, a native provider, model-initiated activation and an interactive session.

    A rule that cannot be evaluated raises ``ProfileError``. :func:`load_profiles` refuses most of them first.
    """
    setup, facts, names = _rule_context(profile, facts, config)
    findings = _rule_findings(f"{profile['harness']} profile", profile.get("rules", []), names, facts, _rule_fires)
    worst = max((_EFFECT_RANK[finding["effect"]] for finding in findings), default=-1)
    status = "not_loaded" if worst == 2 else "degraded" if worst == 1 else "loads"
    verified = profile.get("verified", {})
    if drift := version_finding(profile, setup["harness_version"]):
        findings.append(drift)
    return HarnessResult(
        harness=profile["harness"],
        display_name=profile.get("display_name", profile["harness"]),
        status=status,
        version=str(verified.get("version", "")),
        verified_date=str(verified.get("date", "")),
        findings=findings,
        listed=listed_description(profile, facts),
        catalog={
            "size": facts[listing_fact(profile, facts, "size_fact", "catalog_size")],
            "desc_chars": facts[listing_fact(profile, facts, "chars_fact", "catalog_desc_chars")],
            "folder": facts["catalog_base"],
        },
    )


def _fill(text: str, facts: dict[str, Any]) -> str:
    """Substitute ``{fact}`` placeholders; numbers get thousands separators."""

    def value(match: re.Match[str]) -> str:
        fact = facts.get(match.group(1), match.group(0))
        return f"{fact:,}" if isinstance(fact, int) and not isinstance(fact, bool) else str(fact)

    return _FACT_RE.sub(value, str(text))


class _RootList(list):
    def __init__(self, items: list[str], groups: dict[str, Any]) -> None:
        super().__init__(items)
        self._groups = groups

    def get(self, key: str, default: Any = None) -> Any:
        return self._groups.get(key, default)


def evaluate_harnesses(
    skill_path: Path,
    harnesses: str | list[str] = "all",
    profiles_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> list[HarnessResult]:
    """Evaluate one skill (and the catalog it is installed in) against the selected profiles."""
    profiles = load_profiles(harnesses, profiles_dir)
    facts = facts_for([skill_path], profiles)[skill_path]
    return [evaluate_profile(profile, facts, config) for profile in profiles]
