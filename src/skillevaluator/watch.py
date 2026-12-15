# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Watch skill folders and rerun offline Tier 1 checks when files change."""

from __future__ import annotations

import os
import stat
import time
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from skillevaluator.constants import QUALITY_DEFAULT_MIN_SCORE, SCAN_EXCLUDED_DIRS, SKILL_MANIFEST_VARIANTS
from skillevaluator.precommit import CHECKS, _has_skill_manifest, run_precommit, skill_root_for
from skillevaluator.utils.rich_markup import strip_terminal_controls
from skillevaluator.utils.tier2_paths import is_link_or_reparse

# Poll period and debounce window. Editor save bursts that land inside one
# interval produce a single rerun.
DEFAULT_INTERVAL_SECONDS = 0.5
# Upper bound for --interval, so a huge value fails at parse time instead of
# overflowing time.sleep() after the first scan.
MAX_INTERVAL_SECONDS = 3600.0

# A regular file is stamped with its mtime and size. A link is stamped with
# its target text, read without following it.
FileStamp = tuple[int, int] | str
# The watch loop keys file stamps by path string: hashing a ``Path`` per file
# on every poll costs more than listing the folders.
Stamps = dict[str, FileStamp]
Groups = dict[Path | None, Stamps]
# Stamp for a folder inside a skill. Only its presence matters (the quality
# validator picks resource-based checks when ``assets/`` exists, even empty),
# and folder mtimes move with every file save, so the stamp is constant.
FOLDER_STAMP: FileStamp = (0, -1)
# Extra folder names pruned only by watch, on top of ``SCAN_EXCLUDED_DIRS``
# (shared with Tier 1 and other scanners, which stay unchanged).
_WATCH_EXTRA_EXCLUDED_DIRS: frozenset[str] = frozenset({"site-packages"})
_WATCH_EXCLUDED_DIRS: frozenset[str] = SCAN_EXCLUDED_DIRS | _WATCH_EXTRA_EXCLUDED_DIRS
# PEP 405 virtualenv marker file. Any folder below the watch root whose listing
# contains a regular file with this name is pruned from the watch walk.
_PYVENV_MARKER = "pyvenv.cfg"


class SupportsPrint(Protocol):
    """The slice of ``rich.console.Console`` the watch loop prints through."""

    def print(self, *objects: object, **kwargs: object) -> None: ...


def watch_loop(
    paths: Sequence[str | Path],
    *,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    min_score: int = QUALITY_DEFAULT_MIN_SCORE,
    quality_config: Path | None = None,
    console: SupportsPrint,
    sleep: Callable[[float], None] = time.sleep,
    max_cycles: int | None = None,
) -> int:
    """Run offline checks once, then rerun them for skill roots whose files change.

    *interval* is the poll period and the debounce window: a changed skill is
    checked after a later poll sees the same mtimes and sizes for its files, so
    a burst of saves becomes one run. Each skill settles on its own, so a skill
    that keeps changing does not hold back a stable edit in another one. A
    rerun of a nested skill also reruns the skills that enclose it, whose
    checks read the nested files. With
    no *paths*, the current directory is watched. ``KeyboardInterrupt``
    (Ctrl-C) returns 0, also while startup resolves the paths. A missing
    path, or a file outside every skill, returns 1 before any check runs.
    A symlinked folder argument is watched at its target. A failing check is
    printed and does not change the exit code. *min_score* and
    *quality_config* are passed to the quality check as ``precommit-run``
    passes them, so watch scores a skill the way the pre-commit hook does.

    Each poll observes the watched tree once: a single ``os.scandir`` pass
    per folder discovers the skill roots, applies the link and exclusion
    checks, and records the file stamps, grouped by skill as they are read.

    *sleep* and *max_cycles* let tests advance the loop without waiting.
    ``max_cycles`` counts polls after the initial run; ``None`` polls until interrupted.
    """
    try:
        # Path resolution stats files and lists ancestor folders, so it sits
        # inside the handler: Ctrl-C during startup still returns 0.
        watch_paths, error = resolve_watch_paths(paths)
        if error is not None:
            _print(console, f"watch: {error}")
            return 1
        roots, baseline = _scan(watch_paths)
        checked, lost = _run_checks(roots, min_score=min_score, quality_config=quality_config, console=console)
        # Skills whose last printed result is still on screen. One that is no
        # longer discovered gets a single ``gone`` line instead of silence.
        known = list(checked)
        pending: dict[Path, Stamps] = {}
        # Enclosing skills a nested rerun skipped while their own files were
        # settling, and skills whose checks were interrupted (a gone line
        # printed while their manifest was missing, or only part of ``CHECKS``
        # printed). They owe a full check even if their files match baseline.
        stale: set[Path] = lost
        _, after = _scan(watch_paths)
        _advance(baseline, pending, checked, after)
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            sleep(interval)
            cycles += 1
            previous_roots = roots
            roots, current_groups = _scan(watch_paths)
            roots_changed = roots != previous_roots
            if roots_changed:
                # Only a discovered or lost skill moves files between roots.
                baseline = _group(_flatten(baseline), roots)
            pending = {root: files for root, files in pending.items() if root in current_groups}
            stale &= current_groups.keys()
            gone = [root for root in known if root not in current_groups]
            known = [root for root in known if root in current_groups]
            if roots_changed:
                # A skill discovered again after a gone line owes a check even if
                # its files match the baseline: regrouping hands a nested skill
                # back the stamps its enclosing skill kept while it was away.
                # Set lookups keep this linear in the number of skills.
                stale.update(set(roots).difference(previous_roots, known))
            ready: list[Path] = []
            for root in roots:
                files = current_groups.get(root, {})
                if files == baseline.get(root, {}) and root not in stale:
                    pending.pop(root, None)
                elif pending.get(root) != files:
                    pending[root] = files
                else:
                    ready.append(root)
            ready = _with_enclosing(ready, roots, pending, stale)
            # Files outside every root, including those of a skill that
            # disappeared, are never checked; keep the baseline current.
            baseline[None] = current_groups.get(None, {})
            if not ready and not gone:
                continue
            for root in ready:
                baseline[root] = current_groups.get(root, {})
                pending.pop(root, None)
                stale.discard(root)
            checked, lost = _run_checks(
                ready, gone=gone, min_score=min_score, quality_config=quality_config, console=console
            )
            known = [root for root in known if root not in ready] + checked
            # A manifest missing during a skill's checks can return with its
            # old stamps mid-pass (leaving a gone line or only part of
            # ``CHECKS`` on screen) or before the next poll; keep it stale so
            # it gets one full check even though its files match baseline.
            stale |= lost
            if checked:
                _, after = _scan(watch_paths)
                _advance(baseline, pending, checked, after)
    except KeyboardInterrupt:
        return 0
    return 0


def _with_enclosing(
    ready: Sequence[Path],
    roots: Sequence[Path],
    pending: dict[Path, Stamps],
    stale: set[Path],
) -> list[Path]:
    """Add every skill that encloses a ready skill, in *roots* order.

    An edit belongs to the deepest skill, but an enclosing skill's checks
    read the nested files too (the quality validator walks its whole tree),
    so its verdict can change as well. An enclosing skill whose own files
    are still settling waits for its own quiet poll and is added to *stale*,
    so it still reruns then even if its own files return to their baseline.
    """
    if not ready:
        return []
    ready_set = set(ready)
    for root in roots:
        if root in ready_set or not any(root in inner.parents for inner in ready):
            continue
        if root in pending:
            stale.add(root)
        else:
            ready_set.add(root)
    return [root for root in roots if root in ready_set]


def _group(stamps: Stamps, roots: Sequence[Path]) -> Groups:
    """Split *stamps* by owning skill root; files outside every root go under ``None``."""
    groups: Groups = {root: {} for root in roots}
    root_set = frozenset(roots)
    for path, stamp in stamps.items():
        groups.setdefault(_owning_root(Path(path), root_set), {})[path] = stamp
    return groups


def _flatten(groups: Groups) -> Stamps:
    flat: Stamps = {}
    for files in groups.values():
        flat.update(files)
    return flat


def _advance(
    baseline: Groups,
    pending: dict[Path, Stamps],
    checked: Sequence[Path],
    after: Groups,
) -> None:
    """Mark checked roots that changed while their checks ran as pending.

    *baseline* already holds what each checked root looked like when its
    checks started. A root whose files moved during the run stays pending, so
    the next quiet poll checks it once instead of treating the newer mtimes
    as already seen.
    """
    for root in checked:
        files = after.get(root, {})
        if files != baseline.get(root, {}):
            pending[root] = files


def resolve_watch_paths(paths: Sequence[str | Path]) -> tuple[list[Path], str | None]:
    """Map watch arguments to the folders to watch, or return an error message.

    A file maps to the skill folder that holds it (for a symlinked file, the
    folder that holds the link) and a symlinked folder to its target. With no
    *paths*, the current directory is watched.
    """
    raw_paths: Sequence[str | Path] = list(paths) if paths else [Path.cwd()]
    coerced: list[Path] = []
    for raw in raw_paths:
        path = Path(raw)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            return [], f"path not found: {path}"
        if path.is_file():
            skill_dir = _skill_dir_for_file(path)
            if skill_dir is None:
                return [], f"not inside a skill: {path}"
            path = skill_dir
        elif path.is_dir() and is_link_or_reparse(path):
            # The scan stamps links it finds inside the tree without following
            # them, but a folder the user named is followed once here, like a
            # file argument.
            path = path.resolve()
        if path not in coerced:
            coerced.append(path)
    return coerced, None


def _skill_dir_for_file(path: Path) -> Path | None:
    """Return the skill folder that holds the watched file *path*.

    Resolved once at startup, so deleting or renaming the file keeps its skill
    watched. Scan exclusions apply only inside the outermost enclosing skill:
    an eval fixture manifest is skipped for its parent skill, while an
    excluded folder above every skill (a checkout under ``results/``) is not.
    A symlinked file belongs to the skill that holds the link, not its target,
    the same rule ``skill_root_for`` applies to links.
    """
    anchor = path.parent.resolve() / path.name
    outermost = next((a for a in reversed(anchor.parents) if _has_skill_manifest(a)), None)
    if outermost is None:
        return None
    return skill_root_for(anchor, cwd=outermost)


def _scan(paths: Sequence[Path]) -> tuple[list[Path], Groups]:
    """Return the skill roots under *paths* and their file stamps grouped by root.

    Each folder is listed once, and the manifest check, the link check and
    the stamp all come from that listing's entries, so an idle poll costs one
    listing per folder and at most one stat per file. Files outside every
    skill root are not stamped.
    """
    roots: list[Path] = []
    seen: set[Path] = set()
    groups: Groups = {}
    for path in paths:
        # Arguments were resolved at startup (files to their skill folders,
        # folder links to their targets); a link left here is not followed.
        if is_link_or_reparse(path):
            continue
        if path.is_dir() and path.name not in _WATCH_EXCLUDED_DIRS:
            _scan_directory(path, roots, seen, groups)
    if len(paths) > 1:
        # Overlapping watch paths can each claim a file; the deepest root wins.
        return roots, _group(_flatten(groups), roots)
    return roots, groups


def _scan_directory(
    watch: Path,
    roots: list[Path],
    seen: set[Path],
    groups: Groups,
) -> None:
    """Walk *watch* once, stamping the files that sit inside a skill root.

    A file belongs to the nearest ancestor folder with a skill manifest, the
    same mapping ``skill_root_for`` applies to hook paths, and the search
    stops at *watch*, so a manifest above it is not a watched skill. Pruned
    folders (``SCAN_EXCLUDED_DIRS``, ``site-packages``, links, reparse
    points) are never entered, and any folder below *watch* whose listing
    contains a regular ``pyvenv.cfg`` file (a virtualenv) is pruned before
    manifest detection, stamping, or descent, so no manifest inside any of
    them becomes a root. A root is reported once it owns a regular file, the
    same file-driven discovery ``collect_skill_roots`` performs. Every
    entered folder of a reported root is stamped with ``FOLDER_STAMP``, so
    creating or removing an empty folder is a change. Every link entry of a
    reported root (a file or folder symlink, a junction, a reparse point) is
    stamped with its target text and never followed: the checks do follow
    it, so adding, removing, or retargeting a link is a change, while edits
    behind it are not seen.
    """
    watch_root = watch.resolve()
    stack: list[tuple[Path, Path | None]] = [(watch_root, None)]
    visited: list[tuple[Path, Path]] = []
    links: list[tuple[Path, str]] = []
    while stack:
        folder, inherited = stack.pop()
        try:
            with os.scandir(str(folder)) as listing:
                entries = list(listing)
        except OSError:
            continue
        if folder != watch_root and any(
            entry.name == _PYVENV_MARKER and _entry_is_regular_file(entry) for entry in entries
        ):
            continue
        has_manifest = any(entry.name in SKILL_MANIFEST_VARIANTS and _entry_is_file(entry) for entry in entries)
        root = folder if has_manifest else inherited
        subfolders: list[str] = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False) and not _entry_is_link(entry):
                    if entry.name not in _WATCH_EXCLUDED_DIRS:
                        subfolders.append(entry.name)
                    continue
                if root is None:
                    continue
                if entry.is_symlink() or entry.is_junction():
                    if entry.name not in _WATCH_EXCLUDED_DIRS:
                        links.append((root, entry.path))
                    continue
                metadata = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if _is_reparse(metadata):
                if entry.name not in _WATCH_EXCLUDED_DIRS:
                    links.append((root, entry.path))
                continue
            if not stat.S_ISREG(metadata.st_mode):
                continue
            if root not in seen:
                seen.add(root)
                roots.append(root)
            groups.setdefault(root, {})[entry.path] = (metadata.st_mtime_ns, metadata.st_size)
        if root is not None:
            visited.append((root, folder))
        # Reversed onto the stack so folders are visited in sorted order.
        stack.extend((folder / name, root) for name in sorted(subfolders, reverse=True))
    # Stamped after the walk, so a folder visited before its root's first
    # regular file still counts. Each folder keeps the root of its own visit,
    # the root ``_owning_root`` gives it (a nested skill folder is its own).
    for root, folder in visited:
        if root in seen:
            groups[root][str(folder)] = FOLDER_STAMP
    for root, link in links:
        if root in seen:
            groups[root][link] = _link_stamp(link)


def _link_stamp(link: str) -> str:
    """Return the target text of *link* without following it."""
    try:
        return "link:" + str(Path(link).readlink())
    except (OSError, ValueError):
        # A reparse point that is not a link has no readable target; its
        # presence still counts.
        return "link:"


def _entry_is_file(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_file()
    except OSError:
        return False


def _entry_is_regular_file(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_file(follow_symlinks=False) and not _entry_is_link(entry)
    except OSError:
        return False


def _entry_is_link(entry: os.DirEntry[str]) -> bool:
    """Return whether a folder entry is a symlink, junction, or reparse point."""
    if entry.is_symlink() or entry.is_junction():
        return True
    if os.name != "nt":
        return False
    # On Windows the listing already carries the attributes, so this is free.
    return _is_reparse(entry.stat(follow_symlinks=False))


def _is_reparse(metadata: os.stat_result) -> bool:
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(metadata, "st_file_attributes", 0) & reparse_flag)


def _owning_root(path: Path, roots: AbstractSet[Path]) -> Path | None:
    """Return the deepest root in *roots* that holds *path*, or ``None``.

    Walks *path*'s ancestors against the root set, so the lookup costs the
    path depth instead of one containment check per skill root.
    """
    if path in roots:
        return path
    for parent in path.parents:
        if parent in roots:
            return parent
    return None


def _run_checks(
    roots: Sequence[Path],
    *,
    gone: Sequence[Path] = (),
    min_score: int,
    quality_config: Path | None = None,
    console: SupportsPrint,
) -> tuple[list[Path], set[Path]]:
    """Print one dated pass over *roots* by delegating to ``run_precommit``.

    The hook's runner owns the per-root loop, the error lines, and the
    script-lint findings, so watch prints exactly what ``precommit-run``
    prints for the same skills. Its exit code is ignored: a failing check
    keeps the loop running.

    Each root in *gone* (no longer discovered) gets one ``gone`` line, and so
    does a root that vanished before its checks ran, which ``run_precommit``
    skips without output.

    Returns the roots that printed a result, and the roots in *roots* that
    owe a full recheck: a root whose gone line was printed while its
    manifest was missing before or after its checks (so a manifest restored
    before the post-check test or before the run ends still owes a recheck),
    or a root for which only some of ``CHECKS`` printed (so a manifest that
    left or returned between checks still gets a full pass). A root that
    keeps its manifest before and after its checks but prints nothing (a
    skill folder named ``skill.md``) would print the same gone line on every
    recheck, so it is not in the second set.
    """
    stamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    _print(console, f"[{stamp}]")
    for root in gone:
        _print(console, _gone_line(root))
    if not roots and not gone:
        _print(console, "no skills found")
        return [], set()
    checked: list[Path] = []
    lost: set[Path] = set()
    for root in roots:
        had_manifest = _has_skill_manifest(root)
        printed_checks = 0
        for check in CHECKS:
            _code, lines = run_precommit(check, [root], cwd=root, min_score=min_score, quality_config=quality_config)
            if lines:
                printed_checks += 1
                for line in lines:
                    _print(console, line)
        if printed_checks:
            checked.append(root)
            if printed_checks < len(CHECKS):
                lost.add(root)
        else:
            if not had_manifest or not _has_skill_manifest(root):
                lost.add(root)
            _print(console, _gone_line(root))
    return checked, lost


def _gone_line(root: Path) -> str:
    return f"gone  {root.name}  (no SKILL.md under {root})"


def _print(console: SupportsPrint, message: str) -> None:
    # Lines carry skill-controlled text (folder and script names, YAML errors)
    # and Rich keeps ESC, so strip escape sequences before printing. soft_wrap
    # keeps each line whole at any console width and emoji=False leaves
    # ``:name:`` text alone, so lines match ``precommit-run`` otherwise.
    console.print(
        strip_terminal_controls(message),
        highlight=False,
        markup=False,
        soft_wrap=True,
        emoji=False,
    )
