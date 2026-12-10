# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose Tier 3 cases by id pattern or from a prior run's failed outcomes.

Heavy readers (history, case summaries, retained-run ordering) stay inside the
functions that need them so importing this module stays cheap.
"""

from __future__ import annotations

import fnmatch
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

_MAX_PATTERN_CHARS = 256
# A recorded run id is shown in progress lines, run_config.json and every report, so only a
# short id-shaped value is trusted; anything else falls back to the run directory name.
_RECORDED_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}")
_MAX_KNOWN_IDS_SHOWN = 20
_INTERRUPTED_RUN_ARTIFACTS = (
    "_harbor-tasks",
    "_harbor-jobs",
    "_nemo-gym",
    "attempt_policy.json",
    "dataset_snapshot.json",
)


class _TrialScanLimitExceeded(ValueError):
    """The retained directory is too large to reconstruct complete trial groups."""


@dataclass(frozen=True, slots=True)
class RerunSource:
    """Validated metadata and failed case ids read from a retained source run."""

    run_id: str
    run_dir: Path
    failed_ids: list[str]
    expected_case_ids: list[str]
    skill_name: str | None
    dataset_digest: str | None
    source_selection: tuple[int, int] | None = None

    def source_run_record(self) -> dict[str, str]:
        """Return the traceable ``source_run`` record written to run provenance."""
        record: dict[str, str] = {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir.resolve()),
        }
        if self.dataset_digest:
            record["dataset_digest"] = self.dataset_digest
        return record


def source_run_id(source_run: object) -> str | None:
    """Extract the retained run id from a string or structured ``source_run`` record."""
    if isinstance(source_run, str) and source_run:
        return source_run
    if isinstance(source_run, Mapping):
        run_id = source_run.get("run_id")
        if isinstance(run_id, str) and run_id:
            return run_id
    return None


def partial_case_selection_line(selection: object) -> str | None:
    """Return a single-line notice when a run skipped cases, or ``None`` for a full run."""
    if not isinstance(selection, Mapping):
        return None
    total = selection.get("total")
    selected = selection.get("selected")
    skipped = selection.get("skipped")
    if (
        isinstance(total, bool)
        or not isinstance(total, int)
        or isinstance(selected, bool)
        or not isinstance(selected, int)
        or isinstance(skipped, bool)
        or not isinstance(skipped, int)
        or skipped <= 0
        or not 0 < selected < total
    ):
        return None
    policy = selection.get("policy")
    if policy == "by_id":
        return f"Ran {selected} of {total} cases (by_id); score and lift cover only these cases."
    if policy == "rerun_failed":
        run_id = source_run_id(selection.get("source_run"))
        source = f" from run {run_id}" if run_id else " from a prior run"
        return f"Reran {selected} of {total} cases{source}; score and lift cover only these cases."
    return f"Ran {selected} of {total} cases (max_cases); score and lift cover only these cases."


def normalize_case_patterns(value: object) -> list[str] | None:
    """Return stripped case patterns, or ``None`` when the selection is unset.

    A bare string is rejected: it is a sequence of characters, not one pattern.
    An empty sequence is unset so a config value can still apply. Non-bool
    integers are converted to decimal strings, matching ``validate_case_id``.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("case ids must be a list of patterns")
    patterns: list[str] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise ValueError("case ids must be a list of patterns")
        text = str(item).strip()
        if not text or any(ord(character) < 32 or ord(character) == 127 for character in text):
            raise ValueError("case id patterns must be non-empty and contain no control characters")
        if len(text) > _MAX_PATTERN_CHARS:
            raise ValueError(f"case id patterns must be at most {_MAX_PATTERN_CHARS} characters")
        patterns.append(text)
    return patterns or None


def normalize_rerun_failed(value: object) -> str | None:
    """Return a retained-run request, or ``None`` when rerun is unset."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("--rerun-failed must be a run id, path, or latest")
    text = value.strip()
    if not text or any(ord(character) < 32 or ord(character) == 127 for character in text):
        raise ValueError("--rerun-failed must be a run id, path, or latest")
    return text


def exclusive_case_selection_message(
    *,
    case_label: str | None,
    rerun_label: str | None,
    max_cases_label: str | None,
) -> str | None:
    """Return a mutual-exclusion message for the active case-selection sources."""
    active = [label for label in (case_label, rerun_label, max_cases_label) if label]
    if len(active) < 2:
        return None
    if len(active) == 2:
        return f"{active[0]} and {active[1]} are mutually exclusive"
    return f"{active[0]}, {active[1]}, and {active[2]} are mutually exclusive"


def active_case_selection(
    *,
    case_ids: object,
    rerun_failed: object,
    max_cases: object,
    harbor_cases: object = None,
    harbor_max_cases: object = None,
) -> tuple[list[str] | None, str | None, object, str | None]:
    """Resolve patterns, rerun request, case limit, and any exclusivity error.

    Any CLI selector (``--case``, ``--rerun-failed``, ``--max-cases``) overrides
    both ``harbor.cases`` and ``harbor.max_cases``. Only two CLI selectors, or
    both config keys, conflict. ``max_cases`` is not type-checked here.
    """
    patterns = normalize_case_patterns(case_ids)
    rerun = normalize_rerun_failed(rerun_failed)
    if patterns is not None or rerun is not None or max_cases is not None:
        message = exclusive_case_selection_message(
            case_label="--case" if patterns is not None else None,
            rerun_label="--rerun-failed" if rerun is not None else None,
            max_cases_label="--max-cases" if max_cases is not None else None,
        )
        return patterns, rerun, max_cases, message
    config_patterns = normalize_case_patterns(harbor_cases)
    message = exclusive_case_selection_message(
        case_label="harbor.cases" if config_patterns is not None else None,
        rerun_label=None,
        max_cases_label="harbor.max_cases" if harbor_max_cases is not None else None,
    )
    return config_patterns, None, harbor_max_cases, message


def match_case_ids(
    patterns: Sequence[str],
    known_ids: Sequence[str],
    *,
    unknown_label: str = "case id",
    literal: bool = False,
    unknown_hint: str | None = None,
) -> list[str]:
    """Return known ids matching any pattern, in ``known_ids`` order.

    Every pattern must match at least one known id. Patterns that match nothing
    are unknown even when another pattern matches. Matching is case-sensitive.
    ``literal`` compares exact ids, for ids read from a retained run, so a
    stored id such as ``*`` cannot widen the selection.
    """
    if not patterns:
        raise ValueError("case id patterns must be non-empty")
    known = list(dict.fromkeys(str(case_id) for case_id in known_ids))
    selected: dict[str, None] = {}
    unmatched: list[str] = []
    for pattern in patterns:
        if literal:
            hits = [pattern] if pattern in known else []
        else:
            hits = [case_id for case_id in known if fnmatch.fnmatchcase(case_id, pattern)]
        if hits:
            selected.update(dict.fromkeys(hits))
        else:
            unmatched.append(pattern)
    if unmatched:
        unique = list(dict.fromkeys(unmatched))
        noun = unknown_label if len(unique) == 1 else f"{unknown_label}s"
        if not known:
            known_text = "(none)"
        elif len(known) <= _MAX_KNOWN_IDS_SHOWN:
            known_text = ", ".join(known)
        else:
            shown = ", ".join(known[:_MAX_KNOWN_IDS_SHOWN])
            known_text = f"{shown}, ... ({len(known)} total)"
        hint = f" ({unknown_hint})" if unknown_hint else ""
        raise ValueError(f"Unknown {noun}: {', '.join(unique)}{hint}. Known case ids: {known_text}")
    return [case_id for case_id in known if case_id in selected]


def case_needs_rerun(case: Mapping[str, Any]) -> bool:
    """Return whether one with-skill case failed, errored, or was unscored.

    A case passes at k when the case itself passed or any attempt passed.
    Extra cases and intentional post-pass skips are not rerun.
    """
    if case.get("extra_case") is True or case.get("passed") is True:
        return False
    attempts = case.get("attempts")
    passed_attempt = isinstance(attempts, list) and any(
        isinstance(attempt, Mapping) and attempt.get("passed") is True for attempt in attempts
    )
    return not passed_attempt


def _expected_case_ids(result: Mapping[str, Any]) -> list[str]:
    raw = result.get("expected_case_ids")
    if not isinstance(raw, list):
        identity = result.get("comparison_identity")
        raw = identity.get("expected_case_ids") if isinstance(identity, Mapping) else None
    if not isinstance(raw, list):
        return []
    return [case_id for case_id in raw if isinstance(case_id, str) and case_id]


def _recorded_skill_name(result: Mapping[str, Any]) -> tuple[str | None, bool]:
    """Return the recorded skill name and whether it is canonical."""
    # The publication target holds the canonical directory entry name; the
    # top-level skill_name keeps the spelling the path was typed with, which
    # differs by case on case-insensitive filesystems.
    target = result.get("publication_target")
    nested = target.get("skill_name") if isinstance(target, Mapping) else None
    if isinstance(nested, str) and nested.strip():
        return nested.strip(), True
    raw = result.get("skill_name")
    if isinstance(raw, str) and raw.strip():
        return raw.strip(), False
    return None, False


def _recorded_dataset_digest(result: Mapping[str, Any]) -> str | None:
    raw = result.get("dataset_digest")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    identity = result.get("comparison_identity")
    nested = identity.get("dataset_digest") if isinstance(identity, Mapping) else None
    if isinstance(nested, str) and nested.strip():
        return nested.strip()
    return None


def _mapping_get(value: object, key: str) -> object:
    return value.get(key) if isinstance(value, Mapping) else None


def _is_valid_case_id(case_id: str) -> bool:
    from skillevaluator.tier3.case_ids import validate_case_id

    try:
        validate_case_id(case_id)
    except ValueError:
        return False
    return True


def _real_subpath(root: Path, *parts: str) -> Path | None:
    """Return ``root / parts`` only when every component is a real directory inside ``root``."""
    if not _is_real_directory(root):
        return None
    current = root
    for part in parts:
        if not part or part in {".", ".."} or "/" in part or "\\" in part:
            return None
        current = current / part
        if not _is_real_directory(current):
            return None
    try:
        current.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError):
        return None
    return current


def _agent_dir(run_dir: Path, name: str, payload: Mapping[str, Any]) -> Path | None:
    """Return the agent's artifact directory inside ``run_dir``, or ``None``.

    The payload's ``output_dir`` was absolute where the run was written, so a
    moved or copied run keeps only its last component. A relative value is read
    against ``run_dir``. A path that leaves ``run_dir`` or goes through a link
    is rejected.
    """
    output_dir = payload.get("output_dir")
    if isinstance(output_dir, str) and output_dir.strip():
        recorded = Path(output_dir)
        candidate = run_dir / recorded.name if recorded.is_absolute() else run_dir / recorded
    else:
        candidate = run_dir / name
    try:
        relative = candidate.relative_to(run_dir)
    except ValueError:
        return None
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        return None
    return _real_subpath(run_dir, *relative.parts)


def _pass_threshold(payload: Mapping[str, Any], result: Mapping[str, Any]) -> float:
    pass_at_k = payload.get("pass_at_k")
    pass_at_k = pass_at_k if isinstance(pass_at_k, Mapping) else {}
    policies = [
        payload.get("attempt_policy"),
        result.get("attempt_policy"),
        _mapping_get(result.get("provenance"), "attempt_policy"),
        pass_at_k.get("with_skill"),
        *pass_at_k.values(),
    ]
    for policy in policies:
        value = _mapping_get(policy, "pass_threshold")
        if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1:
            return float(value)
    return 0.5


def _rebuilt_with_skill_cases(
    agent_dir: Path | None, payload: Mapping[str, Any], result: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Rebuild with-skill case outcomes from the agent's own persisted trials.

    Step rewards that share a ``trial_id`` are one logical attempt, collapsed
    the way the collector scores pass@k, so a failed multi-step trial is never
    counted as one passing attempt per step.
    """
    from skillevaluator.tier3.attempt_verdict import attempt_verdict
    from skillevaluator.tier3.case_summary import (
        _MAX_TRIAL_PATHS_SCANNED,
        _SAFE_TRIAL,
        _evaluation_failed,
        _load_json,
        _trial_case_id,
    )
    from skillevaluator.tier3.harbor.collector import _logical_attempt_rewards, _overall_score
    from skillevaluator.tier3.harbor.report_data import logical_trial_reward_groups

    cases: dict[str, dict[str, Any]] = {}

    def case(case_id: str) -> dict[str, Any]:
        return cases.setdefault(case_id, {"attempts": []})

    trials = _real_subpath(agent_dir, "with-skill", "trials") if agent_dir is not None else None
    rows: list[dict[str, Any]] = []
    if trials is not None:
        with os.scandir(trials) as entries:
            names = [entry.name for entry in islice(entries, _MAX_TRIAL_PATHS_SCANNED + 1)]
        if len(names) > _MAX_TRIAL_PATHS_SCANNED:
            raise _TrialScanLimitExceeded(f"trial path limit exceeded ({_MAX_TRIAL_PATHS_SCANNED} maximum)")
        for name in sorted(names):
            if not _SAFE_TRIAL.fullmatch(name) or name in {".", ".."}:
                continue
            trial = _real_subpath(trials, name)
            if trial is None:
                continue
            reward = _load_json(trial / "reward.json", root=agent_dir)
            if not isinstance(reward, Mapping):
                continue
            row = dict(reward)
            row["_case_id"] = _trial_case_id(trial, reward)
            row["_trial_dir_name"] = trial.name
            rows.append(row)

    threshold = _pass_threshold(payload, result)
    for index, group in enumerate(logical_trial_reward_groups(rows)):
        case_id = str(group[0]["_case_id"])
        if any(_evaluation_failed(row) for row in group):
            record = case(case_id)
            record["attempts_missing"] = record.get("attempts_missing", 0) + 1
            continue
        logical_rows = [
            {**row, "_trial_root_name": str(index), **({"_step_name": str(step)} if len(group) > 1 else {})}
            for step, row in enumerate(group)
        ]
        for logical in _logical_attempt_rewards(logical_rows):
            # Score the attempt the way the collector does, rounding before comparing with threshold.
            score = _overall_score(logical)
            if score is None:
                continue
            rounded = round(score, 4)
            attempts = case(case_id)["attempts"]
            verdict = attempt_verdict(rounded, threshold, reward=logical)
            attempts.append({"attempt": len(attempts) + 1, "score": rounded, "passed": verdict.passed})

    failures = _mapping_get(payload.get("trial_failures"), "with_skill")
    errored: dict[str, int] = {}
    for failure in failures if isinstance(failures, list) else []:
        trial_name = _mapping_get(failure, "trial")
        if not isinstance(trial_name, str) or not trial_name:
            continue
        case_id = trial_name.split("__", 1)[0]
        if trials is not None and _SAFE_TRIAL.fullmatch(trial_name) and trial_name not in {".", ".."}:
            trial = _real_subpath(trials, trial_name)
            if trial is not None:
                case_id = _trial_case_id(trial, _load_json(trial / "reward.json", root=agent_dir))
        errored[case_id] = errored.get(case_id, 0) + 1
    for case_id, count in errored.items():
        record = case(case_id)
        record["attempts_missing"] = max(count, record.get("attempts_missing", 0))
    return cases


def _with_skill_cases(
    run_dir: Path, name: str, agent_payload: Mapping[str, Any], result: Mapping[str, Any]
) -> tuple[str, Mapping[str, Any]]:
    """Return ``skipped``, ``budget_exhausted``, or ``ran`` and the with-skill case map.

    The retained pass@k case summary is canonical. Only when it is missing or
    truncated are outcomes rebuilt from the agent's trials under ``run_dir``,
    and a published case keeps its canonical record.
    """
    conditions = agent_payload.get("conditions")
    with_condition = conditions.get("with_skill") if isinstance(conditions, Mapping) else None
    status = with_condition.get("execution_status") if isinstance(with_condition, Mapping) else None
    skip_reason = with_condition.get("skip_reason") if isinstance(with_condition, Mapping) else None
    if status == "skipped":
        if skip_reason == "budget_exhausted":
            return "budget_exhausted", {}
        return "skipped", {}
    variant = _mapping_get(agent_payload.get("pass_at_k"), "with_skill")
    published = _mapping_get(variant, "cases")
    published = published if isinstance(published, Mapping) else {}
    if published and _mapping_get(variant, "case_details_truncated") is not True:
        return "ran", published
    rebuilt: dict[str, Any] = dict(
        _rebuilt_with_skill_cases(_agent_dir(run_dir, name, agent_payload), agent_payload, result)
    )
    rebuilt.update(published)
    return "ran", rebuilt


def read_rerun_source(
    run_dir: Path,
    agents: str | Sequence[str] | None,
    *,
    expected_skill_name: str | None = None,
    expected_skill_alias: str | None = None,
) -> RerunSource:
    """Validate a retained run and extract its failed, errored, or unscored with-skill cases.

    ``agents`` limits the read to one agent or several, each of which must be
    in the run. ``None`` unions every agent that ran a with-skill arm. Passed
    cases and extra cases are omitted. Expected case ids missing from any
    selected arm (including a budget-exhausted arm) are unscored and included.
    """
    from skillevaluator.tier3.history import _read
    from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot

    try:
        with SecureRoot(run_dir) as root:
            result, result_error = _read(root, "result.json")
            config, _config_error = _read(root, "run_config.json")
    except (OSError, ValueError, SecurePathError) as exc:
        raise ValueError(f"Retained run {run_dir.name} is unreadable") from exc
    if result_error:
        raise ValueError(f"Retained run {run_dir.name} has a missing or corrupt result.json")

    recorded_skill, is_canonical = _recorded_skill_name(result)
    accepted_names = (expected_skill_name,) if is_canonical else (expected_skill_name, expected_skill_alias)
    if expected_skill_name and recorded_skill and recorded_skill not in accepted_names:
        raise ValueError(
            f"Retained run {run_dir.name} is for skill {recorded_skill!r}, not {expected_skill_name!r}"
        )

    agents_payload = result.get("agents")
    if not isinstance(agents_payload, dict):
        agents_payload = {}
    discovered: dict[str, None] = {}
    for source in (agents_payload, config.get("agents"), _mapping_get(result.get("run_config"), "agents")):
        if isinstance(source, Mapping):
            discovered.update(dict.fromkeys(name for name in source if isinstance(name, str) and name))
    if agents is not None:
        names = [agents] if isinstance(agents, str) else list(dict.fromkeys(agents))
        missing = [name for name in names if name not in discovered]
        if len(missing) == 1:
            raise ValueError(f"Agent {missing[0]} is not in run {run_dir.name}")
        if missing:
            raise ValueError(f"Agents {', '.join(missing)} are not in run {run_dir.name}")
    else:
        names = list(discovered)

    ran_maps: list[Mapping[str, Any]] = []
    ran_count = 0
    budget_denied_count = 0
    for name in names:
        payload = agents_payload.get(name)
        if not isinstance(payload, Mapping):
            payload = {}
        try:
            state, cases = _with_skill_cases(run_dir, name, payload, result)
        except _TrialScanLimitExceeded as exc:
            raise ValueError(f"Retained run {run_dir.name} cannot rebuild case outcomes for {name}: {exc}") from exc
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError(f"Retained run {run_dir.name} has unreadable case outcomes for {name}") from exc
        if state == "skipped":
            continue
        if state == "budget_exhausted":
            budget_denied_count += 1
            ran_maps.append({})
            continue
        ran_count += 1
        ran_maps.append(cases)
    if not ran_maps:
        raise ValueError(f"Run {run_dir.name} has no with-skill case outcomes to rerun")
    if ran_count == 0 and budget_denied_count > 0:
        raise ValueError(f"Run {run_dir.name} has no with-skill case outcomes to rerun: budget exhausted")

    expected = _expected_case_ids(result)
    expected_set = set(expected)
    ordered: list[str] = []
    seen: set[str] = set()
    for case_id in expected:
        if case_id not in seen:
            ordered.append(case_id)
            seen.add(case_id)
    for cases in ran_maps:
        for case_id in cases:
            text = str(case_id)
            if text not in seen:
                ordered.append(text)
                seen.add(text)

    failed: list[str] = []
    for case_id in ordered:
        records: list[Mapping[str, Any]] = []
        for cases in ran_maps:
            record = cases.get(case_id)
            if isinstance(record, Mapping):
                records.append(record)
        # An expected case that any selected agent left without a record is unscored for that agent.
        if (case_id in expected_set and len(records) < len(ran_maps)) or any(
            case_needs_rerun(record) for record in records
        ):
            failed.append(case_id)
    if expected_set:
        # The run recorded its suite, so a case outside it (an extra case) is never rerun.
        failed = [case_id for case_id in failed if case_id in expected_set]
    failed = [case_id for case_id in failed if _is_valid_case_id(case_id)]
    if not failed:
        raise ValueError(f"No failed, errored, or unscored with-skill cases in run {run_dir.name}")
    recorded_run_id = result.get("run_id")
    run_id = (
        recorded_run_id
        if isinstance(recorded_run_id, str) and _RECORDED_RUN_ID.fullmatch(recorded_run_id)
        else run_dir.name
    )
    source_selection = None
    selection = config.get("case_selection")
    if isinstance(selection, Mapping):
        selected, total, skipped = (selection.get(key) for key in ("selected", "total", "skipped"))
        if type(selected) is int and type(total) is int and type(skipped) is int and skipped > 0:
            source_selection = (selected, total)
    return RerunSource(
        source_selection=source_selection,
        run_id=run_id,
        run_dir=run_dir,
        failed_ids=failed,
        expected_case_ids=expected,
        skill_name=recorded_skill,
        dataset_digest=_recorded_dataset_digest(result),
    )


def failed_case_ids(
    run_dir: Path,
    agents: str | Sequence[str] | None,
    *,
    expected_skill_name: str | None = None,
) -> list[str]:
    """Return with-skill cases that failed, errored, or were unscored."""
    return read_rerun_source(run_dir, agents, expected_skill_name=expected_skill_name).failed_ids


def _is_real_directory(path: Path) -> bool:
    from skillevaluator.tier3.results_location import _path_is_link_or_reparse

    try:
        metadata = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(metadata.st_mode) and not _path_is_link_or_reparse(path, metadata)


def _is_real_file(path: Path) -> bool:
    from skillevaluator.tier3.results_location import _path_is_link_or_reparse

    try:
        metadata = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(metadata.st_mode) and not _path_is_link_or_reparse(path, metadata)


def _is_link(path: Path) -> bool:
    from skillevaluator.tier3.results_location import _path_is_link_or_reparse

    try:
        metadata = path.lstat()
    except OSError:
        return False
    return _path_is_link_or_reparse(path, metadata)


def _has_legacy_summary_layout(candidate: Path) -> bool:
    """Return whether an unmarked run directory holds pre-result.json agent summaries."""
    if not _is_real_file(candidate / "run_config.json"):
        return False
    try:
        children = list(islice(candidate.iterdir(), 64))
    except OSError:
        return False
    for child in children:
        if child.name.startswith(("_", ".")) or not _is_real_directory(child):
            continue
        if _is_real_file(child / "summary.json"):
            return True
        with_skill = _real_subpath(child, "with-skill")
        if with_skill is not None and _is_real_file(with_skill / "summary.json"):
            return True
    return False


def _is_legacy_run_dir(candidate: Path) -> bool:
    from skillevaluator.tier3.results_location import GENERATED_OUTPUT_MARKER, run_directory_sort_key

    if os.path.lexists(candidate / GENERATED_OUTPUT_MARKER):
        return False
    if run_directory_sort_key(candidate, require_completed_result=True) is not None:
        return True
    return _has_legacy_summary_layout(candidate)


def _is_interrupted_run_dir(candidate: Path) -> bool:
    from skillevaluator.tier3.results_location import GENERATED_OUTPUT_MARKER, _run_timestamp_parts

    if os.path.lexists(candidate / GENERATED_OUTPUT_MARKER):
        return True
    if _is_real_file(candidate / "run_config.json"):
        return True
    if any(os.path.lexists(candidate / name) for name in _INTERRUPTED_RUN_ARTIFACTS):
        return True
    return _run_timestamp_parts(candidate.name) is not None


def _require_retained_dir(candidate: Path, requested: str) -> Path:
    if not _is_real_directory(candidate):
        raise ValueError(f"Retained run not found: {requested}")
    result = candidate / "result.json"
    if not os.path.lexists(result):
        if _is_legacy_run_dir(candidate):
            raise ValueError(
                f"Retained run {requested} predates the result.json format and cannot be used with --rerun-failed"
            )
        if _is_interrupted_run_dir(candidate):
            raise ValueError(f"Retained run {requested} is incomplete or was interrupted (missing result.json)")
        raise ValueError(f"Retained run not found: {requested}")
    if not _is_real_file(result):
        raise ValueError(f"Retained run not found: {requested}")
    return candidate


def _same_directory(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except OSError:
        return left.resolve() == right.resolve()


def _with_skill_arm_skipped(payload: Any) -> bool:
    conditions = payload.get("conditions") if isinstance(payload, Mapping) else None
    with_condition = conditions.get("with_skill") if isinstance(conditions, Mapping) else None
    return isinstance(with_condition, Mapping) and with_condition.get("execution_status") == "skipped"


def _failed_before_execution(run_dir: Path) -> bool:
    """Return whether no agent in *run_dir* executed a with-skill arm (no case outcomes to rerun).

    Covers a run that failed before any agent ran and a run whose every
    with-skill arm was skipped, for example one the budget denied entirely.
    """
    from skillevaluator.tier3.history import _read
    from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot

    try:
        with SecureRoot(run_dir) as root:
            result, error = _read(root, "result.json")
    except (OSError, ValueError, SecurePathError):
        return False  # let the explicit read report the unreadable run
    if error is not None:
        return False
    agents = result.get("agents")
    if not agents:
        return result.get("execution_status") == "failed"
    if not isinstance(agents, Mapping):
        return False
    return all(_with_skill_arm_skipped(payload) for payload in agents.values())


def _resolve_latest_retained_run(results_root: Path, *, exclude: Path | None = None) -> Path:
    from skillevaluator.tier3.results_location import ordered_run_directories

    for candidate in ordered_run_directories(results_root, completed_only=True):
        if exclude is not None and _same_directory(candidate, exclude):
            continue
        if not _is_real_file(candidate / "result.json"):
            continue
        if _failed_before_execution(candidate):
            continue
        return candidate
    raise ValueError(f"No completed retained run found under {results_root}")


def resolve_retained_run(results_root: Path, requested: str, *, exclude: Path | None = None) -> Path:
    """Resolve ``latest``, a run id under ``results_root``, or a filesystem path.

    ``latest`` is the newest completed retained run with a root ``result.json``
    that ran at least one agent, skipping ``exclude`` (the run being started),
    legacy pre-result runs, runs that failed before execution, and runs whose
    every with-skill arm was skipped (such as a run the budget denied entirely). The path of
    the ``latest`` link itself is accepted as meaning ``latest`` under its
    parent directory. Other symlinked run directories are rejected.
    """
    text = requested.strip()
    if text == "latest":
        return _resolve_latest_retained_run(results_root, exclude=exclude)
    if text not in {".", ".."} and "/" not in text and "\\" not in text and Path(text).name == text:
        return _require_retained_dir(results_root / text, requested)
    try:
        candidate = Path(text).expanduser()
    except RuntimeError as exc:
        raise ValueError(f"Retained run not found: {requested}") from exc
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    if candidate.name == "latest" and _is_link(candidate):
        parent = candidate.parent
        if _is_real_directory(parent):
            same_root = _same_directory(parent, results_root)
            return _resolve_latest_retained_run(parent, exclude=exclude if same_root else None)
        raise ValueError(f"Retained run not found: {requested}")
    return _require_retained_dir(candidate, requested)
