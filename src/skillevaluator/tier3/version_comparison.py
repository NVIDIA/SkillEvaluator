# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only comparisons of retained with-skill evidence."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from skillevaluator.source_identity import evaluated_source_revision
from skillevaluator.tier3.baseline_store import ConditionSnapshot, comparison_identity, condition_eligibility
from skillevaluator.tier3.evidence_digest import evidence_digest
from skillevaluator.tier3.results_location import _run_timestamp, ordered_run_directories, run_directory_sort_key


def retained_run(root: Path, requested: str) -> Path:
    """Resolve one retained run without following run-directory aliases."""
    if requested == "latest":
        candidates = ordered_run_directories(root, completed_only=True)
        if not candidates:
            raise ValueError("No completed retained runs found")
        return candidates[0]
    if Path(requested).name != requested or requested in {".", ".."}:
        raise ValueError("Run must be a retained run id under the results root")
    candidate = root / requested
    if candidate.is_symlink() or candidate.resolve().parent != root.resolve():
        raise ValueError("Linked run directories are not comparison sources")
    return candidate


def _read_result(run_dir: Path) -> dict[str, Any]:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Invalid retained result")
    return result


def _skill_revision(skill: dict[str, Any]) -> tuple[Any, Any]:
    source = skill.get("evaluated_source") if isinstance(skill.get("evaluated_source"), dict) else {}
    target = skill.get("publication_target") if isinstance(skill.get("publication_target"), dict) else {}
    return evaluated_source_revision(source), target.get("skill_digest")


def _same_skill_revision(current: dict[str, Any], prior: dict[str, Any]) -> bool:
    current_revision, current_digest = _skill_revision(current)
    prior_revision, prior_digest = _skill_revision(prior)
    if current_digest and prior_digest:
        return current_digest == prior_digest
    return current_revision == prior_revision


def _revision_evidence(skill: dict[str, Any]) -> tuple[Any, Any, Any]:
    source = skill.get("evaluated_source") if isinstance(skill.get("evaluated_source"), dict) else {}
    return _skill_revision(skill)[1], source.get("commit"), source.get("content_digest")


def _latest_rejection(current: dict[str, Any], prior: dict[str, Any]) -> str | None:
    # Compare the strongest evidence recorded by both runs, keeping commits and content digests distinct.
    for left, right in zip(_revision_evidence(current), _revision_evidence(prior), strict=True):
        if left and right:
            return "skill identity is unchanged" if left == right else None
    return "no shared revision evidence: each revision field is unrecorded in at least one run"


def _eligible(
    run_dir: Path,
    identity: dict[str, Any],
    *,
    collected_result: dict[str, Any] | None = None,
    snapshot: ConditionSnapshot | None = None,
) -> tuple[list[str], dict[str, Any]]:
    try:
        agents = list(identity["config"]["agents"])
        snapshot = snapshot or ConditionSnapshot()
        reasons, result = condition_eligibility(
            run_dir, agents, identity, "with_skill", collected_result=collected_result, snapshot=snapshot
        )
        if not snapshot.config and reasons:
            return reasons, result
        recorded = result.get("comparison_identity", {})
        if set(recorded.get("config", {}).get("agents", {})) != set(agents):
            reasons.append("agent selection changed")
        if recorded.get("skill") != comparison_identity(snapshot.config, result)["skill"]:
            reasons.append("recorded skill identity disagrees with source evidence")
        return reasons, result
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return [f"Missing or corrupt with-skill comparison evidence: {str(exc)[:512]}"], {}


def _provenance(current_identity: dict[str, Any], source: dict[str, Any], source_dir: Path) -> dict[str, Any]:
    current_skill = copy.deepcopy(current_identity.get("skill", {}))
    prior_skill = copy.deepcopy(source.get("comparison_identity", {}).get("skill", {}))
    current_skill = current_skill if isinstance(current_skill, dict) else {}
    prior_skill = prior_skill if isinstance(prior_skill, dict) else {}
    identical = _same_skill_revision(current_skill, prior_skill)
    return {
        "source_run_id": source_dir.name,
        "source_evaluated_at": source.get("evaluated_at"),
        "source_run_dir": str(source_dir),
        "source_skill_identity": prior_skill,
        "current_skill_identity": current_skill,
        "identical_skill": identical,
    }


def select_prior_version(
    root: Path, requested: str, identity: dict[str, Any], *, current_run_dir: Path
) -> dict[str, Any]:
    """Check a source before execution; latest excludes the current skill revision."""
    candidates = (
        ordered_run_directories(root, completed_only=True) if requested == "latest" else [retained_run(root, requested)]
    )
    if requested == "latest" and (
        current_key := run_directory_sort_key(current_run_dir, require_completed_result=True)
    ):
        candidates = [
            candidate
            for candidate in candidates
            if (candidate_key := run_directory_sort_key(candidate, require_completed_result=True))
            and candidate_key < current_key
        ]
    rejected = []
    for candidate in candidates:
        if candidate.resolve() == current_run_dir.resolve():
            continue
        snapshot = ConditionSnapshot()
        reasons, result = _eligible(candidate, identity, snapshot=snapshot)
        provenance = _provenance(identity, result, candidate)
        if requested == "latest":
            reason = _latest_rejection(provenance["current_skill_identity"], provenance["source_skill_identity"])
            if reason:
                reasons.append(reason)
        if not reasons:
            try:
                selected_digest = _evidence_sha256(candidate.name, result, snapshot)
            except (ValueError, TypeError, RecursionError) as exc:
                reasons.append(f"cannot record the selected prior evidence: {str(exc)[:512]}")
            else:
                return {
                    **provenance,
                    "status": "available",
                    "reasons": [],
                    "rejected_candidates": rejected,
                    "selected_prior_sha256": selected_digest,
                }
        if requested != "latest":
            raise ValueError(f"Cannot compare to {requested}: " + "; ".join(reasons))
        if len(rejected) < 16:
            rejected.append({"run_id": candidate.name, "reasons": [reason[:1024] for reason in reasons[:16]]})
    return {
        "status": "unavailable",
        "reasons": ["No compatible completed run of a different skill revision"],
        "current_skill_identity": copy.deepcopy(identity.get("skill", {})),
        "rejected_candidates": rejected,
    }


def _evidence_sha256(run_id: str, result: dict[str, Any], snapshot: ConditionSnapshot) -> str:
    """Identify parsed comparison inputs independently of JSON layout or selector role."""
    return evidence_digest(
        [run_id, result, snapshot.config, snapshot.summaries, snapshot.rows],
        prefix=b"skillevaluator-compare-versions-v1\0",
    ).hex()


def compare_versions(
    current_dir: Path,
    prior_dir: Path,
    *,
    collected_result: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None,
    selected_current: dict[str, Any] | None = None,
    include_evidence: bool = False,
    expect_evidence: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Compute paired version deltas without changing either retained run."""
    from skillevaluator.tier3.harbor.activation import summarize_skill_activation
    from skillevaluator.tier3.harbor.collector import (
        _compute_custom_lift,
        _compute_lift,
        _logical_attempt_rewards,
        _score_policy_for_rewards,
        average_custom_metrics,
        average_metrics,
    )

    unavailable: dict[str, Any] = {"status": "unavailable", "reasons": [], "agents": {}}
    try:
        # For --prior latest, check the very record that determined which revisions were eligible.
        current = collected_result if collected_result is not None else selected_current
        if current is None:
            current = _read_result(current_dir)
        identity = current["comparison_identity"]
        current_snapshot, prior_snapshot = ConditionSnapshot(), ConditionSnapshot()
        current_reasons, checked = _eligible(
            current_dir, identity, collected_result=collected_result, snapshot=current_snapshot
        )
        prior_reasons, source = _eligible(prior_dir, identity, snapshot=prior_snapshot)
        if not current_reasons and current != checked:
            current_reasons.append("run record changed during comparison")
        # A prior that never activated can measure a trigger fix. Check only the
        # current run, using verified step rows before logical averaging loses activation.
        if not current_reasons:
            for agent in identity["config"]["agents"]:
                if summarize_skill_activation(current_snapshot.rows[agent])["status"] == "never_activated":
                    current_reasons.append(f"{agent}: skill never activated in with-skill trials")
        provenance = _provenance(identity, source, prior_dir)
        # Never attribute a replacement record's revision to the selected run.
        unavailable.update({key: selection[key] for key in provenance} if selection is not None else provenance)
        reasons = [
            *(f"current: {reason}" for reason in current_reasons),
            *(f"prior: {reason}" for reason in prior_reasons),
        ]
        if reasons:
            return {**unavailable, "reasons": reasons}
        evidence = {}
        publish_evidence = include_evidence or expect_evidence is not None
        prior_digest = (
            _evidence_sha256(prior_dir.name, source, prior_snapshot)
            if selection is not None or publish_evidence
            else None
        )
        if selection is not None and prior_digest != selection["selected_prior_sha256"]:
            return {**unavailable, "reasons": ["prior: evidence changed after selection"]}
        if publish_evidence:
            observed = (_evidence_sha256(current_dir.name, checked, current_snapshot), prior_digest)
            if expect_evidence is not None:
                for role, expected, actual in zip(("current", "prior"), expect_evidence, observed, strict=True):
                    if expected != actual:
                        raise ValueError(f"{role} evidence does not match the supplied SHA-256")
            evidence = {
                "status": "observed" if expect_evidence is None else "matched",
                "current_sha256": observed[0],
                "prior_sha256": observed[1],
            }
        agents = {}
        for agent in identity["config"]["agents"]:
            current_rows = _logical_attempt_rewards(current_snapshot.rows[agent])
            prior_rows = _logical_attempt_rewards(prior_snapshot.rows[agent])
            current_scores, _, current_metrics = average_metrics(current_rows)
            prior_scores, _, prior_metrics = average_metrics(prior_rows)
            if current_metrics != prior_metrics:
                raise ValueError(f"{agent}: scored metric set changed")
            current_policy, _ = _score_policy_for_rewards(current_rows, current_metrics)
            prior_policy, _ = _score_policy_for_rewards(prior_rows, prior_metrics)
            if current_policy != prior_policy or current_policy != identity["score_policy"]:
                raise ValueError(f"{agent}: conflicting observed score policies")
            lift = _compute_lift(
                current_scores,
                prior_scores,
                current_rows,
                prior_rows,
                identity["expected_case_ids"],
                score_policy=current_policy,
            )
            custom_lift = _compute_custom_lift(
                average_custom_metrics(current_rows),
                average_custom_metrics(prior_rows),
                current_rows,
                prior_rows,
                expected_case_ids=identity["expected_case_ids"],
                include_overall=not current_metrics and not prior_metrics,
            )
            overall = lift.get("overall") or custom_lift.get("overall")
            if overall is None:
                raise ValueError(f"{agent}: no comparable paired overall score")

            def deltas(values):
                return {
                    key: {"current": value["with_skill"], "prior": value["without_skill"], "delta": value["delta"]}
                    for key, value in values.items()
                    if key != "overall" and isinstance(value, dict) and "delta" in value
                }

            custom_deltas = deltas(custom_lift)
            agents[agent] = {
                "current_overall": overall["with_skill"],
                "prior_overall": overall["without_skill"],
                "delta": overall["delta"],
                "regression": overall["delta"] < 0,
                "metrics": deltas(lift),
                # Keep a metric with no shared cases: it has a count but no delta.
                "custom_metrics": {
                    name: {**custom_deltas.get(name, {}), "paired_cases": value["paired_cases"]}
                    for name, value in custom_lift.items()
                    if name != "overall"
                },
                "pairing": lift.get("basis", {}).get("pairing"),
            }
        if not agents:
            raise ValueError("No selected agents with comparable scores")
        return {
            **unavailable,
            "status": "available",
            **({"evidence": evidence} if evidence else {}),
            "agents": agents,
            "reasons": ["Skill identity is unchanged; comparison is not a version change"]
            if unavailable["identical_skill"]
            else [],
            "regression": any(agent["regression"] for agent in agents.values()),
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        return {**unavailable, "reasons": [f"Version comparison unavailable: {str(exc)[:1024]}"]}


def compare_after_execution(current_dir: Path, selection: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Check the selected prior again after the live evaluation, without publishing an external match."""
    if selection["status"] != "available":
        return selection
    comparison = compare_versions(
        current_dir,
        Path(selection["source_run_dir"]),
        collected_result=result,
        selection=selection,
    )
    return {**comparison, "rejected_candidates": selection["rejected_candidates"]}


def compare_retained_runs(
    root: Path, current: str, prior: str, expect_evidence: tuple[str, str] | None = None
) -> dict[str, Any]:
    """Resolve read-only command selectors and use the live comparison path.

    The result names the resolved current run as ``current_run_id`` when that
    run directory exists. With ``--prior latest`` it also keeps the candidates
    the selection skipped.
    """
    current_run: dict[str, Any] = {}
    try:
        current_dir = retained_run(root, current)
        if current_dir.is_dir():
            current_run["current_run_id"] = current_dir.name
        current_result = None
        selection = None
        if prior == "latest":
            current_result = _read_result(current_dir)
            selection = select_prior_version(
                root, prior, current_result["comparison_identity"], current_run_dir=current_dir
            )
            if selection["status"] != "available":
                return {**selection, **current_run}
            prior_dir = Path(selection["source_run_dir"])
            current_run["rejected_candidates"] = selection["rejected_candidates"]
        else:
            prior_dir = retained_run(root, prior)
        comparison = compare_versions(
            current_dir,
            prior_dir,
            selected_current=current_result,
            selection=selection,
            include_evidence=True,
            expect_evidence=expect_evidence,
        )
        return {**comparison, **current_run}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return {"status": "unavailable", "reasons": [str(exc)], "agents": {}, **current_run}


def unfinished_runs_since(root: Path, run_dir: Path) -> list[str]:
    """Name run directories at least as new as ``run_dir`` that have no completed result.

    ``latest`` only considers completed runs, so an interrupted or still-running
    evaluation is invisible to it and ``latest`` lands on an older run.
    """
    started = _run_timestamp(run_dir.name)
    if started is None:
        return []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return []
    unfinished = []
    for child in children:
        if child.name == run_dir.name or child.name.startswith((".", "_")) or child.name == "latest":
            continue
        child_started = _run_timestamp(child.name)
        if child_started is None or child_started < started or child.is_symlink() or not child.is_dir():
            continue
        if run_directory_sort_key(child, require_completed_result=True) is None:
            unfinished.append(child.name)
    return unfinished


def _same_directory(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except OSError:
        return first.resolve() == second.resolve()


def regression_gate_failures(root: Path, comparison: dict[str, Any], *, current: str) -> list[str]:
    """Return why ``--fail-on-regression`` exits 1, one line each; empty when the gate passes.

    The gate fails on an unavailable comparison, on two selectors that resolve
    to the same run, on ``--current latest`` when a newer run never finished,
    and on any agent whose overall score delta is negative.
    """
    if comparison.get("status") != "available":
        return ["Regression gate failed: comparison unavailable"]
    failures = []
    current_run_id = comparison.get("current_run_id")
    prior_run_dir = comparison.get("source_run_dir")
    if current_run_id and prior_run_dir and _same_directory(root / current_run_id, Path(prior_run_dir)):
        failures.append(
            f"Regression gate failed: --current and --prior both resolve to run {current_run_id}; nothing was compared"
        )
    if current == "latest" and current_run_id and (unfinished := unfinished_runs_since(root, root / current_run_id)):
        failures.append(
            f"Regression gate failed: --current latest resolved to run {current_run_id}, but a newer run has no "
            f"completed result ({', '.join(unfinished[:4])}); pass the id of the run to check as --current"
        )
    agents = comparison.get("agents") if isinstance(comparison.get("agents"), dict) else {}
    regressed = [
        f"{agent} {values['delta']:+.4f}"
        for agent, values in agents.items()
        if isinstance(values, dict) and values.get("regression") is True
    ]
    if comparison.get("regression") is True:
        failures.append("Regression: " + (", ".join(regressed) or "reported"))
    return failures


def retained_comparison_lines(comparison: dict[str, Any]) -> list[str]:
    """Show pin status only for the current read-only command invocation."""
    lines = [f"Current run: {comparison['current_run_id']}"] if comparison.get("current_run_id") else []
    if comparison.get("evidence", {}).get("status") == "matched":
        lines.append("Both runs match the supplied evidence digests.")
    return lines + version_comparison_lines(comparison)


def version_comparison_lines(comparison: dict[str, Any]) -> list[str]:
    """Small shared report section, independent of no-skill lift."""
    if not isinstance(comparison, dict):
        return ["Versus prior version: unavailable (invalid comparison)"]
    if comparison.get("status") != "available":
        reasons = "; ".join(str(reason) for reason in comparison.get("reasons", []))
        return [f"Versus prior version: unavailable ({reasons})"]
    agents = comparison.get("agents")
    if (
        not isinstance(agents, dict)
        or not agents
        or any(
            not isinstance(values, dict)
            or any(
                type(values.get(key)) not in (int, float) or not math.isfinite(values[key])
                for key in ("prior_overall", "current_overall", "delta")
            )
            for values in agents.values()
        )
    ):
        return ["Versus prior version: unavailable (invalid scores)"]
    skill = comparison.get("source_skill_identity")
    revision, digest = _skill_revision(skill if isinstance(skill, dict) else {})
    prefix = f"Versus prior version (run {comparison.get('source_run_id')}, rev {revision or digest or 'unrecorded'})"
    flag = "; identical skill, not a version change" if comparison.get("identical_skill") else ""
    return [
        f"{prefix} · {agent}: overall {values['prior_overall']:.2f} → {values['current_overall']:.2f} "
        f"({values['delta']:+.2f}{', regression' if values['delta'] < 0 else ''}{flag})"
        for agent, values in agents.items()
    ]
