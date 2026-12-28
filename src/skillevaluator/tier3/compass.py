"""Optional NeMo Compass analysis of a retained Tier 3 run.

Compass reads the run's trajectories and reports behavior that recurs across
cases. Its insights are hypotheses for the Skill Improver to check against the
skill source; they never change scores, verdicts or files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider
from skillevaluator.utils.structured_data import load_bounded_yaml

COMPASS_PACKAGE = "nemo-compass==0.2.0"
ARMS = ("with-skill", "without-skill")
_CONVERTER = Path(__file__).with_name("compass_convert.py")


def trace_id(agent: str, arm: str, entry_id: str, trial_id: str) -> str:
    return f"{agent}/{arm}/{entry_id}/{trial_id}"


def _discovery_entries(run_dir: Path) -> set[str]:
    from skillevaluator.tier3.harbor.report_data import load_dataset_snapshot
    from skillevaluator.tier3.improve import RESERVED_SPLITS

    snapshot = load_dataset_snapshot(run_dir)
    if snapshot is None:
        raise ValueError("A valid retained dataset snapshot is required")
    entries = set()
    for case in snapshot["dataset"]:
        entry_id = next(
            (case[key] for key in ("id", "entry_id", "case_id", "task_id") if case.get(key) is not None), None
        )
        if entry_id is not None and str(case.get("split", "discovery")).lower().strip() not in RESERVED_SPLITS:
            entries.add(str(entry_id))
    return entries


def export_traces(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Write discovery-split trials as ATIF lines plus per-trace grading labels.

    Reserved splits stay out so Compass text cannot carry holdout behavior into edits.
    """
    from skillevaluator.tier3.improvement_signals import _attempt

    run_dir = run_dir.expanduser().resolve()
    discovery = _discovery_entries(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels: dict[str, Any] = {}
    skipped: list[str] = []
    with (output_dir / "trajectories.jsonl").open("w", encoding="utf-8") as out:
        for agent_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
            for arm in ARMS:
                for trial in sorted((agent_dir / arm / "trials").glob("*")):
                    reward_path, trajectory_path = trial / "reward.json", trial / "trajectory.json"
                    if not (reward_path.is_file() and trajectory_path.is_file()):
                        skipped.append(f"{agent_dir.name}/{arm}/{trial.name}: missing reward or trajectory")
                        continue
                    reward = json.loads(reward_path.read_text(encoding="utf-8"))
                    entry_id = str(reward.get("entry_id") or trial.name.split("__", 1)[0])
                    trial_id = str(reward.get("trial_id") or trial.name)
                    if entry_id not in discovery:
                        continue
                    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
                    tid = trace_id(agent_dir.name, arm, entry_id, trial_id)
                    trajectory["trajectory_id"] = tid
                    attempt = _attempt(reward, agent_dir.name)
                    # Arms are different conditions; keep them as separate cases.
                    labels[tid] = {
                        "case_id": entry_id if arm == "with-skill" else f"{entry_id} ({arm})",
                        "evaluator_results": {**attempt["scores"], "condition": arm},
                        "attributes": {"agent": agent_dir.name, "arm": arm, "entry_id": entry_id, "trial_id": trial_id},
                    }
                    out.write(json.dumps(trajectory, separators=(",", ":")) + "\n")
    (output_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return {"traces": len(labels), "skipped": skipped}


def _compass_command(package: str, *args: str) -> list[str]:
    uvx = shutil.which("uvx")
    if uvx is None:
        raise ValueError("uvx is required to run NeMo Compass; install uv")
    return [uvx, "--from", package, *args]


def compass_environment(api_base: str | None = None, provider_model: str | None = None) -> dict[str, str]:
    """Return the process environment, connecting Compass to the configured provider by default.

    An explicit Compass key or endpoint disables this, so the provider key only goes to its own endpoint.
    """
    env = dict(os.environ)
    if api_base or env.get("COMPASS_API_KEY") or env.get("COMPASS_API_BASE"):
        return env
    try:
        config = resolve_llm_provider(env)
    except ProviderConfigurationError:
        return env
    if not config.api_key:
        return env
    env["COMPASS_API_KEY"] = config.api_key
    if config.base_url:
        env["COMPASS_API_BASE"] = config.base_url
    prefix = config.litellm_model.removesuffix(config.model)
    if provider_model or not env.get("COMPASS_MODEL"):
        env["COMPASS_MODEL"] = prefix + (provider_model or config.model)
    return env


def run_compass(
    run_dir: Path,
    output_dir: Path,
    *,
    model: str | None = None,
    api_base: str | None = None,
    provider_model: str | None = None,
    max_tokens: int | None = None,
    package: str = COMPASS_PACKAGE,
    timeout: int = 7200,
) -> dict[str, Any]:
    """Export, convert and analyze one run; return patterns mapped back to attempts."""
    max_tokens = max_tokens or int(os.environ.get("COMPASS_MAX_TOKENS", "32768"))
    output_dir = output_dir.expanduser().resolve()
    exported = export_traces(run_dir, output_dir)
    if not exported["traces"]:
        raise ValueError("The run has no retained discovery trajectories to analyze")
    env = compass_environment(api_base, provider_model)
    converted = subprocess.run(
        _compass_command(
            package,
            "python",
            str(_CONVERTER),
            str(output_dir / "trajectories.jsonl"),
            str(output_dir / "labels.json"),
            str(output_dir / "traces.jsonl"),
        ),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    if converted.returncode:
        raise ValueError(f"Compass trace conversion failed: {converted.stderr.strip()[-2000:] or converted.stdout}")
    conversion = json.loads(converted.stdout.strip().splitlines()[-1])
    command = [
        "compass",
        "--trace.filesystem.path",
        str(output_dir / "traces.jsonl"),
        "--output-path",
        str(output_dir / "insights.yml"),
        "--max-tokens",
        str(max_tokens),
    ]
    if model:
        command += ["--model", model]
    if api_base:
        command += ["--api-base", api_base]
    analysis = subprocess.run(
        _compass_command(package, *command),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=output_dir,
        check=False,
    )
    (output_dir / "compass.log").write_text(analysis.stdout + analysis.stderr, encoding="utf-8")
    if analysis.returncode:
        raise ValueError(f"Compass analysis failed; see {output_dir / 'compass.log'}")
    insights_path = output_dir / "insights.yml"
    insights = load_bounded_yaml(insights_path.read_text(encoding="utf-8")) if insights_path.is_file() else []
    patterns = patterns_from_insights(insights or [], set(json.loads((output_dir / "labels.json").read_text())))
    result = {
        "schema_version": 1,
        "compass_package": package,
        "run_dir": str(Path(run_dir).expanduser().resolve()),
        "traces": exported["traces"],
        "converted": conversion["written"],
        "skipped": exported["skipped"] + conversion["skipped"],
        "patterns": patterns,
    }
    (output_dir / "patterns.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _insight_list(insights: Any) -> list[Mapping[str, Any]]:
    if isinstance(insights, Mapping):
        insights = insights.get("insights", [])
    return [item for item in insights if isinstance(item, Mapping)] if isinstance(insights, list) else []


def patterns_from_insights(insights: Any, known_traces: set[str]) -> list[dict[str, Any]]:
    """Give each insight a citable ID and map its evidence to agent, arm, case and attempt."""
    patterns = []
    for index, insight in enumerate(_insight_list(insights), 1):
        attempts = []
        for item in insight.get("evidence") or []:
            tid = item.get("trace_id") if isinstance(item, Mapping) else None
            if tid in known_traces and tid.count("/") == 3:
                agent, arm, entry_id, trial_id = tid.split("/")
                attempts.append({"agent": agent, "arm": arm, "entry_id": entry_id, "trial_id": trial_id})
        patterns.append(
            {
                "id": f"compass:{index}",
                "name": str(insight.get("name", "")),
                "description": str(insight.get("description", "")),
                "severity": insight.get("severity"),
                "attempts": attempts,
            }
        )
    return patterns


def citable_patterns(compass: Mapping[str, Any], evidence: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """Keep patterns backed by failed with-skill discovery attempts of this exact run.

    Without-skill attempts stay as context only: a problem seen without the skill
    is not evidence about the skill. Returns (kept, excluded-with-reason).
    """
    if Path(str(compass.get("run_dir", ""))).resolve() != Path(str(evidence.get("run_dir", ""))).resolve():
        raise ValueError("Compass patterns were produced from a different run")
    failed = {
        (agent, case["entry_id"], str(attempt["trial_id"]))
        for agent, data in evidence["agents"].items()
        for case in data["cases"]
        for attempt in case["attempts"]
        if attempt["findings"]
    }
    kept, excluded = [], []
    for pattern in compass.get("patterns", []):
        supporting = [
            a
            for a in pattern["attempts"]
            if a["arm"] == "with-skill" and (a["agent"], a["entry_id"], a["trial_id"]) in failed
        ]
        if not supporting:
            excluded.append(
                {
                    "id": pattern["id"],
                    "name": pattern["name"],
                    "reason": "no failed with-skill discovery attempt supports it",
                }
            )
            continue
        kept.append(
            {
                **{key: pattern[key] for key in ("id", "name", "description", "severity")},
                "supporting_attempts": supporting,
                "supporting_cases": sorted({a["entry_id"] for a in supporting}),
                "without_skill_attempts": sum(a["arm"] == "without-skill" for a in pattern["attempts"]),
            }
        )
    return kept, excluded
