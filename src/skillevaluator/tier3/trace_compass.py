"""Optional NeMo Compass triage of a production trace export.

Compass reads every session of a ``skillevaluator.trace-export`` file and reports
behavior that recurs across sessions. Its patterns only choose which sessions
become review candidates and give reviewers context; they are never expected
outputs, assertions or scores.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from skillevaluator.tier3.compass import compass_environment
from skillevaluator.tier3.trace_import import _CONVERTERS, parse_export
from skillevaluator.utils.structured_data import load_bounded_yaml

COMPASS_PACKAGE = "nemo-compass==0.2.0"
_CONVERTER = Path(__file__).with_name("compass_convert.py")


def _trajectory(session: Mapping[str, Any]) -> dict | None:
    trajectory = session.get("trajectory")
    if isinstance(trajectory, dict):
        return trajectory
    converter = _CONVERTERS.get(session.get("agent")) if isinstance(session.get("agent"), str) else None
    if converter and isinstance(session.get("agent_log"), str):
        try:
            return converter(session["agent_log"]) or None
        except (ValueError, TypeError, AttributeError):
            return None
    return None


def export_sessions(export: Path, output_dir: Path) -> dict[str, Any]:
    """Write one ATIF line per session, keyed by session_id, plus outcome labels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    labels: dict[str, Any] = {}
    skipped: list[str] = []
    with (output_dir / "trajectories.jsonl").open("w", encoding="utf-8") as out:
        for record, session in parse_export(export.read_bytes()):
            sid = session.get("session_id") if isinstance(session, dict) else None
            if not isinstance(sid, str) or not sid or sid in labels:
                skipped.append(f"record {record}: missing or duplicate session_id")
                continue
            trajectory = _trajectory(session)
            if not trajectory or not isinstance(trajectory.get("steps"), list):
                skipped.append(f"{sid}: no trajectory")
                continue
            trajectory = {**trajectory, "trajectory_id": sid}
            if isinstance(trajectory.get("session_id"), str) and trajectory["session_id"] != sid:
                trajectory["session_id"] = sid
            outcome = session.get("outcome", "unknown")
            labels[sid] = {
                "case_id": sid,
                "evaluator_results": {"outcome": outcome if outcome in ("success", "failure") else "unknown"},
                "attributes": {"session_id": sid, "outcome": outcome},
            }
            out.write(json.dumps(trajectory, separators=(",", ":")) + "\n")
    (output_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return {"sessions": len(labels), "skipped": skipped}


def _compass(package: str, *args: str) -> list[str]:
    uvx = shutil.which("uvx")
    if uvx is None:
        raise ValueError("uvx is required to run NeMo Compass; install uv")
    return [uvx, "--from", package, *args]


def _insights(raw: Any) -> list[Mapping[str, Any]]:
    if isinstance(raw, Mapping):
        raw = raw.get("insights", [])
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []


def patterns_from_insights(insights: Any, sessions: set[str]) -> list[dict[str, Any]]:
    patterns = []
    for index, insight in enumerate(_insights(insights), 1):
        support = []
        for item in insight.get("evidence") or []:
            sid = item.get("trace_id") if isinstance(item, Mapping) else None
            if sid in sessions and sid not in support:
                support.append(sid)
        patterns.append(
            {
                "id": f"compass:{index}",
                "name": str(insight.get("name", "")),
                "description": str(insight.get("description", "")),
                "severity": insight.get("severity"),
                "sessions": support,
            }
        )
    return patterns


def analyze_export(
    export: Path,
    output_dir: Path,
    *,
    model: str | None = None,
    api_base: str | None = None,
    max_tokens: int = 16384,
    package: str = COMPASS_PACKAGE,
    timeout: int = 7200,
) -> dict[str, Any]:
    """Run Compass over every session of an export; map patterns back to session IDs."""
    output_dir = output_dir.expanduser().resolve()
    exported = export_sessions(export, output_dir)
    if not exported["sessions"]:
        raise ValueError("The export has no sessions with a trajectory to analyze")
    env = compass_environment(api_base)
    converted = subprocess.run(
        _compass(
            package,
            "python",
            str(_CONVERTER),
            *(str(output_dir / name) for name in ("trajectories.jsonl", "labels.json", "traces.jsonl")),
        ),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    if converted.returncode:
        raise ValueError(f"Compass trace conversion failed: {converted.stderr.strip()[-2000:] or converted.stdout}")
    command = ["compass", "--trace.filesystem.path", str(output_dir / "traces.jsonl")]
    command += ["--output-path", str(output_dir / "insights.yml"), "--max-tokens", str(max_tokens)]
    if model:
        command += ["--model", model]
    if api_base:
        command += ["--api-base", api_base]
    analysis = subprocess.run(
        _compass(package, *command),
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
    path = output_dir / "insights.yml"
    insights = load_bounded_yaml(path.read_text(encoding="utf-8")) if path.is_file() else []
    labels = json.loads((output_dir / "labels.json").read_text(encoding="utf-8"))
    result = {
        "format": "skillevaluator.compass-patterns",
        "version": 1,
        "compass_package": package,
        "export": {"name": export.name, "sha256": hashlib.sha256(export.read_bytes()).hexdigest()},
        "sessions": exported["sessions"],
        "skipped": exported["skipped"],
        "patterns": patterns_from_insights(insights or [], set(labels)),
    }
    (output_dir / "patterns.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def select_sessions(
    patterns_doc: Mapping[str, Any],
    raw: bytes,
    *,
    per_pattern: int = 3,
    controls: int = 2,
) -> tuple[set[str], dict[str, list[dict[str, str]]], dict[str, Any]]:
    """Choose up to per_pattern sessions behind each pattern, plus successful controls.

    Returns the selected session IDs, the pattern context per session, and a summary.
    """
    if patterns_doc.get("format") != "skillevaluator.compass-patterns" or patterns_doc.get("version") != 1:
        raise ValueError("Expected skillevaluator.compass-patterns version 1")
    if patterns_doc.get("export", {}).get("sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Compass patterns were computed from a different export")
    sessions = [s for _, s in parse_export(raw) if isinstance(s, dict) and isinstance(s.get("session_id"), str)]
    known = {s["session_id"] for s in sessions}
    prompts = {s["session_id"]: s.get("prompt") for s in sessions}
    selected: set[str] = set()
    context: dict[str, list[dict[str, str]]] = {}
    for pattern in patterns_doc.get("patterns", []):
        support = [sid for sid in pattern.get("sessions", []) if sid in known]
        if len(support) < 2:
            continue
        # Retries of one prompt would import as duplicates; spread picks across prompts.
        seen: set[Any] = set()
        for sid in support:
            if len(seen) == per_pattern:
                break
            if prompts[sid] not in seen:
                seen.add(prompts[sid])
                selected.add(sid)
        for sid in support:
            context.setdefault(sid, []).append(
                {"id": pattern["id"], "name": pattern.get("name", ""), "description": pattern.get("description", "")}
            )
    flagged = set(context)
    control_ids = [
        s["session_id"] for s in sessions if s.get("outcome") == "success" and s["session_id"] not in flagged
    ]
    selected.update(control_ids[:controls])
    summary = {
        "patterns_used": sorted({c["id"] for items in context.values() for c in items}),
        "sessions_in_export": len(known),
        "selected": len(selected),
        "controls": len(control_ids[:controls]),
        "not_selected": len(known - selected),
    }
    return selected, context, summary
