"""Root-cause evidence for with-skill attempts that never activated the evaluated skill.

Deterministic and local: reads retained trajectories and the static harness check.
Causes are classified from what the agent saw (harness listing) and what it said on
its first turn; they are hypotheses the improver must still confirm against the source.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

CAUSES = {
    "not_visible": "The skill was missing or cut off in the skill list the agent was shown.",
    "load_failed": "The agent tried to load the skill and the load failed.",
    "other_tool_or_skill": "The agent chose a different skill or tool instead.",
    "judged_unnecessary": "The skill was available, but the agent judged the task simple enough to do without it.",
    "not_considered": "The skill was available, but the agent's first turn never considered it.",
}
SKILL_TOOLS = {"skill", "load_skill", "use_skill"}
UNNECESSARY = re.compile(
    r"straightforward|simple|just (?:write|draft|provide|output|create)|directly|"
    r"(?:don'?t|do not) need|no need|without (?:any )?tools|standalone|"
    r"not overcomplicate|keep it (?:brief|concise)",
    re.IGNORECASE,
)
QUOTE_CHARS = 320


def _calls(trajectory: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [
        (call, step.get("observation") or {})
        for step in trajectory.get("steps", [])
        if step.get("source") == "agent"
        for call in step.get("tool_calls") or []
    ]


def _activation(trajectory: dict[str, Any], skill: str) -> str | None:
    """Return 'activated', 'failed' or None when the skill was never requested."""
    for call, observation in _calls(trajectory):
        name = str(call.get("function_name") or "").lower()
        arguments = json.dumps(call.get("arguments") or {})
        if (name in SKILL_TOOLS and skill in arguments) or f"{skill}/SKILL.md" in arguments:
            text = json.dumps(observation)
            loaded = "skill_content" in text or "# " in text
            return "activated" if loaded and "error" not in text.lower()[:200] else "failed"
    return None


def _first_turn(trajectory: dict[str, Any]) -> tuple[str, list[str]]:
    for step in trajectory.get("steps", []):
        if step.get("source") == "agent":
            text = " ".join(str(step.get(key) or "") for key in ("reasoning_content", "message"))
            tools = [str(call.get("function_name") or "") for call in step.get("tool_calls") or []]
            return " ".join(text.split()), tools
    return "", []


def _prompt(trajectory: dict[str, Any]) -> str:
    step = next((s for s in trajectory.get("steps", []) if s.get("source") == "user"), {})
    return " ".join(str(step.get("message") or "").split())


def _quote(text: str, skill: str) -> str:
    match = UNNECESSARY.search(text) or re.search(re.escape(skill), text)
    start = max(0, match.start() - QUOTE_CHARS // 2) if match else 0
    return text[start : start + QUOTE_CHARS]


def _classify(first_turn: str, tools: list[str], skill: str, listing: dict[str, Any] | None) -> str:
    if listing and listing.get("status") == "not_visible":
        return "not_visible"
    if UNNECESSARY.search(first_turn):
        return "judged_unnecessary"
    if any(tool.lower() in SKILL_TOOLS for tool in tools):
        return "other_tool_or_skill"
    return "not_considered"


def _runtime_skill_copy(run_dir: Path, agent: str, skill: str) -> Path | None:
    root = run_dir / "_harbor-tasks" / agent / "with"
    return next((p for p in sorted(root.glob(f"*/environment/skills/{skill}")) if p.is_dir()), None)


def harness_evidence(run_dir: Path, agent: str, skill: str) -> dict[str, Any] | None:
    """Static harness check of the exact skill copy the agent received, for its own harness only."""
    from skillevaluator.harness import evaluate_harnesses

    copy = _runtime_skill_copy(run_dir, agent, skill)
    if copy is None:
        return None
    try:
        result = evaluate_harnesses(copy, agent)[0]
    except ValueError:
        return None
    listed = result.listed or {}
    cut_trigger = any(f.get("outcome") == "listing shortened" for f in result.findings)
    return {
        "harness": result.harness,
        "version": result.version,
        "status": "not_visible" if result.status == "not_loaded" or cut_trigger else result.status,
        "listing_mode": listed.get("mode"),
        "listed_description": listed.get("text"),
        "findings": [
            {
                "id": f"harness:{agent}:{finding['id']}",
                "kind": "harness_finding",
                "effect": finding.get("effect"),
                "message": finding.get("message"),
                "fix": finding.get("fix"),
            }
            for finding in result.findings
        ],
    }


def analyze_activation(run_dir: Path, evidence: dict[str, Any], skill: str) -> dict[str, Any]:
    """Classify why discovery with-skill attempts did or did not activate ``skill``."""
    run_dir = Path(run_dir)
    findings: list[dict[str, Any]] = []
    harness: dict[str, Any] = {}
    cases: list[dict[str, Any]] = []
    for agent, data in evidence.get("agents", {}).items():
        listing = harness_evidence(run_dir, agent, skill)
        if listing:
            harness[agent] = listing
        skipped: dict[str, list[dict[str, Any]]] = {}
        for case in data.get("cases", []):
            used = total = 0
            prompt = ""
            for attempt in case.get("attempts", []):
                source = (attempt.get("execution_evidence") or {}).get("source")
                path = run_dir / str(source)
                if not source or not path.is_file():
                    continue
                raw = path.read_bytes()
                expected = (attempt.get("execution_evidence") or {}).get("sha256")
                if expected and hashlib.sha256(raw).hexdigest() != expected:
                    continue
                trajectory = json.loads(raw)
                prompt = prompt or _prompt(trajectory)
                total += 1
                state = _activation(trajectory, skill)
                if state == "activated":
                    used += 1
                    continue
                first_turn, tools = _first_turn(trajectory)
                cause = "load_failed" if state == "failed" else _classify(first_turn, tools, skill, listing)
                skipped.setdefault(cause, []).append(
                    {
                        "case_id": case.get("entry_id"),
                        "trial_id": attempt.get("trial_id"),
                        "first_turn": _quote(first_turn, skill),
                    }
                )
            if total:
                cases.append(
                    {
                        "agent": agent,
                        "case_id": case.get("entry_id"),
                        "activated": used,
                        "attempts": total,
                        "prompt": prompt[:QUOTE_CHARS],
                    }
                )
        for cause, attempts in sorted(skipped.items(), key=lambda item: -len(item[1])):
            findings.append(
                {
                    "id": f"activation:{agent}:{cause}",
                    "kind": "activation_rca",
                    "agent": agent,
                    "cause": cause,
                    "description": CAUSES[cause],
                    "attempts": len(attempts),
                    "supporting_cases": sorted({a["case_id"] for a in attempts}),
                    "trial_ids": [a["trial_id"] for a in attempts],
                    "first_turn_quotes": [a["first_turn"] for a in attempts[:3]],
                }
            )
    return {
        "schema_version": 1,
        "skill": skill,
        "findings": findings,
        "harness": harness,
        "cases": cases,
        "policy": (
            "Causes are classified from the agent's first turn and the static harness listing. "
            "Compare prompts of cases that activated the skill with those that skipped it."
        ),
    }


def evidence_ids(analysis: dict[str, Any] | None) -> set[str]:
    if not analysis:
        return set()
    return {f["id"] for f in analysis.get("findings", [])} | {
        f["id"] for listing in analysis.get("harness", {}).values() for f in listing.get("findings", [])
    }
