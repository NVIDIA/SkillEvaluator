# SPDX-License-Identifier: Apache-2.0
"""Checks on a bundle run that need no agent: the dataset the wrapper will stage, and the arms the run will launch.

A lift mode adds arms, and every arm repeats every case, so the run is checked before any trial is paid for. The
cases are the ones :func:`skillevaluator.tier3.plugin_prepare.read_dataset_entries` returns, which are read by the
code that stages the wrapper's dataset, so the check cannot see a different dataset than the agents do.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from skillevaluator.tier3.eval_core.plugin_signals import is_cross_component_case, validate_plugin_case_fields
from skillevaluator.tier3.evals_spec import should_trigger_type_error
from skillevaluator.tier3.plugin_prepare import PreparationError
from skillevaluator.utils.redaction import redact_printable_text

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from skillevaluator.tier3.plugin_prepare import DatasetCase

#: How many field problems a refusal lists; the total is always stated.
MAX_REPORTED_PROBLEMS = 5
#: The lift modes that also run the member-skills arm.
_MEMBER_ARM_MODES = frozenset({"integration", "both", "ladder"})
_MAX_TEXT_CHARS = 300

#: Where a run says, one line at a time, what it will do just before the first agent starts (the arms it will
#: launch, and why a lift mode was reduced). Presentation only. The command line sets it for the length of a run;
#: it is unset for every other caller, so a run started through the API stays silent.
announcer: ContextVar[Callable[[str], None] | None] = ContextVar("announcer", default=None)


class LiftModeUsageError(ValueError):
    """The run options contradict the lift mode: a usage error, raised before anything is prepared."""


class DatasetFieldsError(PreparationError):
    """A case declares dataset fields that cannot be scored."""


class IntegrationUnavailableError(PreparationError):
    """Integration was requested alone, and the dataset has no case that can show it."""


def _printable(text: object, *, limit: int = _MAX_TEXT_CHARS) -> str:
    return redact_printable_text(str(text), max_len=limit)


def require_baseline_for_lift(mode: str, skip_baseline: bool) -> None:
    """Refuse ``--skip-baseline`` with a mode that compares the full bundle with a baseline."""
    if skip_baseline and mode in {"both", "ladder"}:
        raise LiftModeUsageError(
            f"--skip-baseline cannot be combined with lift mode '{mode}', which compares the full bundle with a "
            "baseline as well as with its member skills. Drop --skip-baseline, or use --lift-mode integration, "
            "which has no baseline arm."
        )


@dataclass(frozen=True)
class DatasetReadiness:
    """What the staged cases can show, counted once for every check that reads them."""

    n_cases: int
    n_member_skills: int
    #: Cases marked ``cross_component`` that name two or more member skills (the rule the report uses).
    n_cross_component: int
    #: The first :data:`MAX_REPORTED_PROBLEMS` problems, each naming its dataset file and case.
    problems: tuple[str, ...]
    n_problems: int

    def require_valid_fields(self) -> None:
        """Stop the run when a case declares fields that cannot be scored."""
        if not self.n_problems:
            return
        noun = "problem" if self.n_problems == 1 else "problems"
        shown = f" (first {len(self.problems)} shown)" if self.n_problems > len(self.problems) else ""
        head = f"The evaluation dataset has {self.n_problems} field {noun}{shown}. No agent was started."
        raise DatasetFieldsError("\n  - ".join([head, *self.problems]))


def check_dataset(
    cases: Sequence[DatasetCase], member_skills: Sequence[str], *, signal_fields: bool = True
) -> DatasetReadiness:
    """Count the cross-component cases and collect the problems in dataset fields."""
    positions: dict[str, int] = {}
    cross = total = 0
    problems: list[str] = []
    for case in cases:
        position = positions[case.source] = case.source_position or positions.get(case.source, 0) + 1
        cross += is_cross_component_case(case.entry, member_skills)
        raw_id = case.entry.get("id")
        name = _printable(
            raw_id if isinstance(raw_id, (str, int)) and str(raw_id).strip() else f"#{position}", limit=80
        )
        case_problems = list(validate_plugin_case_fields(case.entry)) if signal_fields else []
        trigger_problem = should_trigger_type_error(case.entry)
        if trigger_problem is not None:
            case_problems.append(trigger_problem)
        for problem in case_problems:
            total += 1
            if len(problems) < MAX_REPORTED_PROBLEMS:
                problems.append(f"{_printable(case.source, limit=160)}, case '{name}': {_printable(problem)}")
    return DatasetReadiness(len(cases), len(member_skills), cross, tuple(problems), total)


def choose_lift_mode(requested: str, readiness: DatasetReadiness) -> tuple[str, str | None]:
    """The lift mode the run uses and, when it differs from the request, why.

    Integration alone is refused without a cross-component case. ``both`` and ``ladder`` still answer the
    effectiveness question, so they fall back to it. A dataset with no cases at all is left for staging to report.
    """
    if requested not in _MEMBER_ARM_MODES or not readiness.n_cases or readiness.n_cross_component:
        return requested, None
    skills = readiness.n_member_skills
    reason = (
        "Integration needs cross-component cases: a case with cross_component: true that names two or more of the "
        f"bundle's member skills in expected_skills. None of the {readiness.n_cases} cases is one"
        + (f", and the bundle has {skills} member skill{'' if skills == 1 else 's'}." if skills < 2 else ".")
    )
    if requested == "integration":
        raise IntegrationUnavailableError(f"{reason} Add such cases, or use --lift-mode effectiveness.")
    return "effectiveness", (
        f"{reason} Lift mode '{requested}' falls back to effectiveness: the run compares the full bundle "
        "with its baseline only."
    )


@dataclass(frozen=True)
class ArmPlan:
    """The arms each agent will run, by lift mode, and why the loose-parts arm is missing where it is."""

    mode: str
    arms: Mapping[str, tuple[str, ...]]
    loose_parts_missing: Mapping[str, str]

    def lines(self, *, n_cases: int, n_attempts: int | None) -> list[str]:
        """The console text: arms per agent, the trial count when the attempts are known, and the multiplier."""
        attempts = str(n_attempts) if n_attempts else "attempts"
        out = [f"Lift mode: {self.mode}. Arms per agent (trials = {n_cases} cases x {attempts} x arms):"]
        for agent, names in self.arms.items():
            count = len(names)
            detail = [f"{count} arm{'' if count == 1 else 's'}"]
            if n_attempts:
                detail.append(f"{n_cases * n_attempts * count} trials")
            if self.mode != "effectiveness" and count != 2:
                detail.append(f"{count / 2:g}x an effectiveness run")
            out.append(f"  {agent}: {', '.join(names)} ({', '.join(detail)})")
            if agent in self.loose_parts_missing:
                out.append(f"    loose parts not measured: {self.loose_parts_missing[agent]}")
        out.append("Every arm runs every case and attempt, and --max-attempts-total counts all of them.")
        return out


def plan_arms(
    mode: str,
    agents: Sequence[str],
    *,
    baseline: bool,
    has_member_skills: bool,
    decisions: Mapping[str, Any] | None = None,
    source: Any = None,
) -> ArmPlan:
    """The arms the run will launch for each agent.

    ``decisions`` and ``source`` are the run's load decisions and native snapshot, used only to ask the
    comparison code whether an agent's loose-parts arm can run (native Claude Code only).
    """
    from skillevaluator.tier3.harbor.loose_parts_arm import loose_parts_refusal
    from skillevaluator.tier3.loose_parts import LOOSE_AGENT

    arms: dict[str, tuple[str, ...]] = {}
    missing: dict[str, str] = {}
    for agent in agents:
        names = ["full bundle"]
        if baseline:
            names.append("baseline")
        if mode in _MEMBER_ARM_MODES and has_member_skills:
            names.append("member skills")
        if mode == "ladder":
            if loose_parts_refusal(agent, (decisions or {}).get(agent), source) is None:
                names.append("loose parts")
            else:
                missing[agent] = (
                    "needs native loading (--plugin-load native)"
                    if agent == LOOSE_AGENT
                    else "measured only for Claude Code with native loading"
                )
        arms[agent] = tuple(names)
    return ArmPlan(mode, arms, missing)


def setting_lines(*, load: object, load_given: bool, retries: object, retries_given: bool) -> list[str]:
    """The loading mode and setup retries the run will use, said only when they are not the defaults.

    The defaults are wrapper loading and no retries. A value that is not given on the command line comes from
    the bundle's own ``evals/config.yml``, which a run with no option still reads, so each line says which.
    A retry runs the whole evaluation again (``run_private_evaluation``), so every arm repeats.
    """
    lines = []
    if isinstance(load, str) and load != "wrapper":
        source = "--plugin-load" if load_given else "evals/config.yml"
        lines.append(f"Loading mode: {_printable(load, limit=20)} ({source}).")
    if type(retries) is int and retries > 0:
        source = "--trial-retries" if retries_given else "evals/config.yml"
        lines.append(f"Setup retries: up to {retries} ({source}); each retry repeats every arm.")
    return lines


def probe_plan_lines(targets: Sequence[Mapping[str, Any]], grants: Sequence[str]) -> list[str]:
    """What the host probe will do, and which header variables it would send to which host.

    Said before the probe's first request. Names only: the plan never reads a variable's value. Each server's
    listed variables are the ones a grant reaches and its declared headers reference, as the probe itself
    decides (``planned_env_sends``); the endpoint policy may still refuse a host, and then nothing is sent.
    """
    from skillevaluator.tier3.mcp_proof import MAX_PROBE_SERVERS, parse_env_grant, planned_env_sends

    count = min(len(targets), MAX_PROBE_SERVERS)
    if not count:
        return ["Host probe (--probe-mcp): the bundle declares no URL MCP server, so nothing will be contacted."]
    lines = [
        f"Host probe (--probe-mcp): {count} URL MCP server{'' if count == 1 else 's'} will be contacted from this "
        "host, with initialize and tools/list only. Redirects and proxies are not used, and a private host is "
        "probed only when the policy allows it (mcp.allowed_private_hosts)."
    ]
    plan = planned_env_sends(targets, grants)
    if plan:
        lines.append("Header variables the probe would send (names only; this plan never shows values):")
        lines.extend(
            f"  {_printable(server, limit=120)} -> {_printable(host, limit=120)}: "
            + ", ".join(_printable(name, limit=120) for name in names)
            for server, host, names in plan
        )
    elif grants:
        lines.append("No server header has a complete set of grants, so no header variable is sent.")
    else:
        lines.append("No variable is granted (--probe-mcp-env), so no header variable is sent.")
    bare = [grant.name for grant in map(parse_env_grant, grants) if not grant.host and not grant.server]
    if bare:
        lines.append(
            f"Warning: a bare grant ({', '.join(dict.fromkeys(bare))}) can go to every URL MCP server with a "
            "fully granted header that references it. Prefer NAME=HOST or NAME@SERVER."
        )
    return lines
