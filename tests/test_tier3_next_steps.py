# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run-level Tier 3 next steps: grounded, distinct, and honest about weak evidence."""

import io
import json
from pathlib import Path

import pytest
from rich.console import Console
from tests.reporting.test_case_findings_report import _run
from tests.test_tier3_case_summary import _agent, _case, _reward, _trial

from skillevaluator.evaluation.tier3_report import (
    _validation_result_from_payload,
    agent_eval_result_from_directory,
    build_agent_eval_payload,
    render_agent_eval_html_report,
)
from skillevaluator.reporting import MarkdownReporter
from skillevaluator.tier3.case_summary import _env_errors, what_to_fix
from skillevaluator.tier3.harbor import DEFAULT_LLM_VERIFIER_TIMEOUT_SEC
from skillevaluator.tier3.next_steps import HYPOTHESIS, LIMITED, SUPPORTED, next_steps
from skillevaluator.tier3.result_display import render_evaluation_result, render_result

_IDS = ("c1", "c2", "c3", "c4", "c5")
_SKILL_MD = Path(__file__).resolve().parents[1] / "skills" / "skillevaluator" / "SKILL.md"


def _dataset(run: Path, *, negative: bool = True, ids: tuple[str, ...] = _IDS) -> None:
    entries = [{"id": case_id, "question": "q", "expected_skill": "demo"} for case_id in ids]
    if negative:
        entries.append({"id": "neg", "question": "unrelated", "expected_skill": None})
    run.mkdir(parents=True, exist_ok=True)
    (run / "dataset_snapshot.json").write_text(json.dumps({"dataset": entries}))


def _helps(ids: tuple[str, ...] = _IDS, *, negative: bool = True) -> dict:
    with_cases = {case_id: _case(True, True) for case_id in ids}
    without_cases = {case_id: _case(False, False) for case_id in ids}
    if negative:
        with_cases["neg"] = _case(True, True)
        without_cases["neg"] = _case(True, True)
    return _agent(with_cases, without_cases)


def _kinds(steps: list[dict]) -> list[str]:
    return [step["kind"] for step in steps]


def test_clean_run_with_enough_cases_and_a_negative_control_needs_no_next_step(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert next_steps({"agents": {"a": _helps()}}, run_dir=tmp_path) == []


def test_missing_attempts_come_first_and_limit_the_other_steps(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1", "c2"))
    agent = _helps(("c1", "c2"))
    agent["pass_at_k"]["with_skill"]["cases"]["c1"] = _case(True, missing=1)

    steps = next_steps({"agents": {"a": agent}}, run_dir=tmp_path)

    assert _kinds(steps) == ["incomplete run", "more cases"]
    assert steps[0]["strength"] == SUPPORTED and steps[0]["target"] == "evaluation"
    assert "a/c1 (with-skill)" in steps[0]["evidence"]
    assert steps[1]["strength"] == LIMITED


def test_run_errors_already_listed_per_case_are_not_repeated(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1", "c2"))
    agent = _helps(("c1", "c2"))
    agent["pass_at_k"]["with_skill"]["cases"]["c1"] = _case(True, missing=1)

    steps = next_steps({"agents": {"a": agent}}, run_dir=tmp_path, fixes=[{"kind": "run error"}])

    assert _kinds(steps) == ["more cases"]
    assert steps[0]["strength"] == LIMITED


def test_mixed_attempts_ask_for_more_attempts_before_editing_anything(tmp_path: Path) -> None:
    _dataset(tmp_path)
    agent = _helps()
    agent["pass_at_k"]["with_skill"]["cases"]["c2"] = _case(True, False)

    [step] = next_steps({"agents": {"a": agent}}, run_dir=tmp_path)

    assert step["kind"] == "inconsistent results" and step["target"] == "evaluation"
    assert "`--n-attempts 4`" in step["action"]
    assert step["evidence"] == "a/c2 with-skill ✓✗"

    result = {"agents": {"a": agent}, "attempt_policy": {"stop_on_pass": True}}
    [stopped_step] = next_steps(result, run_dir=tmp_path)
    assert "`--n-attempts 4 --no-stop-on-pass`" in stopped_step["action"]


def test_single_attempt_runs_are_flagged_but_stop_on_pass_skips_are_not(tmp_path: Path) -> None:
    _dataset(tmp_path)
    once = _agent(
        {case_id: _case(True) for case_id in (*_IDS, "neg")},
        {case_id: _case(False) for case_id in _IDS} | {"neg": _case(True)},
    )
    assert _kinds(next_steps({"agents": {"a": once}}, run_dir=tmp_path)) == ["single attempt"]

    skipped = {**_case(True), "attempts_skipped": 2}
    stopped = _agent(
        {case_id: dict(skipped) for case_id in (*_IDS, "neg")},
        {case_id: _case(False, False, False) for case_id in _IDS} | {"neg": dict(skipped)},
    )
    assert next_steps({"agents": {"a": stopped}}, run_dir=tmp_path) == []


def test_failed_unscored_attempts_do_not_recommend_spending_on_more_repetitions(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1",), negative=False)
    failed = _agent({"c1": _case(missing=1)}, {"c1": _case(missing=1)})
    failed["execution_status"] = "failed"

    steps = next_steps({"agents": {"codex": failed}}, run_dir=tmp_path, fixes=[{"kind": "run error"}])

    assert "single attempt" not in _kinds(steps)
    assert all("--n-attempts" not in step["action"] for step in steps)


def test_agent_dependent_effect_is_a_hypothesis_to_test(tmp_path: Path) -> None:
    _dataset(tmp_path)
    flat = _agent(
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
    )

    [step] = next_steps({"agents": {"claude-code": _helps(), "codex": flat}}, run_dir=tmp_path)

    assert step["kind"] == "agent-dependent effect" and step["strength"] == HYPOTHESIS
    assert "claude-code +83 pp" in step["problem"] and "codex +0 pp" in step["problem"]
    assert step["action"].startswith("Test the hypothesis that codex")


def test_never_activated_agent_does_not_trigger_single_agent_experiment(tmp_path: Path) -> None:
    _dataset(tmp_path)
    never = {**_helps(), "skill_activation": {"status": "never_activated"}}
    flat = _agent(
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
    )

    steps = next_steps({"agents": {"claude-code": never, "codex": flat}}, run_dir=tmp_path)

    assert "agent experiment" not in _kinds(steps)


def test_few_cases_ask_for_more_cases_and_negative_controls_do_not_count(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1", "c2"))

    [step] = next_steps({"agents": {"a": _helps(("c1", "c2"))}}, run_dir=tmp_path)

    assert step["kind"] == "more cases" and step["target"] == "dataset"
    assert step["problem"].startswith("only 2 skill case(s)") and step["evidence"] == "c1, c2"
    assert "keep the existing cases and their expectations" in step["action"]
    rewritten = [{"kind": "eval case", "case": "c1"}]
    assert _kinds(next_steps({"agents": {"a": _helps(("c1", "c2"))}}, run_dir=tmp_path, fixes=rewritten)) == [
        "more cases"
    ]
    saturated = [{"kind": "eval case", "case": "all cases"}]
    assert next_steps({"agents": {"a": _helps(("c1", "c2"))}}, run_dir=tmp_path, fixes=saturated) == []


def test_missing_negative_control_is_reported_only_with_a_dataset_snapshot(tmp_path: Path) -> None:
    result = {"agents": {"a": _helps(negative=False)}}
    assert next_steps(result, run_dir=tmp_path) == []

    _dataset(tmp_path, negative=False)
    [step] = next_steps(result, run_dir=tmp_path)
    assert step["kind"] == "negative controls" and step["target"] == "dataset"
    assert '"expected_skill": null' in step["action"]


def test_single_agent_without_a_clear_gain_suggests_an_agent_experiment(tmp_path: Path) -> None:
    _dataset(tmp_path)
    flat = _agent(
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
        {case_id: _case(True, True) for case_id in (*_IDS, "neg")},
    )

    [step] = next_steps({"agents": {"opencode": flat}}, run_dir=tmp_path)

    assert step["kind"] == "agent experiment" and step["strength"] == HYPOTHESIS
    assert "`--agents opencode,<agent>`" in step["action"] and "keeping the dataset unchanged" in step["action"]


def test_steps_are_capped_distinct_and_never_weaken_the_dataset(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1",), negative=False)
    agent = _agent({"c1": _case(True, False, missing=1)}, {"c1": _case(True, False, False)})

    steps = next_steps({"agents": {"opencode": agent}}, run_dir=tmp_path)

    assert _kinds(steps) == ["incomplete run", "inconsistent results", "more cases"]
    text = " ".join(value for step in steps for value in step.values()).lower()
    assert not any(word in text for word in ("remove", "delete", "loosen", "lower the"))


def test_baseline_only_and_never_activated_runs_get_no_next_steps(tmp_path: Path) -> None:
    baseline_only = {**_helps(), "conditions": {"with_skill": {"execution_status": "skipped"}}}
    never = {**_helps(), "skill_activation": {"status": "never_activated"}}
    assert next_steps({"agents": {"a": baseline_only}}, run_dir=tmp_path) == []
    assert next_steps({"agents": {"a": never}}, run_dir=tmp_path) == []


def test_cli_prints_next_steps_after_the_case_summary(tmp_path: Path) -> None:
    _dataset(tmp_path, ids=("c1", "c2"))
    result = {"execution_status": "succeeded", "run_dir": str(tmp_path), "agents": {"a": _helps(("c1", "c2"))}}

    output = render_result(result)

    assert output.index("How to improve") < output.index("Next steps")
    assert "1. only 2 skill case(s) were evaluated" in output and "[dataset]" in output
    assert "check: With 5 or more skill cases the verdict keeps its direction." in output


_JQ = "bash: line 1: jq: command not found\n"
# The stderr of `python -m pypdf.cli` when the pypdf package is missing.
_PY_M = (
    "/usr/local/bin/python3: Error while finding module specification for 'pypdf.cli' "
    "(ModuleNotFoundError: No module named 'pypdf')\n"
)
_JSON_ROW = '| `{"message": "jq: command not found"}` | Install jq |'


@pytest.mark.parametrize(
    ("observation", "errors"),
    [
        (_JQ, ["jq: command not found"]),
        (f"Exit code: 127\n{_JQ}", ["jq: command not found"]),
        ({"exit_code": 127, "output": _JQ}, ["jq: command not found"]),
        (json.dumps({"exit_code": 127, "output": _JQ}), ["jq: command not found"]),
        (json.dumps({"exit_code": 127, "output": _JQ}, separators=(",", ":")), ["jq: command not found"]),
        ("zsh: command not found: jq", ["command not found: jq"]),
        (
            "Traceback (most recent call last):\n  import pypdf\nModuleNotFoundError: No module named 'pypdf'\n",
            ["No module named 'pypdf'"],
        ),
        ("E   ModuleNotFoundError: No module named 'pypdf'", ["No module named 'pypdf'"]),
        ("/usr/local/bin/python3: No module named pypdf", ["No module named pypdf"]),
        ("pydicom not available: No module named 'pydicom'", ["No module named 'pydicom'"]),
        (json.dumps({"exit_code": 1, "output": f"ok\n\t{_JQ}"}), ["jq: command not found"]),
        ("\x1b[31m/bin/bash: line 1: jq: command not found\x1b[0m", ["jq: command not found"]),
        ("\tError: pdftotext is not installed", ["pdftotext is not installed"]),
        (
            "FileNotFoundError: [Errno 2] No such file or directory: 'in.pdf'",
            ["[Errno 2] No such file or directory: 'in.pdf'"],
        ),
        (_PY_M, ["No module named 'pypdf'"]),
        ("\u274c pdftotext is not installed", ["pdftotext is not installed"]),
        ('{"message": "jq: command not found"}', ["jq: command not found"]),
        (json.dumps(["ok", _JQ]), ["jq: command not found"]),
        ("| `skillevaluator: command not found` | CLI not installed or not on `PATH` |", []),
        ("If you see `jq: command not found` or `No module named 'harbor'`, install it.", []),
        ('If you see "jq: command not found", install jq.', []),
        ("00273| | `skillevaluator: command not found` | CLI not installed or not on `PATH` |", []),
        ("     1\u2192jq: command not found", []),
        (_JSON_ROW, []),
        ('Example output:\n{"message": "jq: command not found"}\n', []),
        ('print("\\nskillevaluator: command not found")', []),
        pytest.param(f"{'x' * 200_000}\n{_JQ}", [], id="error-after-the-200000-character-cap"),
    ],
)
def test_sandbox_errors_are_read_only_from_the_start_of_output_lines(
    tmp_path: Path, observation: object, errors: list[str]
) -> None:
    steps = [{"source": "user", "observation": _JQ}, {"source": "agent", "observation": observation}]
    (tmp_path / "trajectory.json").write_text(json.dumps({"steps": steps}), encoding="utf-8")

    assert _env_errors(tmp_path, tmp_path) == errors


@pytest.mark.parametrize(
    ("command_output", "kind", "what"),
    [
        ("", "skill", "the answer omitted the exit codes"),
        (f"Exit code: 127\n{_JQ}", "environment", "tool/dependency errors in the sandbox: jq: command not found"),
        (f"Exit code: 1\n{_PY_M}", "environment", "tool/dependency errors in the sandbox: No module named 'pypdf'"),
        (f"\n{_JSON_ROW}\n", "skill", "the answer omitted the exit codes"),
    ],
)
def test_error_text_in_a_skill_md_the_agent_read_is_not_a_sandbox_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command_output: str, kind: str, what: str
) -> None:
    from skillevaluator.tier3.eval_core import llm_judge

    # Importing LiteLLM leaves this set for the rest of the process.
    monkeypatch.setenv(
        "TIKTOKEN_CACHE_DIR", "/opt/venv/lib/python3.12/site-packages/litellm/litellm_core_utils/tokenizers"
    )
    skill_md = _SKILL_MD.read_text(encoding="utf-8")
    assert "| `skillevaluator: command not found` |" in skill_md and "`No module named 'harbor'`" in skill_md
    _trial(tmp_path, "a", "t0", _reward(True, "the answer omitted the exit codes"), skill_md + command_output)
    prompts: list[str] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", lambda prompt, **_: prompts.append(prompt) or (None, "offline"))

    [fix] = what_to_fix({"agents": {"a": _agent({"c1": _case(False)}, {})}}, run_dir=tmp_path)

    assert (fix["kind"], fix["what"], fix["fallback_reason"]) == (kind, what, "llm_unavailable_or_invalid")
    files = ("scripts/requirements.txt", "scripts/apt-packages.txt", "evals/environment/Dockerfile")
    assert len(prompts) == 1 and all(name in prompts[0] for name in files)
    assert kind != "environment" or all(name in fix["action"] for name in files)


_JUDGE_BUDGET_STEPS = (
    "A judge ran out of its time budget. Set SKILL_EVAL_LLM_JUDGE_BUDGET_SEC (seconds per judge, default 180) "
    "higher in the environment that runs skillevaluator, and raise --timeout-multiplier with it.",
    "Allow for up to three judges plus verifier overhead. For generated tasks, the starting verifier timeout "
    "is 600 seconds, so three 300-second budgets plus 60 seconds need --timeout-multiplier 1.6. "
    "For native Harbor tasks, use the verifier timeout configured for the task when calculating the multiplier. "
    "Then run the evaluation again.",
)
# The incomplete panel with and without per-trial rows, then the two-arm summary in its short and long form.
_JUDGE_FAILURE_VIEWS = ("incomplete", "run error only", "compact", "verbose")


def _judge_failure_words(detail: str, view: str) -> str:
    """The terminal summary of a run that lost an attempt to its judge: 80 columns as in CI, borders removed."""
    reason = f"Required judge evaluation failed: accuracy: {detail}"
    errors = [f"Unscoreable reward in c1__t1: {reason}", "Scored attempt coverage is 3/4"]
    failed = {"execution_status": "failed", "execution_errors": errors}
    agent = {
        **_helps(("c1", "c2")),
        "execution_status": "failed",
        "conditions": {
            "with_skill": failed if view == "incomplete" else {"execution_status": "succeeded"},
            "without_skill": failed,
        },
        "trial_failures": {"without_skill": [{"trial": "c1__t1", "reason": reason}]},
    }
    agents = {} if view == "run error only" else {"a": agent}
    result = {"execution_status": "failed", "execution_errors": errors, "agents": agents}
    stream = io.StringIO()
    render_evaluation_result(
        result, console=Console(file=stream, width=80, color_system=None), verbose=view != "compact"
    )
    return " ".join(stream.getvalue().replace("│", " ").split())


@pytest.mark.parametrize("view", _JUDGE_FAILURE_VIEWS)
@pytest.mark.parametrize("wording", ["LLM judge time budget exhausted", "LLM judge time budget exhausted before retry"])
def test_judge_time_budget_failure_says_how_to_extend_the_budget_and_rerun(wording: str, view: str) -> None:
    words = _judge_failure_words(f"Required accuracy judge raised TimeoutError: {wording}", view)

    failed = view in {"compact", "verbose"}
    summary = words[words.index(f"Tier 3 Evaluation: {'FAILED' if failed else 'INCOMPLETE'}") :]
    assert ("failure detail(s): --verbose or report.html" in summary) is (view == "compact")
    # The summary above already has a "Next steps" list, so the failed view names these steps by their subject.
    steps = summary.partition("Judge time budget" if failed else "Next steps")[2]
    assert [steps.count(step) for step in _JUDGE_BUDGET_STEPS] == [1, 1]
    assert words.count("Next steps") == (0 if failed else 1)


@pytest.mark.parametrize("view", _JUDGE_FAILURE_VIEWS)
@pytest.mark.parametrize("detail", ["LLM judge error: The read operation timed out", "time budget exhausted"])
def test_judge_failure_that_is_not_a_time_budget_gets_no_budget_step(detail: str, view: str) -> None:
    words = _judge_failure_words(detail, view)

    assert "Tier 3 Evaluation:" in words
    assert not any(text in words for text in ("SKILL_EVAL_LLM_JUDGE_BUDGET_SEC", "Judge time budget", "multiplier"))
    # The request-timeout step of the incomplete panel is unchanged; it needs the per-trial row.
    request_timeout_step = "Check the judge provider's availability and retry after resolving the request timeout."
    assert (request_timeout_step in words) is (view == "incomplete" and "timed out" in detail)


def test_judge_time_budget_steps_quote_the_default_budget_and_verifier_timeout(harbor_eval_template_loader) -> None:
    budget = harbor_eval_template_loader("harbor_template_next_steps_budget")._JUDGE_WALL_TIME_BUDGET_SEC

    assert f"(seconds per judge, default {budget:g})" in _JUDGE_BUDGET_STEPS[0]
    assert (
        f"For generated tasks, the starting verifier timeout is {DEFAULT_LLM_VERIFIER_TIMEOUT_SEC:g} seconds"
        in (_JUDGE_BUDGET_STEPS[1])
    )
    assert "three 300-second budgets plus 60 seconds need --timeout-multiplier 1.6" in _JUDGE_BUDGET_STEPS[1]
    assert "For native Harbor tasks, use the verifier timeout configured for the task" in _JUDGE_BUDGET_STEPS[1]
    assert (3 * 300 + 60) / DEFAULT_LLM_VERIFIER_TIMEOUT_SEC == 1.6


def test_html_insights_owns_full_next_steps_under_case_fixes(tmp_path: Path) -> None:
    run = _run(tmp_path, goal_accuracy=1.0)

    html = render_agent_eval_html_report(tmp_path, run, use_llm_judge=False).read_text(encoding="utf-8")

    insights = " ".join(
        html.split('id="tier3-page-suggestions"', 1)[1].split('id="tier3-page-provenance"', 1)[0].split()
    )
    assert insights.index("Nothing to fix in the available case evidence.") < insights.index("Next steps for the run:")
    assert (
        "<strong>each case ran once, so a single attempt decides every pass or fail mark</strong> [evaluation]:"
        in insights
    )
    assert "Check: With 5 or more skill cases the verdict keeps its direction. Evidence: case" in insights
    preview = html.split('id="tier3-next-steps-preview"', 1)[1].split('id="tier3-number-key"', 1)[0]
    assert 'href="#tier3-page-suggestions"' in preview
    assert "Next steps for the run:" not in preview
    assert "each case ran once, so a single attempt decides every pass or fail mark" not in preview


def test_markdown_report_renders_next_step_strength() -> None:
    agent = {
        "num_trials": 1,
        "num_trials_baseline": 1,
        "with_skill": {"goal_accuracy": 0.9},
        "without_skill": {"goal_accuracy": 0.4},
        "lift": {"overall": {"delta": 0.5}},
    }
    payload = build_agent_eval_payload("demo", {"opencode": agent}, use_llm_judge=False)
    payload["next_steps"] = [
        {
            "kind": "agent experiment",
            "target": "agent",
            "problem": "only opencode was evaluated",
            "evidence": "opencode +0 pp",
            "action": "Run the same cases with a second agent.",
            "check": "A second agent shows the same direction.",
            "strength": HYPOTHESIS,
        }
    ]

    markdown = MarkdownReporter(include_timestamp=False).render_all([_validation_result_from_payload(payload)])

    assert "### Next Steps" in markdown
    assert (
        "1. **only opencode was evaluated** [agent · hypothesis]: Run the same cases with a second agent." in markdown
    )
    assert "   - Check: A second agent shows the same direction." in markdown
    assert "   - Evidence: opencode +0 pp" in markdown


def test_markdown_report_uses_next_steps_from_saved_run_findings(tmp_path: Path) -> None:
    run = _run(tmp_path, goal_accuracy=1.0)
    render_agent_eval_html_report(tmp_path, run, use_llm_judge=False)

    result = agent_eval_result_from_directory(tmp_path, run, use_llm_judge=False)
    assert result is not None
    assert result.metadata["agent_eval"]["next_steps"]

    markdown = MarkdownReporter(include_timestamp=False).render_all([result])

    assert "### Next Steps" in markdown
    assert "each case ran once, so a single attempt decides every pass or fail mark" in markdown
    assert "Check: With 5 or more skill cases the verdict keeps its direction." in markdown
