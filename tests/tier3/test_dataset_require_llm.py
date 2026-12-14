# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``create-eval-dataset --require-llm`` fails instead of writing template cases."""

import json
import stat
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation import DatasetGenerationError, DatasetOptions, EvaluationService
from skillevaluator.provider_config import ProviderConfigurationError
from skillevaluator.tier3 import generate_dataset
from skillevaluator.tier3.dataset_utils import load_dataset_entries
from skillevaluator.tier3.eval_core.checks import resolve_should_trigger

_CASE = {
    "id": "sample-skill-001",
    "question": "Reconcile the March invoices.",
    "expected_skill": "sample-skill",
    "expected_script": None,
    "ground_truth": "Every March invoice is reconciled and each mismatch is listed.",
    "expected_behavior": ["The agent lists each mismatched invoice."],
}
_REPLY = json.dumps([_CASE])
_STANDARD = [generate_dataset._FINAL_RESPONSE_BEHAVIOR, generate_dataset.SECURITY_BEHAVIOR]
_TRAJECTORY = {"steps": [{"source": "agent", "message": "Reconciled 42 invoices; three mismatches were recorded."}]}
_TIMED_OUT = "LLM request timed out. Check provider availability and retry."
_INVALID = "LLM configuration or response was invalid. Check configuration and the model's structured-output support."
_ADDED_NOTHING = (
    "The reply added no new expectation to any case. "
    "A case whose expected outcome is authored or taken from the observed run needs a new assertion."
)
# An agent that only called a tool left no final message for a case to take its expected outcome from.
_NO_FINAL_MESSAGE = {"steps": [{"source": "agent", "tool_calls": [{"function_name": "bash", "arguments": {}}]}]}
# Each failure is the reply that causes it and the reason the run reports.
_FAILURES = {
    "provider-not-configured": (ProviderConfigurationError("no key"), "public LLM provider is not configured"),
    "provider-error": (TimeoutError("upstream response body"), _TIMED_OUT),
    "invalid-reply": ("Sorry, I cannot produce that.", _INVALID),
    "unusable-cases": (json.dumps([{**_CASE, "id": "another-case", "question": " "}]), _INVALID),
}
_ERROR = "Error: LLM dataset {} failed and --require-llm does not allow a template fallback: {}\n"
# Each run is its arguments, the number of authored cases it starts from, and the LLM step it reaches first.
_RUNS = {
    "generation": (["--grounding", "skill"], 0, "generation"),
    "forced-generation": (["--grounding", "skill", "--full", "--force"], 1, "generation"),
    "auto-trace": (["--refine"], 1, "refinement"),
    "explicit-trace": (["--grounding", "trace"], 1, "refinement"),
}
# Each wrapper sends the reply down a different parser path: the whole reply, one fenced block, several, or prose.
_WRAPPERS = {
    "bare": "CASES",
    "fenced": "```json\nCASES\n```",
    "two-fences": "```json\nCASES\n```\nAgain:\n```json\nCASES\n```",
    "prose": "Here are the cases: CASES Done.",
}


def _skill(tmp_path, monkeypatch, authored=0, trajectory=_TRAJECTORY):
    """Create a skill. ``authored`` cases come with a retained trace, so refining them needs no agent run."""
    skill = tmp_path / "sample-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: sample-skill\ndescription: Reconcile invoices\n---\n", encoding="utf-8")
    output = skill / "evals" / "evals.json"
    if authored:
        ids = [f"sample-skill-00{number + 1}" for number in range(authored)]
        cases = [{"id": case_id, "prompt": "Reconcile", "expected_output": "Authored answer"} for case_id in ids]
        output.parent.mkdir()
        output.write_text(json.dumps({"skill_name": "sample-skill", "evals": cases}), encoding="utf-8")
        output.chmod(0o640)
        run = tmp_path / "results" / skill.name / "20261112_120000"
        trial = run / "claude-code" / "with-skill" / "trials" / ids[0]
        trial.mkdir(parents=True)
        (trial / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
        (run / "run_config.json").write_text("{}", encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"run_id": run.name, "skill_name": skill.name}), encoding="utf-8")
        monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(tmp_path / "results"))
        monkeypatch.setattr(
            generate_dataset,
            "_run_agent_collect_trajectories",
            lambda *_args, **_kwargs: pytest.fail("a retained trace must not start an agent run"),
        )
    return skill, output


def _paths(skill, mtime=True):
    """Every path under the skill; a file maps to its bytes, permissions and, by default, modification time."""
    return {
        path.relative_to(skill).as_posix(): path.is_file()
        and (path.read_bytes(), stat.S_IMODE(path.stat().st_mode), mtime and path.stat().st_mtime_ns)
        for path in skill.rglob("*")
    }


def _llm(monkeypatch, *replies):
    """Fake the provider: each LLM call takes the next reply and raises it if it is an exception.

    A reply that is a function is called with the prompt and returns the reply text.
    """
    pending = list(replies)

    def provider():  # A configuration error is raised here, as it is when no provider is configured.
        if pending and isinstance(pending[0], ProviderConfigurationError):
            raise pending[0]
        return SimpleNamespace(provider="test", model="test-model")

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, *args, **_kwargs):
            reply = pending.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply(args[-1]) if callable(reply) else reply

    monkeypatch.setattr("skillevaluator.provider_config.resolve_llm_provider", provider)
    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)


def _echo(change=None):
    """A refinement reply that returns the cases the prompt gave it, after ``change`` has edited the first one."""

    def reply(prompt):
        given = prompt[prompt.index("Current eval cases:") + len("Current eval cases:") :]
        cases, _end = json.JSONDecoder().raw_decode(given.lstrip())
        if change:
            change(cases[0])
        return json.dumps(cases)

    return reply


def _run(skill, *args):
    return CliRunner().invoke(cli, ["create-eval-dataset", str(skill), *args])


@pytest.mark.parametrize("failure", list(_FAILURES)[:3])
@pytest.mark.parametrize("run", ["generation", "auto-trace"])
def test_without_the_flag_a_failed_llm_step_still_writes_a_template_fallback(tmp_path, monkeypatch, run, failure):
    args, authored, _step = _RUNS[run]
    skill, output = _skill(tmp_path, monkeypatch, authored)
    reply, reason = _FAILURES[failure]
    _llm(monkeypatch, reply)

    result = _run(skill, *args)

    assert result.exit_code == 0, result.output
    generation = json.loads(output.read_text(encoding="utf-8"))["generation"]
    assert (generation["mode"], generation["fallback_reason"]) == ("template_fallback", reason)


@pytest.mark.parametrize("failure", _FAILURES)
@pytest.mark.parametrize("run", _RUNS)
def test_require_llm_exits_1_with_the_fallback_reason_and_changes_nothing(tmp_path, monkeypatch, run, failure):
    args, authored, step = _RUNS[run]
    skill, _output = _skill(tmp_path, monkeypatch, authored)
    before = _paths(skill)
    reply, reason = _FAILURES[failure]
    _llm(monkeypatch, reply)

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format(step, reason) in result.output
    assert "upstream response body" not in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize("reply", [_REPLY, f"The cases:\n```jsonc\n{_REPLY}\n```\nDone."], ids=["bare", "fenced"])
@pytest.mark.parametrize("run", ["generation", "explicit-trace"])
def test_require_llm_writes_llm_cases_when_the_reply_is_usable(tmp_path, monkeypatch, run, reply):
    args, authored, _step = _RUNS[run]
    skill, output = _skill(tmp_path, monkeypatch, authored * 2)
    _llm(monkeypatch, reply)

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "llm"
    assert "fallback_reason" not in dataset["generation"]
    assert _CASE["expected_behavior"][0] in dataset["evals"][0]["assertions"]
    # A refinement reply that leaves a case out is still usable; that case is flagged, as it is without the flag.
    omitted = [case["review"]["reasons"] for case in dataset["evals"][1:]]
    assert omitted == [["refinement output did not return this case"]] * authored


@pytest.mark.parametrize(
    "reply",
    [
        {"id": _CASE["id"]},
        {**_CASE, "question": " "},
        {**_CASE, "expected_behavior": "The agent lists each mismatch."},
    ],
    ids=["id-only", "blank-question", "invalid-behaviors"],
)
@pytest.mark.parametrize("args", [["--grounding", "trace"], ["--refine"]], ids=["explicit-trace", "auto-trace"])
@pytest.mark.parametrize("wrapper", _WRAPPERS)
def test_require_llm_rejects_unusable_matching_cases(tmp_path, monkeypatch, reply, args, wrapper):
    skill, _output = _skill(tmp_path, monkeypatch, authored=1)
    before = _paths(skill)
    _llm(monkeypatch, _WRAPPERS[wrapper].replace("CASES", json.dumps([reply])))

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format("refinement", _INVALID) in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize(
    "returned",
    [
        {},
        {
            "expected_skill": None,
            "expected_script": "scripts/close.py",
            "acceptable_alternates": ["close-books"],
            "should_trigger": True,
        },
    ],
    ids=["omitted", "changed"],
)
@pytest.mark.parametrize("args", [["--grounding", "trace"], ["--refine"]], ids=["explicit-trace", "auto-trace"])
def test_require_llm_keeps_the_authored_prompt_and_routing_fields(tmp_path, monkeypatch, args, returned):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    routing = {
        "expected_skill": "sample-skill",
        "expected_script": "scripts/reconcile.py",
        "acceptable_skills": ["ledger"],
        "should_trigger": False,
    }
    authored = json.loads(output.read_text(encoding="utf-8"))
    authored["evals"][0].update(routing)
    output.write_text(json.dumps(authored), encoding="utf-8")
    # The reply rewrites the authored prompt, "Reconcile", and leaves out, changes or adds routing fields.
    refined = {key: value for key, value in _CASE.items() if key not in routing}
    _llm(monkeypatch, json.dumps([refined | returned]))

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    case = dataset["evals"][0]
    assert dataset["generation"]["mode"] == "llm"
    assert _CASE["expected_behavior"][0] in case["assertions"]  # The reply's refinement is still used.
    refined_fields = ("id", "expected_output", "assertions", "review")
    assert {key: case[key] for key in case if key not in refined_fields} == {"prompt": "Reconcile", **routing}


@pytest.mark.parametrize(
    "reply",
    [_CASE, {**_CASE, "should_trigger": True}, {**_CASE, "id": "sample-skill-002", "should_trigger": False}],
    ids=["refined", "relabelled", "left-out"],
)
def test_require_llm_trace_refinement_grades_a_should_trigger_case_as_before(tmp_path, monkeypatch, reply):
    skill, output = _skill(tmp_path, monkeypatch, authored=2)
    authored = json.loads(output.read_text(encoding="utf-8"))
    # A negative control that relies on the label: the loader gives it the default expected_skill.
    authored["evals"][0]["should_trigger"] = False
    output.write_text(json.dumps(authored), encoding="utf-8")
    before = [resolve_should_trigger(case) for case in load_dataset_entries(output)]
    # The reply refines the negative control, with or without a label of its own, or leaves it out and labels
    # the other case, which never had one.
    _llm(monkeypatch, json.dumps([reply]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 0, result.output
    assert before == [False, True]
    assert [resolve_should_trigger(case) for case in load_dataset_entries(output)] == before
    saved = json.loads(output.read_text(encoding="utf-8"))["evals"]
    assert [case.get("should_trigger", "absent") for case in saved] == [False, "absent"]


@pytest.mark.parametrize(
    "behaviors",
    [
        ["N/A"],
        ["  none  ", "null", "-"],
        [f" {step}\n" for step in _STANDARD],
        ["\u00a0N/A\u00a0"],
        ["\u200b"],
    ],
    ids=[
        "one-placeholder",
        "placeholders",
        "padded-standard-behaviors",
        "placeholder-in-no-break-spaces",
        "zero-width-space",
    ],
)
def test_require_llm_rejects_placeholder_only_assertions(tmp_path, monkeypatch, behaviors):
    skill, _output = _skill(tmp_path, monkeypatch, authored=1)
    before = _paths(skill)
    reply = {**_CASE, "ground_truth": None, "expected_behavior": behaviors}
    _llm(monkeypatch, json.dumps([reply]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize(
    ("proposed", "behaviors", "reason"),
    [
        ({"matched": True}, ["Report the account number."], None),
        ({"matched": True}, ["Report the total.", "N/A"], _ADDED_NOTHING),
        ({"matched": 1}, ["Report the account number."], _INVALID),
    ],
    ids=["echo-with-new-assertion", "echo-without-new-assertion", "changed-outcome"],
)
def test_require_llm_accepts_an_echoed_structured_outcome_with_a_new_assertion(
    tmp_path, monkeypatch, proposed, behaviors, reason
):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    dataset["evals"][0].update(expected_output={"matched": True}, assertions=["Report the total."])
    output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill)
    reply = {**_CASE, "ground_truth": proposed, "expected_behavior": behaviors, "should_trigger": False}
    _llm(monkeypatch, json.dumps([reply]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == (1 if reason else 0), result.output
    if reason:
        assert _ERROR.format("refinement", reason) in result.output
        assert _paths(skill) == before
    else:
        case = json.loads(output.read_text(encoding="utf-8"))["evals"][0]
        assert case["expected_output"] == {"matched": True}
        assert "Report the account number." in case["assertions"]
        assert "Report the total." in case["assertions"]
        assert "should_trigger" not in case


@pytest.mark.parametrize(
    ("proposed", "behaviors", "exit_code"),
    [
        ("Reconciled.", [], 1),
        (" Reconciled. ", [" Report the total. ", "N/A"], 1),
        ("No reconciliation needed.", [], 1),
        ("Reconciled.", ["Report the account number."], 0),
        ("No reconciliation needed.", ["Report the account number."], 0),
    ],
)
def test_require_llm_does_not_count_an_authored_text_outcome_as_refinement(
    tmp_path, monkeypatch, proposed, behaviors, exit_code
):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    dataset["evals"][0].update(expected_output="Reconciled.", assertions=["Report the total."])
    output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill)
    _llm(monkeypatch, json.dumps([{**_CASE, "ground_truth": proposed, "expected_behavior": behaviors}]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == exit_code, result.output
    if exit_code:
        assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
        assert _paths(skill) == before
    else:
        row = json.loads(output.read_text(encoding="utf-8"))["evals"][0]
        assert row["expected_output"] == "Reconciled."
        assert "Report the account number." in row["assertions"]
        assert "Report the total." in row["assertions"]


@pytest.mark.parametrize("authored_outcome", ["", " \n", None], ids=["empty", "whitespace", "null"])
@pytest.mark.parametrize(
    ("trajectory", "kept"),
    [(_TRAJECTORY, False), (_NO_FINAL_MESSAGE, True)],
    ids=["final-message", "no-final-message"],
)
@pytest.mark.parametrize("args", [["--grounding", "trace"], ["--refine"]], ids=["explicit-trace", "auto-trace"])
def test_require_llm_counts_a_reply_outcome_only_when_the_saved_case_keeps_it(
    tmp_path, monkeypatch, args, trajectory, kept, authored_outcome
):
    skill, output = _skill(tmp_path, monkeypatch, authored=1, trajectory=trajectory)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    dataset["evals"][0]["expected_output"] = authored_outcome
    output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill)
    # The reply's only refinement is an expected outcome. With none authored, the saved case takes the agent's
    # final message when the trajectory has one, and keeps the reply's outcome only when it has none.
    _llm(monkeypatch, json.dumps([{**_CASE, "ground_truth": "Reply outcome.", "expected_behavior": _STANDARD}]))

    result = _run(skill, *args, "--require-llm")

    if kept:
        assert result.exit_code == 0, result.output
        assert json.loads(output.read_text(encoding="utf-8"))["evals"][0]["expected_output"] == "Reply outcome."
    else:
        assert result.exit_code == 1
        assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
        assert _paths(skill) == before


@pytest.mark.parametrize("adds_assertion", [False, True], ids=["no-new-assertion", "new-assertion"])
def test_require_llm_does_not_count_a_discarded_auto_trace_outcome(tmp_path, monkeypatch, adds_assertion):
    skill, output = _skill(tmp_path, monkeypatch, authored=1, trajectory=_NO_FINAL_MESSAGE)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    dataset["evals"][0]["expected_output"] = ""
    output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill)
    assertion = "Report the amount of each invoice."
    behaviors = [*_STANDARD, assertion] if adds_assertion else _STANDARD
    _llm(
        monkeypatch,
        json.dumps([{**_CASE, "ground_truth": "The agent read SKILL.md.", "expected_behavior": behaviors}]),
    )

    result = _run(skill, "--refine", "--require-llm")

    if adds_assertion:
        assert result.exit_code == 0, result.output
        case = json.loads(output.read_text(encoding="utf-8"))["evals"][0]
        assert case["expected_output"] == ""
        assert assertion in case["assertions"]
        assert any("expected output describes skill use" in reason for reason in case["review"]["reasons"])
    else:
        assert result.exit_code == 1
        assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
        assert _paths(skill) == before


_NEW_STEP = "The agent reports the reconciled total."
_NEW_OUTCOME = "The ledger total matches the bank statement."
# Each starter is the arguments that make the run generate its cases, and the replies its generation step takes.
_STARTERS = {
    "template": ([], []),
    "template-refine": (["--refine"], []),
    "template-full": (["--full"], []),
    "llm-generated": (["--grounding", "skill", "--refine"], [_REPLY]),
    "llm-generated-trace": (["--grounding", "trace"], [_REPLY]),
}
# Each change is what the reply does to the first starter case it is given, and whether that refines the case.
_STARTER_CHANGES = {
    "unchanged": (None, False),
    "reworded-prompt": (lambda case: case.update(question="Reconcile every invoice."), False),
    "fewer-assertions": (lambda case: case.update(expected_behavior=case["expected_behavior"][:1]), False),
    "padded-outcome": (lambda case: case.update(ground_truth=f" {case['ground_truth']}\n"), False),
    "new-assertion": (lambda case: case["expected_behavior"].append(_NEW_STEP), True),
    "new-outcome": (lambda case: case.update(ground_truth=_NEW_OUTCOME), True),
}


@pytest.mark.parametrize("change", _STARTER_CHANGES)
@pytest.mark.parametrize("starter", _STARTERS)
def test_require_llm_does_not_count_a_generated_starter_case_returned_unchanged(tmp_path, monkeypatch, starter, change):
    skill, output = _skill(tmp_path, monkeypatch, authored=1, trajectory=_NO_FINAL_MESSAGE)
    output.unlink()  # Only SKILL.md and the retained trace are left, so the run generates its starter cases.
    output.parent.rmdir()
    before = _paths(skill)
    args, generation_replies = _STARTERS[starter]
    edit, refined = _STARTER_CHANGES[change]
    _llm(monkeypatch, *generation_replies, _echo(edit))

    result = _run(skill, *args, "--require-llm")

    if not refined:
        assert result.exit_code == 1
        assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
        assert _paths(skill) == before
        return
    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    first, *others = dataset["evals"]
    assert dataset["generation"]["mode"] == "llm"
    assert _NEW_STEP in first["assertions"] or first["expected_output"] == _NEW_OUTCOME
    assert "review" not in first
    # The other starter cases came back unchanged, so each gets the template update and a review flag.
    assert len(others) == (2 if starter == "template-full" else 0)
    for case in others:
        assert case["review"]["status"] == "needs_review"
        assert "refinement output did not return this case" in case["review"]["reasons"]


@pytest.mark.parametrize("change", ["unchanged", "new-outcome"])
def test_require_llm_does_not_count_a_starter_outcome_that_the_final_message_replaces(tmp_path, monkeypatch, change):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)  # The retained trace ends with an agent message.
    output.unlink()
    output.parent.rmdir()
    before = _paths(skill)
    _llm(monkeypatch, _echo(_STARTER_CHANGES[change][0]))

    result = _run(skill, "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize(
    "outcome",
    ["N/A", "None", " null\n", "-", "\u00a0", "\u00a0N/A\u00a0", "\u2003\u200b\t"],
    ids=["n-a", "none", "padded-null", "dash", "no-break-space", "n-a-in-no-break-spaces", "invisible"],
)
@pytest.mark.parametrize("behaviors", [_STANDARD, [_NEW_STEP]], ids=["no-new-assertion", "new-assertion"])
@pytest.mark.parametrize("args", [["--grounding", "trace"], ["--refine"]], ids=["explicit-trace", "auto-trace"])
def test_require_llm_neither_counts_nor_saves_a_placeholder_outcome(tmp_path, monkeypatch, args, behaviors, outcome):
    skill, output = _skill(tmp_path, monkeypatch, authored=1, trajectory=_NO_FINAL_MESSAGE)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    dataset["evals"][0]["expected_output"] = ""  # Nothing authored and no final message: the reply's outcome is kept.
    output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill)
    _llm(monkeypatch, json.dumps([{**_CASE, "ground_truth": outcome, "expected_behavior": behaviors}]))

    result = _run(skill, *args, "--require-llm")

    if behaviors is _STANDARD:
        assert result.exit_code == 1
        assert _ERROR.format("refinement", _ADDED_NOTHING) in result.output
        assert _paths(skill) == before
    else:
        assert result.exit_code == 0, result.output
        case = json.loads(output.read_text(encoding="utf-8"))["evals"][0]
        assert (case["expected_output"], case["assertions"]) == ("", [_NEW_STEP, *_STANDARD])


@pytest.mark.parametrize(
    "unrefined",
    [{"ground_truth": "N/A"}, {"ground_truth": "Authored answer", "expected_behavior": _STANDARD}],
    ids=["placeholder-outcome", "unchanged"],
)
def test_require_llm_flags_an_unrefined_case_beside_a_refined_one(tmp_path, monkeypatch, unrefined):
    skill, output = _skill(tmp_path, monkeypatch, authored=2, trajectory=_NO_FINAL_MESSAGE)
    dataset = json.loads(output.read_text(encoding="utf-8"))
    if unrefined["ground_truth"] == "N/A":
        dataset["evals"][0]["expected_output"] = ""
    output.write_text(json.dumps(dataset), encoding="utf-8")
    authored = dataset["evals"][0]
    first, second = ({"id": case["id"], "question": "Reconcile"} for case in dataset["evals"])
    _llm(monkeypatch, json.dumps([first | unrefined, second | {"expected_behavior": [_NEW_STEP]}]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 0, result.output
    saved = json.loads(output.read_text(encoding="utf-8"))["evals"]
    # The refined case is saved; the other keeps what was authored, as a case the reply left out does.
    assert saved[1]["assertions"] == [_NEW_STEP, *_STANDARD]
    assert "review" not in saved[1]
    review = {"status": "needs_review", "reasons": ["refinement output did not return this case"]}
    assert saved[0] == {**authored, "expected_skill": "sample-skill", "review": review}


def test_require_llm_reports_a_repeated_case_as_an_invalid_reply(tmp_path, monkeypatch):
    skill, _output = _skill(tmp_path, monkeypatch, authored=2)
    before = _paths(skill)
    # The first case adds nothing, and the second, which does, is dropped because the reply returns it twice.
    good = {**_CASE, "id": "sample-skill-002"}
    _llm(monkeypatch, json.dumps([{**_CASE, "expected_behavior": _STANDARD}, good, good]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format("refinement", _INVALID) in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize(
    "steps",
    [
        [{"source": "user", "message": "Reconcile the March invoices."}],
        [{"source": "user", "message": "Reconcile."}, {"source": "tool", "observation": {"results": []}}],
        [{"source": "agent", "message": "", "tool_calls": []}],
    ],
    ids=["user-turn-only", "tool-result-only", "empty-agent-step"],
)
def test_require_llm_refines_a_readable_trajectory_with_no_agent_action_as_without_the_flag(
    tmp_path, monkeypatch, steps
):
    saved = []
    for flag in ([], ["--require-llm"]):
        run_path = tmp_path / ("strict" if flag else "default")
        run_path.mkdir()
        skill, output = _skill(run_path, monkeypatch, authored=1, trajectory={"steps": steps})
        _llm(monkeypatch, _REPLY)

        result = _run(skill, "--grounding", "trace", *flag)

        assert result.exit_code == 0, result.output
        dataset = json.loads(output.read_text(encoding="utf-8"))
        saved.append({**dataset, "generation": {**dataset["generation"], "generated_at": None}})
    default, strict = saved
    assert strict["generation"]["mode"] == "llm"
    assert _CASE["expected_behavior"][0] in strict["evals"][0]["assertions"]
    # The flag changes only what it documents: the authored prompt is kept.
    assert (default["evals"][0].pop("prompt"), strict["evals"][0].pop("prompt")) == (_CASE["question"], "Reconcile")
    assert default["evals"][0].pop("expected_script") is None  # Routing the reply added is not saved with the flag.
    assert strict == default


def test_require_llm_saves_refined_assertions_as_a_later_load_reads_them(tmp_path, monkeypatch):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    refined = _CASE["expected_behavior"][0]
    _llm(monkeypatch, json.dumps([{**_CASE, "expected_behavior": ["N/A", f"  {refined} ", f" {_STANDARD[1]} "]}]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text(encoding="utf-8"))["evals"][0]["assertions"] == [refined, *_STANDARD]


@pytest.mark.parametrize(
    "unusable",
    [{"id": "sample-skill-002"}, {"id": "sample-skill-002", "question": "Reconcile", "expected_behavior": ["N/A"]}],
    ids=["id-only", "placeholder-only"],
)
@pytest.mark.parametrize("legacy", [False, True], ids=["agentskills", "legacy"])
def test_require_llm_keeps_authored_prompt_for_an_unusable_row_in_a_partial_reply(
    tmp_path, monkeypatch, legacy, unusable
):
    skill, output = _skill(tmp_path, monkeypatch, authored=2)
    if legacy:
        authored = json.loads(output.read_text(encoding="utf-8"))["evals"]
        cases = [
            {"id": case["id"], "question": case["prompt"], "ground_truth": case["expected_output"]} for case in authored
        ]
        output.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    _llm(monkeypatch, json.dumps([_CASE, unusable]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "llm"
    assert _CASE["expected_behavior"][0] in dataset["evals"][0]["assertions"]  # The refined row is still used.
    assert dataset["evals"][1]["prompt"] == "Reconcile"
    assert "assertions" not in dataset["evals"][1]
    assert dataset["evals"][1]["review"] == {
        "status": "needs_review",
        "reasons": ["refinement output did not return this case"],
    }


def test_non_strict_refinement_retains_fallback_for_malformed_reply(tmp_path, monkeypatch):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    _llm(monkeypatch, json.dumps([_CASE, {"id": "unknown-case", "expected_behavior": [{}]}]))

    result = _run(skill, "--refine")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "template_fallback"


@pytest.mark.parametrize("authored", [0, 1], ids=["new-dataset", "existing-dataset"])
@pytest.mark.parametrize("valid_trajectory", [True, False], ids=["invalid-llm-reply", "invalid-collected-trace"])
@pytest.mark.parametrize(
    "args", [["--grounding", "skill", "--refine"], ["--grounding", "trace"]], ids=["refine", "trace"]
)
def test_require_llm_refinement_failure_after_collection_restores_the_dataset(
    tmp_path, monkeypatch, authored, valid_trajectory, args
):
    skill, output = _skill(tmp_path, monkeypatch, authored)
    monkeypatch.undo()  # No retained trace here: this run collects one.
    # Explicit trace grounding loads the authored routing before writing the temporary Harbor dataset.
    if authored and "trace" in args:
        dataset = json.loads(output.read_text(encoding="utf-8"))
        dataset["evals"][0]["should_trigger"] = False
        output.write_text(json.dumps(dataset), encoding="utf-8")
    before = _paths(skill, mtime=False).get("evals/evals.json")
    trajectory = _TRAJECTORY if valid_trajectory else {"steps": ["not a trajectory step"]}
    discoveries = iter([({}, {}), ({_CASE["id"]: trajectory}, {})])
    monkeypatch.setattr(generate_dataset, "_discover_trajectories", lambda *_args, **_kwargs: next(discoveries))
    monkeypatch.setattr("skillevaluator.utils.tool_runner.resolve_tool_path", lambda *_args: "/usr/bin/harbor")
    monkeypatch.setattr("shutil.which", lambda *_args, **_kwargs: "/usr/bin/docker")
    staged: list[bytes] = []
    monkeypatch.setattr(
        "skillevaluator.tier3.harbor.runner.run_harbor_eval",
        lambda **_kwargs: staged.append(output.read_bytes()) or {"agents": {}},
    )
    # Trace grounding refines an existing dataset's cases as authored; every other run generates its cases first.
    generated = not authored or "--refine" in args
    _llm(monkeypatch, *([_REPLY] if generated else []), "Sorry, I cannot produce that.")

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 1
    if valid_trajectory:
        assert _ERROR.format("refinement", _INVALID) in result.output
    else:
        assert "Cannot refine case sample-skill-001: its trajectory steps cannot be read." in result.output
    assert staged[0] != (before and before[0])  # Collection replaced the dataset before refinement failed.
    if authored and "trace" in args:
        assert json.loads(staged[0])["evals"][0]["should_trigger"] is False
    assert _paths(skill, mtime=False).get("evals/evals.json") == before


def test_require_llm_with_no_llm_is_a_usage_error(tmp_path, monkeypatch):
    skill, _output = _skill(tmp_path, monkeypatch)
    conflict = "--require-llm and --no-llm are mutually exclusive"

    result = _run(skill, "--grounding", "skill", "--require-llm", "--no-llm")

    assert result.exit_code == 2
    assert f"Error: {conflict}" in result.output
    options = DatasetOptions(skill_path=skill, grounding="skill", no_llm=True, require_llm=True)
    with pytest.raises(DatasetGenerationError, match=conflict):
        EvaluationService().create_dataset(options)
    assert list(_paths(skill)) == ["SKILL.md"]
