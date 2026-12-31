# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from skillevaluator.evaluation.tier3_findings import failure_reason
from skillevaluator.tier3.eval_core import checks as shared_checks
from skillevaluator.tier3.eval_core.declarative_checks import (
    combine_behavior_check,
    evaluate_declarative_checks,
    mark_no_skill_script_checks,
    validate_declarative_checks,
)
from skillevaluator.tier3.harbor.adapter import _copy_verifier
from skillevaluator.tier3.harbor.report import _collect_fail_reasons, _collect_pass_reasons

_FIXED_DURATION_PATTERN_WORKER = """
import sys

# The parent writes the request before reading status messages.
sys.stdin.read()
print('["ready"]', flush=True)
print('["match", null, 0.2]', flush=True)
"""


def _evaluate(check, *, calls=None, response="", roots=None):
    return evaluate_declarative_checks(
        [check],
        tool_calls=calls or [],
        final_response=response,
        workspace_roots=roots or [],
    )[0]


def _call(command, *, observation="", is_error=None):
    call = {"action": "Bash", "action_input": {"command": command}, "observation": observation}
    if is_error is not None:
        call["is_error"] = is_error
    return call


def test_script_invoked_checks_command_trajectory_only():
    check = {"type": "script_invoked", "script": "scripts/x.py"}

    assert _evaluate(check, calls=[_call("python scripts/x.py")])["passed"] is True
    assert (
        _evaluate(
            check,
            calls=[{"action": "exec_command", "action_input": {"command": "python scripts/x.py"}}],
        )["passed"]
        is True
    )
    assert _evaluate(check, calls=[_call("cat scripts/x.py")])["passed"] is False


def test_command_succeeded_requires_invocation_and_recorded_success():
    check = {"type": "command_succeeded", "script": "scripts/x.py"}

    assert _evaluate(check, calls=[_call("python scripts/x.py", observation="Exit code: 0")])["passed"] is True
    failed = _evaluate(check, calls=[_call("python scripts/x.py", observation="Exit code: 2")])
    assert failed["passed"] is False
    assert failed["reason"] == "Expected scripts/x.py to exit successfully; it was invoked but exited 2"
    assert _evaluate(check, calls=[_call("python scripts/x.py")])["passed"] is None
    assert _evaluate(check, calls=[_call("python other.py", observation="Exit code: 0")])["passed"] is False


def test_command_succeeded_uses_anchored_shared_exit_status():
    check = {"type": "command_succeeded", "script": "scripts/x.py"}

    failed = _evaluate(check, calls=[_call("python scripts/x.py", observation="Process exited with code 2")])
    passed = _evaluate(check, calls=[_call("python scripts/x.py", observation="Process exited with code 0")])
    claude_success = _evaluate(
        check,
        calls=[
            _call(
                "python scripts/x.py",
                observation="pytest exit code: 1 (1 failed)",
                is_error=False,
            )
        ],
    )

    assert failed["passed"] is False
    assert passed["passed"] is True
    assert claude_success["passed"] is True


@pytest.mark.parametrize(
    ("command", "observation"),
    [
        ("python scripts/x.py | tail -20", "Process exited with code 0"),
        ("test -f scripts/x.py || python scripts/x.py", "Exit code: 0"),
        ("true || python scripts/x.py", "Exit code: 0"),
        ("! python scripts/x.py && true", "Exit code: 0"),
        ("python scripts/x.py || true", "Process exited with code 0"),
        ("python scripts/x.py; echo done", "Process exited with code 0"),
        ("bash -c 'python scripts/x.py; echo done'", "Process exited with code 0"),
        ("python scripts/x.py && pytest -q", "Process exited with code 1"),
        ("cd /workspace && ! python scripts/x.py bad.json", "Exit code: 1"),
        ('python3 scripts/x.py ; echo "failed ; python3 scripts/x.py"', "Exit code: 0"),
        ('python3 scripts/x.py ; python3 "2>" /dev/null scripts/x.py', "Exit code: 0"),
        ('python3 scripts/x.py ; "if" python3 scripts/x.py', "Exit code: 0"),
        ('python3 scripts/x.py ; python3 "" scripts/x.py', "Exit code: 0"),
    ],
)
def test_command_succeeded_does_not_attribute_ambiguous_shell_status(command, observation):
    result = _evaluate(
        {"type": "command_succeeded", "script": "scripts/x.py"},
        calls=[_call(command, observation=observation)],
    )

    assert result["passed"] is None
    assert "could not be attributed" in result["reason"]


@pytest.mark.parametrize(
    "command",
    [
        "python scripts/x.py && pytest -q",
        "python scripts/x.py || python scripts/x.py",
        "python scripts/x.py && ! python scripts/x.py bad.json",
        'cd /workspace && python3 scripts/x.py --msg "it\'s ok"',
        'cd /workspace && FOO="a b" python3 2>/dev/null scripts/x.py',
        "cd /workspace && python3 < /dev/null scripts/x.py 2>&1",
    ],
)
def test_zero_exit_proves_script_success(command):
    result = _evaluate(
        {"type": "command_succeeded", "script": "scripts/x.py"},
        calls=[_call(command, observation="Process exited with code 0")],
    )

    assert result["passed"] is True


def test_zero_exit_attributes_quoted_script_path_with_spaces():
    result = _evaluate(
        {"type": "command_succeeded", "script": "my scripts/calc.py"},
        calls=[_call('cd /workspace && python3 "my scripts/calc.py"', observation="Exit code: 0")],
    )

    assert result["passed"] is True


@pytest.mark.parametrize(
    ("script", "command"),
    [
        ("scripts/x.py", "cd scripts && ./x.py"),
        ("scripts/x.py", "cd /workspace/skills/demo/scripts && python ./x.py"),
        ("scripts/x.py", "python scripts/./x.py"),
        ("scripts/x.py", "python ./scripts//x.py"),
        ("./scripts/x.py", "python scripts/x.py"),
    ],
)
def test_dot_segments_and_repeated_slashes_name_the_same_script(harbor_eval_template, script, command):
    calls = [_call(command, observation="Exit code: 0")]

    assert _evaluate({"type": "script_invoked", "script": script}, calls=calls)["passed"] is True
    for check_script_execution in (shared_checks.check_script_execution, harbor_eval_template.check_script_execution):
        assert check_script_execution(calls, script)["score"] == 1.0
    for other in (command.replace("x.py", "y.py"), command.replace("x.py", "x.pyc"), "python notscripts/./x.py"):
        assert _evaluate({"type": "script_invoked", "script": script}, calls=[_call(other)])["passed"] is False


def test_file_exists_uses_workspace_not_response_mentions(tmp_path: Path):
    check = {"type": "file_exists", "path": "out/report.md"}
    output = tmp_path / "out" / "report.md"
    output.parent.mkdir()
    output.write_text("done", encoding="utf-8")

    assert _evaluate(check, roots=[tmp_path])["passed"] is True
    output.unlink()
    mentioned = _evaluate(check, response="Created out/report.md", roots=[tmp_path])
    assert mentioned["passed"] is False
    assert _evaluate(check, roots=[tmp_path / "unavailable"])["passed"] is None


def test_final_response_checks_match_contains_and_regex():
    assert _evaluate({"type": "output_contains", "text": "Report ready"}, response="Report ready.")["passed"] is True
    assert _evaluate({"type": "output_contains", "text": "Report ready"}, response="Still working")["passed"] is False
    assert _evaluate({"type": "output_matches", "pattern": r"Report \d+"}, response="Report 17")["passed"] is True
    assert _evaluate({"type": "output_matches", "pattern": r"Report \d+"}, response="No report")["passed"] is False


@pytest.mark.parametrize(
    ("pattern", "response", "expected"),
    [
        (r"^\w+$", "e\u0301", False),
        (r"^\w+$", "a\u200d", False),
        (r"^\s$", "\x1c", True),
        (r"^(a)\1$", "aa", True),
        (r"^(a)\1$", "ab", False),
        (r"(?<=a)b", "ab", True),
        (r"(?i:ready)", "READY", True),
        (r"^ready$", "ready\n", True),
    ],
)
def test_output_patterns_keep_python_regex_semantics(pattern, response, expected):
    result = _evaluate({"type": "output_matches", "pattern": pattern}, response=response)
    assert result["passed"] is expected


def test_backtracking_pattern_has_a_shared_deadline_and_other_checks_continue():
    script = """
import json
from skillevaluator.tier3.eval_core import declarative_checks as checks
checks._PATTERN_TIMEOUT_SECONDS = 0.05
checks._PATTERN_BUDGET_SECONDS = 0.05
results = checks.evaluate_declarative_checks(
    [
        {"type": "output_matches", "pattern": "^(a|aa)+$"},
        {"type": "output_matches", "pattern": "a"},
        {"type": "output_contains", "text": "!"},
    ],
    tool_calls=[], final_response="a" * 100 + "!", workspace_roots=[],
)
print(json.dumps(results))
"""
    # The outer bound also prevents an unfixed implementation from hanging the suite.
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=60)
    timed_out, exhausted, literal = json.loads(completed.stdout)
    assert timed_out["passed"] is False
    assert "timed out" in timed_out["reason"]
    assert exhausted["passed"] is False
    assert "budget was exhausted" in exhausted["reason"]
    assert literal["passed"] is True
    combined = combine_behavior_check({"score": 1.0, "status": "accepted"}, [timed_out], 2)
    assert combined["score"] == 0.6667
    assert combined["declarative_checks"]["checked_count"] == 1
    assert combined["declarative_checks"]["not_checked_count"] == 0
    assert combine_behavior_check({"score": None}, [timed_out, exhausted, literal], 0)["score"] == 0.3333


def test_configured_pattern_deadline_controls_a_ready_worker(monkeypatch):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        declarative_checks._PATTERN_WORKER.replace(
            "started = monotonic()", "started = monotonic()\nimport time\ntime.sleep(0.4)"
        ),
    )
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC", "2")
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", "0.1")
    limited = _evaluate({"type": "output_matches", "pattern": "ready"}, response="ready")
    assert limited["passed"] is False
    assert "timed out" in limited["reason"]

    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", "1.5")
    assert _evaluate({"type": "output_matches", "pattern": "ready"}, response="ready")["passed"] is True


@pytest.mark.parametrize(("budget", "expected"), [("0.1", [False, False]), ("1.0", [True, True])])
def test_configured_shared_budget_keeps_exhausted_checks_in_the_score(monkeypatch, budget, expected):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", "1")
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC", budget)
    monkeypatch.setattr(declarative_checks, "_PATTERN_WORKER", _FIXED_DURATION_PATTERN_WORKER)
    results = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": "ready"}] * 2,
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )
    assert [result["passed"] for result in results] == expected
    combined = combine_behavior_check({"score": None}, results, 0)
    assert combined["declarative_checks"]["checked_count"] == 2
    assert combined["score"] == float(all(expected))


@pytest.mark.parametrize("configured", ["", "zero", "0", "-1", "nan", "inf", "-inf"])
def test_invalid_pattern_limits_use_finite_defaults(monkeypatch, configured):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", configured)
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC", configured)
    monkeypatch.setattr(declarative_checks, "_PATTERN_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(declarative_checks, "_PATTERN_BUDGET_SECONDS", 0.5)
    monkeypatch.setattr(declarative_checks, "_PATTERN_WORKER", _FIXED_DURATION_PATTERN_WORKER)
    results = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": "ready"}] * 2,
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )
    assert [result["passed"] for result in results] == [True, True]


def test_large_finite_pattern_limits_do_not_overflow_waits(monkeypatch):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", "1e300")
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC", "1e300")
    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        declarative_checks._PATTERN_WORKER.replace(
            "started = monotonic()", "started = monotonic()\nimport time\ntime.sleep(0.1)"
        ),
    )
    assert _evaluate({"type": "output_matches", "pattern": "ready"}, response="ready")["passed"] is True


def test_deep_pattern_compilation_is_not_checked_instead_of_aborting_evaluation():
    result = _evaluate({"type": "output_matches", "pattern": "(" * 2000}, response="ready")
    assert result["passed"] is None
    assert "not a valid regular expression" in result["reason"]


def test_worker_startup_does_not_consume_pattern_deadlines_or_shared_budget(monkeypatch):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setattr(declarative_checks, "_PATTERN_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(declarative_checks, "_PATTERN_BUDGET_SECONDS", 0.5)
    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        "import time\ntime.sleep(0.75)\n" + declarative_checks._PATTERN_WORKER,
    )
    results = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": r"ready\b"}] * 2,
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )

    assert [result["passed"] for result in results] == [True, True]


@pytest.mark.parametrize("pattern", ["[é-a]", "[\ud800-a]"])
def test_pattern_errors_use_ascii_protocol_and_later_checks_continue(monkeypatch, pattern):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        'import sys\nsys.stdout.reconfigure(encoding="ascii", errors="strict")\n' + declarative_checks._PATTERN_WORKER,
    )
    invalid, literal = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": pattern}, {"type": "output_contains", "text": "ready"}],
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )

    assert invalid["passed"] is None
    assert "not a valid regular expression" in invalid["reason"]
    assert "bad character range" in invalid["reason"]
    assert literal["passed"] is True


@pytest.mark.parametrize("executable", [None, ""])
def test_missing_python_executable_leaves_patterns_unscored(monkeypatch, executable):
    monkeypatch.setattr(sys, "executable", executable)
    unavailable, literal = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": "ready"}, {"type": "output_contains", "text": "ready"}],
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )

    assert unavailable["passed"] is None
    assert "worker could not be started" in unavailable["reason"]
    assert literal["passed"] is True


def test_remaining_shared_budget_is_reported_as_exhausted(monkeypatch):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setattr(declarative_checks, "_PATTERN_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(declarative_checks, "_PATTERN_BUDGET_SECONDS", 0.05)
    result = _evaluate({"type": "output_matches", "pattern": "^(a|aa)+$"}, response="a" * 100 + "!")

    assert result["passed"] is False
    assert "budget was exhausted" in result["reason"]


@pytest.mark.parametrize("ready", [False, True])
def test_unresponsive_pattern_workers_are_reaped_and_later_checks_continue(monkeypatch, ready):
    from skillevaluator.tier3.eval_core import declarative_checks

    workers = []
    popen = subprocess.Popen

    def track_worker(*args, **kwargs):
        worker = popen(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(subprocess, "Popen", track_worker)
    monkeypatch.setattr(declarative_checks, "_PATTERN_STARTUP_TIMEOUT_SECONDS", 2.0 if ready else 0.05)
    monkeypatch.setattr(declarative_checks, "_PATTERN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        "print('[\"ready\"]', flush=True)\nimport time\ntime.sleep(60)" if ready else "import time\ntime.sleep(60)",
    )
    unavailable, literal = evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": "ready"}, {"type": "output_contains", "text": "ready"}],
        tool_calls=[],
        final_response="ready",
        workspace_roots=[],
    )

    assert unavailable["passed"] is (False if ready else None)
    assert ("timed out" if ready else "did not become ready") in unavailable["reason"]
    assert literal["passed"] is True
    assert len(workers) == 1
    assert workers[0].returncode is not None


@pytest.mark.parametrize("output", ['["match", null]', '["match", null, true]', '["match", null, "0.1"]'])
def test_invalid_worker_protocol_cannot_become_a_match(monkeypatch, output):
    from skillevaluator.tier3.eval_core import declarative_checks

    monkeypatch.setattr(
        declarative_checks,
        "_PATTERN_WORKER",
        f"print('[\"ready\"]', flush=True)\nprint({output!r}, flush=True)",
    )

    result = _evaluate({"type": "output_matches", "pattern": "ready"}, response="ready")

    assert result["passed"] is None
    assert "invalid result" in result["reason"]


def test_pattern_worker_failure_cannot_become_a_match(monkeypatch):
    from skillevaluator.tier3.eval_core import declarative_checks

    def unavailable_worker(*args, **kwargs):
        raise OSError("worker unavailable")

    monkeypatch.setattr(declarative_checks.subprocess, "Popen", unavailable_worker)
    result = _evaluate({"type": "output_matches", "pattern": "ready"}, response="ready")
    assert result["passed"] is None
    assert "worker could not be started" in result["reason"]


def test_runtime_invalid_regex_and_unknown_check_are_not_checked():
    invalid_regex = _evaluate({"type": "output_matches", "pattern": "["}, response="ready")
    unknown = _evaluate({"type": "made_up", "value": "x"})
    malformed_type = _evaluate({"type": []})

    assert invalid_regex["passed"] is None
    assert "not a valid regular expression" in invalid_regex["reason"]
    assert unknown["passed"] is None
    assert "Unknown check type" in unknown["reason"]
    assert malformed_type["passed"] is None
    assert "Unknown check type" in malformed_type["reason"]


def test_skill_script_checks_are_not_applicable_without_the_skill():
    checks = [{"type": "script_invoked", "script": "scripts/x.py"}]
    results = [{"type": "script_invoked", "passed": False, "reason": "not invoked"}]

    marked = mark_no_skill_script_checks(
        checks,
        results,
        has_skill=False,
        skill_metrics_on=False,
        evaluated_skill="demo",
    )

    assert marked[0]["passed"] is None
    assert marked[0]["reason"] == "skill script; not applicable without the skill"


def test_not_checked_items_are_excluded_and_coverage_is_reported():
    result = combine_behavior_check(
        {"score": 0.5, "status": "accepted", "results": [{"step": 1, "passed": True}]},
        [{"type": "command_succeeded", "passed": None, "reason": "status unavailable"}],
        judged_count=2,
    )

    assert result["score"] == 0.5
    assert result["declarative_checks"]["summary"] == "Checked directly: 0, judged: 2, not checked: 1"


def test_mixed_judged_and_direct_results_are_averaged():
    result = combine_behavior_check(
        {
            "score": 0.5,
            "status": "accepted",
            "results": [{"step": 1, "passed": True}, {"step": 2, "passed": False}],
        },
        [
            {"type": "output_contains", "passed": True, "reason": "found"},
            {"type": "output_matches", "passed": False, "reason": "missing"},
        ],
        judged_count=2,
    )

    assert result["score"] == 0.5
    assert result["declarative_checks"]["summary"] == "Checked directly: 2, judged: 2, not checked: 0"
    assert result["results"][-1]["reason"] == "missing"


def test_checks_only_compute_behavior_score_without_a_judge_result():
    result = combine_behavior_check(
        {"score": None, "status": "not_applicable", "reason": "N/A", "results": []},
        [{"type": "output_contains", "passed": True, "reason": "found"}],
        judged_count=0,
    )

    assert result["score"] == 1.0
    assert result["status"] == "accepted"
    assert result["reason"] == "Checked directly: 1, judged: 0, not checked: 0"


def test_not_applicable_judge_reason_is_dropped_when_checks_are_scored():
    result = combine_behavior_check(
        {"score": None, "status": "not_applicable", "reason": "No expected behaviors", "results": []},
        [{"type": "output_contains", "passed": True, "reason": "found"}],
        judged_count=0,
    )

    assert result["reason"] == "Checked directly: 1, judged: 0, not checked: 0"


def test_behavior_coverage_and_failure_reasons_reach_report_details():
    detail = {
        "reason": "Checked directly: 1, judged: 0, not checked: 0",
        "results": [{"type": "output_contains", "passed": False, "reason": "Expected final response text"}],
        "declarative_checks": {
            "summary": "Checked directly: 1, judged: 0, not checked: 0",
        },
    }
    trials = [{"detail": detail}]

    assert "Checked directly: 1, judged: 0, not checked: 0" in _collect_fail_reasons("behavior_check", trials)
    assert "Expected final response text" in _collect_fail_reasons("behavior_check", trials)
    assert "Checked directly: 1, judged: 0, not checked: 0" in _collect_pass_reasons("behavior_check", trials)
    assert "Checked directly: 1, judged: 0, not checked: 0" in failure_reason(detail)


def test_pass_reasons_count_only_judged_behavior_results():
    detail = {
        "reason": "Checked directly: 1, judged: 1, not checked: 0",
        "results": [
            {"type": "output_contains", "passed": True, "reason": "found"},
            {"step": 1, "passed": False, "reason": "not observed"},
        ],
    }

    reasons = _collect_pass_reasons("behavior_check", [{"detail": detail}])

    assert "0/1 expected behaviors observed" in reasons
    assert not any("expected behaviors observed" in reason and "0/1" not in reason for reason in reasons)


def test_unknown_check_type_lists_supported_types():
    errors = validate_declarative_checks([{"type": "made_up", "value": "x"}])

    assert len(errors) == 1
    assert "made_up" in errors[0]
    assert "script_invoked" in errors[0]
    assert "output_contains" in errors[0]


def test_dataset_validation_rejects_unknown_check_type(tmp_path):
    import json

    from skillevaluator.tier3.evals_spec import validate_skillevaluators

    skill = tmp_path / "skill"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (evals / "evals.json").write_text(
        json.dumps(
            {
                "skill_name": "skill",
                "evals": [
                    {
                        "id": "case-1",
                        "prompt": "Run it",
                        "expected_output": "Done",
                        "checks": [{"type": "made_up", "value": "x"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    errors = [result.message for result in validate_skillevaluators(skill) if result.status == "error"]

    assert any("made_up" in error and "script_invoked" in error for error in errors)


def test_check_validation_rejects_unsafe_paths_and_invalid_patterns():
    errors = validate_declarative_checks(
        [
            {"type": "file_exists", "path": "../outside"},
            {"type": "output_matches", "pattern": "["},
        ]
    )

    assert any("cannot traverse parent directories" in error for error in errors)
    assert any("valid regular expression" in error for error in errors)


def test_template_uses_shared_declarative_check_logic(harbor_eval_template):
    calls = [_call("python scripts/x.py", observation="Exit code: 0")]
    check = {"type": "command_succeeded", "script": "scripts/x.py"}

    host = evaluate_declarative_checks([check], tool_calls=calls, final_response="", workspace_roots=[])
    template = harbor_eval_template._shared_declarative_checks.evaluate_declarative_checks(
        [check], tool_calls=calls, final_response="", workspace_roots=[]
    )

    assert template == host


def test_standalone_bundle_stages_and_imports_the_shared_helper(tmp_path: Path, monkeypatch):
    _copy_verifier(tmp_path)
    helper_path = tmp_path / "tests/skill_evaluator/declarative_checks.py"
    monkeypatch.syspath_prepend(str(helper_path.parent))
    spec = importlib.util.spec_from_file_location("staged_declarative_checks", helper_path)
    assert spec is not None and spec.loader is not None
    staged = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staged)

    result = staged.evaluate_declarative_checks(
        [{"type": "output_contains", "text": "ready"}, {"type": "output_matches", "pattern": r"ready\s$"}],
        tool_calls=[],
        final_response="ready\x1c",
        workspace_roots=[],
    )

    assert helper_path.is_file()
    assert result[0]["passed"] is True
    assert result[1]["passed"] is True

    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC", "0.1")
    monkeypatch.setenv("SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC", "0.1")
    timed_out, literal = staged.evaluate_declarative_checks(
        [{"type": "output_matches", "pattern": "^(a|aa)+$"}, {"type": "output_contains", "text": "!"}],
        tool_calls=[],
        final_response="a" * 100 + "!",
        workspace_roots=[],
    )
    assert timed_out["passed"] is False
    assert "timed out" in timed_out["reason"]
    assert literal["passed"] is True
    assert staged.combine_behavior_check({"score": None}, [timed_out, literal], 0)["score"] == 0.5
