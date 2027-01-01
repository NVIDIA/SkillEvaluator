# SPDX-License-Identifier: Apache-2.0
"""Checks on a bundle run that need no agent: the staged cases, the lift mode and the planned arms."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from skillevaluator.plugin_inventory import plugin_inventory_for_root
from skillevaluator.tier3.plugin_native import resolve_plugin_load
from skillevaluator.tier3.plugin_preflight import (
    MAX_REPORTED_PROBLEMS,
    DatasetFieldsError,
    DatasetReadiness,
    IntegrationUnavailableError,
    LiftModeUsageError,
    check_dataset,
    choose_lift_mode,
    plan_arms,
    require_baseline_for_lift,
    setting_lines,
)
from skillevaluator.tier3.plugin_prepare import (
    DatasetCase,
    prepare_runtime_package,
    read_dataset_entries,
    sample_plugin_cases,
    stage_wrapper_skill,
)

CROSS = {"cross_component": True, "expected_skills": ["a", "b"]}


def _bundle(root: Path, datasets: dict[str, list[dict]], *, root_dataset: list[dict] | None = None) -> Path:
    """A bundle with member skills ``a`` and ``b`` whose own datasets are ``datasets``."""
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin/plugin.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    for name in ("a", "b"):
        (root / "skills" / name).mkdir(parents=True)
        (root / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Member {name}.\n---\nBody.\n", encoding="utf-8"
        )
    for name, cases in datasets.items():
        (root / "skills" / name / "evals").mkdir()
        (root / "skills" / name / "evals/evals.json").write_text(json.dumps(cases), encoding="utf-8")
    if root_dataset is not None:
        (root / "evals").mkdir()
        (root / "evals/evals.json").write_text(json.dumps(root_dataset), encoding="utf-8")
    return root


def _package(root: Path):
    inventory = plugin_inventory_for_root(root)
    assert inventory is not None
    return prepare_runtime_package(inventory)


def _cases(*entries: dict, source: str = "evals/evals.json") -> list[DatasetCase]:
    return [DatasetCase(source, entry) for entry in entries]


# Counting and field problems ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("entry", "counted"),
    [
        (dict(CROSS), True),
        ({"cross_component": True, "expected_skills": [" A ", "B", "elsewhere"]}, True),
        ({"cross_component": True, "expected_skills": ["a", "a"]}, False),
        ({"cross_component": True, "expected_skills": ["a", "elsewhere"]}, False),
        ({"cross_component": "true", "expected_skills": ["a", "b"]}, False),
        ({"expected_skills": ["a", "b"]}, False),
    ],
)
def test_a_cross_component_case_marks_itself_and_names_two_member_skills(entry, counted):
    readiness = check_dataset(_cases({"id": "x", "prompt": "p", **entry}), ["a", "b"])

    assert (readiness.n_cross_component, readiness.n_cases, readiness.n_member_skills) == (int(counted), 1, 2)


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        ({"expected_tools": "Read"}, "expected_tools"),
        ({"tool_arguments": [{"tool": "Bash", "required": ["command"]}] * 33}, "tool_arguments"),
        ({"expected_tools": ["Read"], "decoy_tools": ["Read"]}, "overlaps expected_tools"),
    ],
)
def test_a_field_problem_names_its_file_and_case(fields, fragment):
    (problem,) = check_dataset(_cases({"id": "x", "prompt": "p", **fields}), ["a", "b"]).problems

    assert problem.startswith("evals/evals.json, case 'x': ") and fragment in problem


@pytest.mark.parametrize(
    ("value", "type_name"),
    [("false", "str"), ("true", "str"), (0, "int"), (1, "int"), (["no"], "list"), (None, "NoneType")],
)
def test_a_should_trigger_that_is_not_a_boolean_is_rejected(value, type_name):
    entry = {"id": "x", "prompt": "p", "should_trigger": value}
    readiness = check_dataset(_cases(entry), ["a", "b"])

    assert (readiness.n_problems, len(readiness.problems)) == (1, 1)
    assert readiness.problems[0] == (
        f"evals/evals.json, case 'x': should_trigger must be true or false, got {type_name}."
    )


def test_omitted_and_boolean_should_trigger_values_are_accepted():
    cases = [{"id": "one", "prompt": "p"}, {"id": "two", "prompt": "p", "should_trigger": False}]

    readiness = check_dataset(_cases(*cases), ["a", "b"])

    assert readiness.n_problems == 0 and readiness.problems == ()


def test_signal_fields_can_be_skipped_while_should_trigger_is_still_checked():
    entry = {"id": "x", "prompt": "p", "expected_tools": "Read", "should_trigger": "false"}

    full = check_dataset(_cases(entry), ["a", "b"])
    only_trigger = check_dataset(_cases(entry), ["a", "b"], signal_fields=False)
    clean = check_dataset(_cases({"id": "x", "prompt": "p", "expected_tools": "Read"}), ["a", "b"], signal_fields=False)

    assert full.n_problems == 2
    assert (only_trigger.n_problems, only_trigger.problems) == (
        1,
        ("evals/evals.json, case 'x': should_trigger must be true or false, got str.",),
    )
    assert (clean.n_problems, clean.problems) == (0, ())


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"should_trigger": "false"}, "should_trigger must be true or false, got str."),
        ({"should_trigger": 1}, "should_trigger must be true or false, got int."),
        ({"should_trigger": None}, "should_trigger must be true or false, got NoneType."),
        ({"should_trigger": True}, None),
        ({}, None),
    ],
)
def test_should_trigger_rule_is_shared_with_single_skill_validation(entry, expected):
    from skillevaluator.tier3.evals_spec import should_trigger_type_error

    readiness = check_dataset(_cases({"id": "x", "prompt": "p", **entry}), ["a", "b"])

    assert should_trigger_type_error(entry) == expected
    assert readiness.n_problems == (1 if expected else 0)
    if expected:
        assert readiness.problems[0] == f"evals/evals.json, case 'x': {expected}"


def test_only_the_first_five_problems_are_listed_and_the_total_is_stated():
    bad = [{"id": f"case-{index}", "prompt": "p", "expected_tools": "Read"} for index in range(1, 8)]
    readiness = check_dataset(_cases(*bad, source="skills/a/evals/evals.json"), ["a", "b"])

    assert (MAX_REPORTED_PROBLEMS, readiness.n_problems, len(readiness.problems)) == (5, 7, 5)
    with pytest.raises(DatasetFieldsError) as raised:
        readiness.require_valid_fields()
    lines = str(raised.value).splitlines()
    assert lines[0] == "The evaluation dataset has 7 field problems (first 5 shown). No agent was started."
    assert len(lines) == 6 and lines[1].startswith("  - skills/a/evals/evals.json, case 'case-1': expected_tools")


def test_a_case_without_an_id_is_named_by_its_position_in_its_file():
    bad = {"prompt": "p", "expected_tools": "Read"}
    cases = [DatasetCase("one.json", {"prompt": "p"}), DatasetCase("one.json", bad), DatasetCase("two.json", bad)]

    problems = check_dataset(cases, []).problems

    assert [problem.split(": ", 1)[0] for problem in problems] == ["one.json, case '#2'", "two.json, case '#1'"]


def test_sampled_case_without_an_id_keeps_its_position_in_the_source_file(tmp_path):
    rows = [
        {"prompt": "First A.", "expected_skill": "a"},
        {"prompt": "Second A.", "expected_skill": "a"},
        {"prompt": "Use B.", "expected_skill": "b", "expected_tools": "Read"},
    ]
    root = _bundle(tmp_path / "bundle", {}, root_dataset=rows)
    cases = read_dataset_entries(_package(root), root / "evals/evals.json")
    sample = sample_plugin_cases(cases, 2)

    assert [case.case_id for case in sample] == ["case-001", "case-003"]
    (problem,) = check_dataset(sample, ["a", "b"]).problems
    assert problem.startswith("evals/evals.json, case '#3': expected_tools")
    assert check_dataset(cases, ["a", "b"]).problems == (problem,)


def test_problem_text_never_carries_terminal_controls():
    case = {"id": "x\x1b[31m", "prompt": "p", "expected_tools": "Read"}

    (problem,) = check_dataset(_cases(case, source="evals\x1b]0;t\x07/evals.json"), ["a", "b"]).problems

    assert "\x1b" not in problem and "\x07" not in problem


# The staged cases ------------------------------------------------------------------------------------


def test_cases_are_read_the_way_the_wrapper_stages_them(tmp_path):
    members = {
        "a": [
            {"id": "one", "prompt": "Use a.", **CROSS},
            {"id": "two", "prompt": "Use a.", "expected_tools": ["Skill:a"]},
        ],
        "b": [{"id": "one", "prompt": "Use b.", **CROSS}],
    }
    root = _bundle(tmp_path / "bundle", members, root_dataset=[{"id": "root-case", "prompt": "Root task.", **CROSS}])
    package = _package(root)
    # The wrapper adds its own id, input file list, source marker and default expected skill: the rest is as authored.
    added = {"id", "files", "plugin_eval_target", "plugin_eval_source_skill", "expected_skill"}

    # The member datasets are counted together, and a root dataset replaces them.
    for name, evals_source, sources, cross in (
        ("members", None, ["skills/a/evals/evals.json"] * 2 + ["skills/b/evals/evals.json"], 2),
        ("root", root / "evals", ["evals/evals.json"], 1),
    ):
        cases = read_dataset_entries(package, evals_source)
        wrapper = stage_wrapper_skill(package, tmp_path / name, evals_source=evals_source)
        staged = json.loads((wrapper.path / "evals/evals.json").read_text(encoding="utf-8"))

        assert [case.source for case in cases] == sources
        assert check_dataset(cases, ["a", "b"]).n_cross_component == cross
        for case, entry in zip(cases, staged, strict=True):
            assert {k: v for k, v in entry.items() if k not in added} == {
                k: v for k, v in case.entry.items() if k != "id"
            }
    assert read_dataset_entries(_package(_bundle(tmp_path / "empty", {}))) == []


# The lift mode ---------------------------------------------------------------------------------------


def _readiness(*, cross: int, cases: int = 4, members: int = 2) -> DatasetReadiness:
    return DatasetReadiness(cases, members, cross, (), 0)


@pytest.mark.parametrize(
    ("mode", "cross", "cases"),
    [
        ("effectiveness", 0, 4),
        ("integration", 1, 4),
        ("both", 1, 4),
        ("ladder", 1, 4),
        # No cases at all is left for staging to report.
        ("integration", 0, 0),
        ("ladder", 0, 0),
    ],
)
def test_a_mode_is_kept_when_a_cross_component_case_exists_or_none_is_needed(mode, cross, cases):
    assert choose_lift_mode(mode, _readiness(cross=cross, cases=cases)) == (mode, None)


def test_integration_alone_is_refused_without_a_cross_component_case():
    with pytest.raises(IntegrationUnavailableError) as raised:
        choose_lift_mode("integration", _readiness(cross=0))

    message = str(raised.value)
    assert "cross_component: true" in message and "expected_skills" in message and "None of the 4 cases" in message
    assert message.endswith("Add such cases, or use --lift-mode effectiveness.")


@pytest.mark.parametrize("mode", ["both", "ladder"])
def test_both_and_ladder_fall_back_to_effectiveness_and_say_why(mode):
    chosen, note = choose_lift_mode(mode, _readiness(cross=0))
    _, single = choose_lift_mode(mode, _readiness(cross=0, members=1))

    assert chosen == "effectiveness"
    assert note is not None and "None of the 4 cases is one." in note and f"Lift mode '{mode}' falls back" in note
    assert single is not None and "and the bundle has 1 member skill." in single


@pytest.mark.parametrize(
    ("mode", "skip_baseline", "refused"),
    [
        ("both", True, True),
        ("ladder", True, True),
        ("both", False, False),
        ("integration", True, False),
        ("effectiveness", True, False),
    ],
)
def test_skip_baseline_is_a_usage_error_only_with_both_and_ladder(mode, skip_baseline, refused):
    if refused:
        with pytest.raises(LiftModeUsageError, match=rf"--skip-baseline cannot be combined with lift mode '{mode}'"):
            require_baseline_for_lift(mode, skip_baseline)
    else:
        require_baseline_for_lift(mode, skip_baseline)


# The arm plan ----------------------------------------------------------------------------------------


def test_ladder_adds_loose_parts_only_for_native_claude_code(tmp_path):
    package = _package(_bundle(tmp_path / "bundle", {"a": [{"id": "x", "prompt": "p", **CROSS}]}))

    def ladder(agents, decisions):
        return plan_arms(
            "ladder", agents, baseline=True, has_member_skills=True, decisions=decisions, source=package.native_source
        )

    mixed = resolve_plugin_load("native", ["claude-code"], env_mode="docker") | resolve_plugin_load(
        "wrapper", ["codex"], env_mode="docker"
    )
    plan = ladder(["claude-code", "codex"], mixed)

    assert plan.arms["claude-code"] == ("full bundle", "baseline", "member skills", "loose parts")
    assert plan.arms["codex"] == ("full bundle", "baseline", "member skills")
    assert list(plan.loose_parts_missing) == ["codex"]
    assert "Claude Code with native loading" in plan.loose_parts_missing["codex"]
    # Claude Code under wrapper loading is told what it needs.
    plan = ladder(["claude-code"], resolve_plugin_load("wrapper", ["claude-code"], env_mode="docker"))
    assert plan.arms["claude-code"] == ("full bundle", "baseline", "member skills")
    assert plan.loose_parts_missing == {"claude-code": "needs native loading (--plugin-load native)"}


def test_the_plan_text_states_trials_and_the_multiplier():
    plan = plan_arms("both", ["claude-code", "codex"], baseline=True, has_member_skills=True)

    assert plan.lines(n_cases=5, n_attempts=2) == [
        "Lift mode: both. Arms per agent (trials = 5 cases x 2 x arms):",
        "  claude-code: full bundle, baseline, member skills (3 arms, 30 trials, 1.5x an effectiveness run)",
        "  codex: full bundle, baseline, member skills (3 arms, 30 trials, 1.5x an effectiveness run)",
        "Every arm runs every case and attempt, and --max-attempts-total counts all of them.",
    ]
    # Without a stated attempt count only the arms are known, and a two-arm plan has no multiplier to state.
    unknown = plan_arms("integration", ["codex"], baseline=False, has_member_skills=True).lines(
        n_cases=5, n_attempts=None
    )
    assert unknown[:2] == [
        "Lift mode: integration. Arms per agent (trials = 5 cases x attempts x arms):",
        "  codex: full bundle, member skills (2 arms)",
    ]
    effectiveness = plan_arms("effectiveness", ["codex"], baseline=True, has_member_skills=True)
    assert effectiveness.lines(n_cases=3, n_attempts=1)[1] == "  codex: full bundle, baseline (2 arms, 6 trials)"


# The loading mode and the retries ---------------------------------------------------------------------


def test_the_setting_lines_say_a_non_default_loading_mode_and_retries_with_their_source():
    assert setting_lines(load="native", load_given=False, retries=5, retries_given=False) == [
        "Loading mode: native (evals/config.yml).",
        "Setup retries: up to 5 (evals/config.yml); each retry repeats every arm.",
    ]
    assert setting_lines(load="auto", load_given=True, retries=1, retries_given=True) == [
        "Loading mode: auto (--plugin-load).",
        "Setup retries: up to 1 (--trial-retries); each retry repeats every arm.",
    ]
    # Each setting has its own source.
    assert setting_lines(load="native", load_given=True, retries=2, retries_given=False) == [
        "Loading mode: native (--plugin-load).",
        "Setup retries: up to 2 (evals/config.yml); each retry repeats every arm.",
    ]


@pytest.mark.parametrize("given", [False, True])
def test_the_defaults_have_no_setting_lines_whatever_their_source(given):
    assert setting_lines(load="wrapper", load_given=given, retries=0, retries_given=given) == []


@pytest.mark.parametrize(
    ("load", "retries"),
    [(None, None), (7, "5"), (["native"], 5.0), (None, True), (None, -1), (b"native", None)],
    ids=["unset", "wrong-types", "list-and-float", "bool", "negative", "bytes"],
)
def test_a_setting_of_an_unexpected_type_is_never_formatted(load, retries):
    assert setting_lines(load=load, load_given=False, retries=retries, retries_given=False) == []


def test_the_loading_mode_is_printed_without_terminal_controls():
    [line] = setting_lines(load="na\x1b[31mtive\x07", load_given=True, retries=0, retries_given=False)

    assert line == "Loading mode: native (--plugin-load)."
