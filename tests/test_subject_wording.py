# SPDX-License-Identifier: Apache-2.0
"""The wording a bundle run uses for its arms and lift, and the scope that turns it on."""

from __future__ import annotations

import pytest
from jinja2 import Environment

from skillevaluator.subject_wording import (
    bundle_run_wording,
    for_bundle_runs,
    reword,
    reword_filter,
    subject_word,
)


def test_text_is_unchanged_outside_a_bundle_run():
    assert subject_word() == "skill"
    for text in ("OVERALL SKILL LIFT", "Skill Lift", "with skill 0.0%, without skill 0.0%", "No Skill", "with-skill"):
        assert reword(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("OVERALL SKILL LIFT (for reference)", "OVERALL LIFT OVER BASELINE (for reference)"),
        ("Skill Lift: +0.6", "Lift over baseline: +0.6"),
        (
            "the paired-case lift estimate can differ from the scored Skill Lift when",
            "the paired-case lift estimate can differ from the scored Lift over baseline when",
        ),
        ("skill lift was not measured", "lift over baseline was not measured"),
        ("Baseline → Skill Uplift", "Baseline → Bundle Uplift"),
        ("with skill 0.0%, without skill 0.0%", "with bundle 0.0%, without bundle 0.0%"),
        ("With skill | No skill | Without skill", "With bundle | No bundle | Without bundle"),
        ("With Skill  No Skill  With-Skill Token Usage", "With Bundle  No Bundle  With-Bundle Token Usage"),
        (
            "with-skill quality, no-skill baseline, skill score, skill-assisted run",
            "with-bundle quality, no-bundle baseline, bundle score, bundle-assisted run",
        ),
        ("without the target skill; without the skill", "without the target bundle; without the bundle"),
    ],
)
def test_arm_and_lift_names_follow_the_bundle_inside_a_bundle_run(text, expected):
    with bundle_run_wording():
        assert subject_word() == "bundle"
        assert reword(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Skill Execution",  # a dimension about the member skills the bundle carries
        "skill_execution with_skill without_skill overall_with_skill",  # identifiers, never display wording
        "claude-code/with-skill/trials/case-1__attempt-1/trajectory.json",  # a run directory path
        "with skills 3, the skill under test, Skill: member",  # other uses of the word keep it
        "x-with-skill and with skillful hands",
        "xwith-skill",
        "a/with-skill",
        "with-skill/trials/x",
        "with skill-based",  # a longer word is not an arm name
    ],
)
def test_only_the_names_of_the_arms_and_the_lift_change(text):
    with bundle_run_wording():
        assert reword(text) == text


def test_the_scope_is_restored_after_the_render_even_when_it_fails():
    with pytest.raises(RuntimeError), bundle_run_wording():
        raise RuntimeError("render failed")
    assert subject_word() == "skill"
    with bundle_run_wording(True), bundle_run_wording(False):
        assert reword("Skill Lift") == "Skill Lift"
    assert reword("Skill Lift") == "Skill Lift"


def test_the_template_filter_follows_each_render_and_is_never_folded_into_the_compiled_template():
    environment = Environment()
    environment.filters["reword"] = reword_filter
    template = environment.from_string("{{ 'Skill Lift' | reword }}")

    with bundle_run_wording():
        assert template.render() == "Lift over baseline"
    assert template.render() == "Skill Lift"
    with bundle_run_wording():
        assert template.render() == "Lift over baseline"


@pytest.mark.parametrize(
    ("engine_result", "snapshot", "expected"),
    [
        ({"plugin_provenance": {"complete": True}}, False, True),
        ({"plugin_inventory": {}}, False, True),
        ({"plugin_runtime_report": {}}, False, True),
        (None, True, False),
        ({"agents": {}}, False, False),
        ({"plugin_provenance": "not a mapping"}, False, False),
        (None, False, False),
    ],
)
def test_a_render_of_a_bundle_run_is_scoped_by_the_live_result_or_the_saved_snapshot(
    tmp_path, engine_result, snapshot, expected
):
    @for_bundle_runs
    def render(skill_path, run_dir, *, engine_result=None, other=None):
        return subject_word(), other, engine_result

    if snapshot:
        (tmp_path / "plugin_runtime_report.json").write_text("{}", encoding="utf-8")

    assert render("skill", tmp_path, engine_result=engine_result) == (
        "bundle" if expected else "skill",
        None,
        engine_result,
    )
    assert render("skill", run_dir=tmp_path, other=1, engine_result=engine_result) == (
        "bundle" if expected else "skill",
        1,
        engine_result,
    )
    assert subject_word() == "skill"


def test_a_valid_legacy_runtime_snapshot_still_selects_bundle_wording(tmp_path):
    from skillevaluator.reporting.plugin_runtime import project_plugin_runtime
    from skillevaluator.reporting.plugin_runtime_io import save_plugin_runtime_report

    @for_bundle_runs
    def render(skill_path, run_dir):
        return subject_word()

    runtime = project_plugin_runtime(
        {"run_dir": str(tmp_path), "execution_status": "succeeded"},
        provenance={"plugin": "bundle", "complete": True},
    )
    assert runtime is not None
    save_plugin_runtime_report(runtime, tmp_path)
    assert render("bundle", tmp_path) == "bundle"
    assert subject_word() == "skill"


@pytest.mark.parametrize("agent", [{}, {"display_name": "With Skill"}, {"label": "No Skill"}])
def test_agent_table_labels_preserve_supplied_names(agent):
    from skillevaluator.reporting.benchmark import _agent_table_label

    display = agent.get("display_name", agent.get("label", "No Skill"))
    with bundle_run_wording():
        assert _agent_table_label("No Skill", agent) == f"{display} (Baseline → Bundle Uplift)"


def test_budget_reason_uses_the_render_scope_without_changing_saved_run_wording():
    from skillevaluator.tier3.harbor.run_budget import budget_incomplete_reason

    budget = {"planned_attempts": 20, "not_run": [{}] * 8}
    assert "Skill Lift cover only admitted attempts" in budget_incomplete_reason(budget)
    with bundle_run_wording():
        assert "Lift over baseline cover only admitted attempts" in budget_incomplete_reason(budget)
    assert "Skill Lift cover only admitted attempts" in budget_incomplete_reason(budget)


def test_the_trial_coverage_lines_name_the_with_arm_after_the_bundle():
    from skillevaluator.reporting.presentation import ConditionCoverage, TrialCoverage

    scored = ConditionCoverage("complete", scored=5, expected=5)
    cases = {
        "both arms scored": (TrialCoverage(scored, scored, {}), "10 scored trials: 5 with skill, 5 baseline"),
        "with-arm skipped": (
            TrialCoverage(ConditionCoverage("skipped"), scored, {}),
            "5 scored trials: with skill skipped, 5 baseline",
        ),
        "with-arm unscored": (
            TrialCoverage(ConditionCoverage("failed", scored=None, expected=5, observed=3), scored, {}),
            "with skill scored trials unavailable; 5 baseline scored trials; 3 retained with-skill rows",
        ),
    }
    for name, (coverage, text) in cases.items():
        assert coverage.text == text, name
        with bundle_run_wording():
            assert coverage.text == text.replace("with skill", "with bundle").replace("with-skill", "with-bundle"), name
    both = cases["both arms scored"][0]
    assert both.details == ("With skill: 5 of 5 scored (complete)", "Baseline: 5 of 5 scored (complete)")
    with bundle_run_wording():
        assert both.details[0] == "With bundle: 5 of 5 scored (complete)"
