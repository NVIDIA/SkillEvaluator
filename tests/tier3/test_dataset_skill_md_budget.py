# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM dataset generation sends a budgeted part of SKILL.md and says so when it cuts the file."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from skillevaluator.cli import _ensure_autopilot_dataset, cli
from skillevaluator.evaluation.results import DatasetGenerationError
from skillevaluator.inference.client import LLMClient
from skillevaluator.tier3 import generate_dataset
from skillevaluator.tier3.dataset_provenance import sanitize_generation_record
from skillevaluator.tier3.dataset_utils import load_dataset_entries
from skillevaluator.tier3.evals_spec import validate_skillevaluators

BUDGET_ENV = "SKILL_EVAL_DATASET_SKILL_MD_BUDGET"
_HEAD = "---\nname: demo\ndescription: Summarize supplied text.\n---\n# Demo\n"
_SECTION_START = "--- SKILL.MD CONTENT (use this to understand what the skill does) ---\n"
_SECTION_END = "\n--- END SKILL.MD ---"
_NOTICE = "Generation uses the first"


def _write_skill(root: Path, chars: int, *, filler: str = "0123456789") -> tuple[Path, str]:
    """Create a skill whose SKILL.md has exactly ``chars`` characters, frontmatter included."""
    skill = root / "demo"
    skill.mkdir(parents=True)
    body_chars = chars - len(_HEAD)
    assert body_chars >= 0
    content = _HEAD + (filler * (body_chars // len(filler) + 1))[:body_chars]
    (skill / "SKILL.md").write_text(content, encoding="utf-8")
    assert len(content) == chars
    return skill, content


def _case(number: int) -> dict[str, object]:
    return {
        "id": f"demo-{number:03d}",
        "question": f"Summarize supplied text number {number}.",
        "expected_skill": "demo",
        "expected_script": None,
        "ground_truth": "A concise summary.",
        "expected_behavior": ["The agent provides a summary."],
    }


def _reply(prompt: str) -> str:
    count = 4 if prompt.startswith("Generate 4 ") else 1
    return json.dumps([_case(number) for number in range(1, count + 1)])


def _skill_md_section(prompt: str) -> str:
    start = prompt.index(_SECTION_START) + len(_SECTION_START)
    return prompt[start : prompt.index(_SECTION_END, start)]


def _notice_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if _NOTICE in line]


@pytest.fixture(autouse=True)
def _unset_budget(monkeypatch):
    monkeypatch.delenv(BUDGET_ENV, raising=False)


@pytest.fixture
def llm_prompts(monkeypatch) -> list[str]:
    """Stub the provider and capture every generation prompt it is sent."""
    prompts: list[str] = []

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, _system_prompt: str, user_prompt: str, **_kwargs) -> str:
            prompts.append(user_prompt)
            return _reply(user_prompt)

    monkeypatch.setattr(
        "skillevaluator.provider_config.resolve_llm_provider",
        lambda: SimpleNamespace(provider="test", model="test-model"),
    )
    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)
    return prompts


@pytest.fixture
def autopilot_prompts(monkeypatch) -> list[str]:
    """Configure a provider for autopilot and capture the prompts instead of sending them."""
    prompts: list[str] = []

    def completions(_self, _system_prompt: str, user_prompt: str, **_kwargs) -> str:
        prompts.append(user_prompt)
        return _reply(user_prompt)

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key-never-sent")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)
    monkeypatch.setattr(LLMClient, "completions", completions)
    return prompts


def _run_autopilot(skill: Path, **kwargs):
    @click.command()
    def command():
        _ensure_autopilot_dataset(skill, **kwargs)

    return CliRunner().invoke(command)


def test_cut_skill_md_prints_one_notice_and_records_the_counts(tmp_path, llm_prompts, capsys):
    skill, content = _write_skill(tmp_path, 18_240)

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--full"])

    output = capsys.readouterr().out
    assert _notice_lines(output) == [
        "  Note: Generation uses the first 4,000 of 18,240 characters of SKILL.md; "
        f"set {BUDGET_ENV} to change the limit."
    ]
    assert result.cases_count == 4
    (prompt,) = llm_prompts
    section = _skill_md_section(prompt)
    assert section == content[:4000]
    assert section.startswith("---\nname: demo\n")
    assert content[4000:] not in prompt
    dataset = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "llm"
    assert dataset["generation"]["skill_md_truncated"] == {"chars_used": 4000, "chars_total": 18_240}


@pytest.mark.parametrize("budget", [None, "6000"], ids=["default-4000", "variable-6000"])
@pytest.mark.parametrize("extra_chars", [-1, 0, 1], ids=["shorter", "equal", "longer"])
def test_budget_decides_how_much_of_skill_md_the_prompt_carries(
    tmp_path, monkeypatch, llm_prompts, capsys, budget, extra_chars
):
    limit = 4000
    if budget is not None:
        monkeypatch.setenv(BUDGET_ENV, budget)
        limit = int(budget)
    skill, content = _write_skill(tmp_path, limit + extra_chars)

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--dry-run"])

    (prompt,) = llm_prompts
    assert _skill_md_section(prompt) == content[:limit]
    notices = _notice_lines(capsys.readouterr().out)
    generation = result.dataset["generation"]
    if extra_chars > 0:
        assert notices == [
            f"  Note: Generation uses the first {limit:,} of {limit + 1:,} characters of SKILL.md; "
            f"set {BUDGET_ENV} to change the limit."
        ]
        assert generation["skill_md_truncated"] == {"chars_used": limit, "chars_total": limit + 1}
    else:
        assert notices == []
        assert "skill_md_truncated" not in generation


@pytest.mark.parametrize("full", [False, True], ids=["simple", "full"])
def test_short_skill_prompt_is_the_same_for_every_budget(tmp_path, monkeypatch, llm_prompts, full):
    skill, content = _write_skill(tmp_path, 900)

    def prompt_for(budget: str | None) -> str:
        if budget is None:
            monkeypatch.delenv(BUDGET_ENV, raising=False)
        else:
            monkeypatch.setenv(BUDGET_ENV, budget)
        asyncio.run(generate_dataset._generate_with_llm(generate_dataset._parse_skill(skill), full=full))
        return llm_prompts[-1]

    default_prompt = prompt_for(None)

    assert _skill_md_section(default_prompt) == content
    assert default_prompt.count(content) == 1
    assert prompt_for("4000") == default_prompt
    assert prompt_for("900") == default_prompt
    assert prompt_for("1000000") == default_prompt


def test_budget_counts_characters_not_bytes(tmp_path, monkeypatch, llm_prompts, capsys):
    # One character each: an astral emoji is four UTF-8 bytes and two UTF-16 units; the accented letter is two bytes.
    skill, content = _write_skill(tmp_path, 400, filler="\U0001f600\u00e9")
    assert len(content.encode("utf-8")) > 1000
    monkeypatch.setenv(BUDGET_ENV, "100")

    asyncio.run(generate_dataset._generate_with_llm(generate_dataset._parse_skill(skill)))

    section = _skill_md_section(llm_prompts[-1])
    assert section == content[:100]
    assert len(section) == 100
    assert section.encode("utf-8").decode("utf-8") == section  # no half of a surrogate pair
    assert section[-1] in "\U0001f600\u00e9"
    assert _notice_lines(capsys.readouterr().out) == [
        f"  Note: Generation uses the first 100 of 400 characters of SKILL.md; set {BUDGET_ENV} to change the limit."
    ]


@pytest.mark.parametrize(
    "value",
    [
        "abc",
        "4k",
        "1.5",
        "4e3",
        "0x10",
        "0",
        "-1",
        "+4000",
        "1_000",
        "4000 chars",
        "1000001",
        pytest.param("9" * 5000, id="5000-digits"),
        pytest.param("\u0664\u0660\u0660\u0660", id="non-ascii-digits"),
    ],
)
def test_unusable_budget_is_rejected_before_any_request(tmp_path, monkeypatch, llm_prompts, value):
    skill, _content = _write_skill(tmp_path, 900)
    monkeypatch.setenv(BUDGET_ENV, value)

    with pytest.raises(DatasetGenerationError) as error:
        generate_dataset.main([str(skill), "--grounding", "skill"])

    assert str(error.value) == f"{BUDGET_ENV} must be a whole number of characters from 1 to 1000000"
    assert llm_prompts == []
    assert not (skill / "evals").exists()


@pytest.mark.parametrize(
    ("value", "limit"),
    [("", 4000), ("   ", 4000), (" 6000 ", 6000), ("1", 1), ("1000000", 1_000_000)],
    ids=["empty", "blank", "padded", "minimum", "maximum"],
)
def test_usable_budget_spellings(tmp_path, monkeypatch, llm_prompts, value, limit):
    skill, content = _write_skill(tmp_path, 7000)
    monkeypatch.setenv(BUDGET_ENV, value)

    asyncio.run(generate_dataset._generate_with_llm(generate_dataset._parse_skill(skill)))

    assert _skill_md_section(llm_prompts[-1]) == content[:limit]


def test_command_prints_the_notice_and_reports_an_unusable_budget(tmp_path, monkeypatch, llm_prompts):
    skill, _content = _write_skill(tmp_path, 18_240)
    args = ["create-eval-dataset", str(skill), "--grounding", "skill", "--dry-run"]

    shown = CliRunner().invoke(cli, args)

    assert shown.exit_code == 0, shown.output
    assert len(_notice_lines(shown.stdout)) == 1

    monkeypatch.setenv(BUDGET_ENV, "20k")
    rejected = CliRunner().invoke(cli, args)

    assert rejected.exit_code == 1
    assert f"Error: {BUDGET_ENV} must be a whole number of characters from 1 to 1000000" in rejected.stderr
    assert len(llm_prompts) == 1


def test_notice_helper_leaves_an_unreadable_skill_md_to_generation(tmp_path):
    assert generate_dataset.skill_md_truncation_notice(tmp_path / "missing") is None


@pytest.mark.parametrize("mode", ["no-llm", "provider-not-configured"])
def test_template_generation_has_no_notice_or_record(tmp_path, monkeypatch, capsys, mode):
    from skillevaluator.provider_config import ProviderConfigurationError

    def provider_unavailable():
        raise ProviderConfigurationError("no provider")

    monkeypatch.setattr("skillevaluator.provider_config.resolve_llm_provider", provider_unavailable)
    skill, _content = _write_skill(tmp_path, 18_240)
    argv = [str(skill), "--grounding", "skill", "--dry-run"]

    result = generate_dataset.main([*argv, "--no-llm"] if mode == "no-llm" else argv)

    assert _notice_lines(capsys.readouterr().out) == []
    assert result.dataset["generation"]["mode"] in {"template_requested", "template_fallback"}
    assert "skill_md_truncated" not in result.dataset["generation"]


def test_template_fallback_after_a_failed_request_does_not_record_a_cut(tmp_path, monkeypatch, llm_prompts, capsys):
    def fail(*_args, **_kwargs):
        raise TimeoutError("request timed out")

    monkeypatch.setattr("skillevaluator.inference.client.LLMClient.completions", fail)
    skill, _content = _write_skill(tmp_path, 18_240)

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--dry-run"])

    assert len(_notice_lines(capsys.readouterr().out)) == 1  # the request that failed was sent the cut file
    assert result.dataset["generation"]["mode"] == "template_fallback"
    assert "skill_md_truncated" not in result.dataset["generation"]


def test_dataset_with_the_record_still_loads_and_validates(tmp_path, llm_prompts):
    skill, _content = _write_skill(tmp_path, 18_240)

    result = generate_dataset.main([str(skill), "--grounding", "skill"])

    dataset = json.loads(result.path.read_text(encoding="utf-8"))
    assert dataset["generation"]["skill_md_truncated"] == {"chars_used": 4000, "chars_total": 18_240}
    assert [entry["id"] for entry in load_dataset_entries(result.path)] == ["demo-001"]
    assert not [check for check in validate_skillevaluators(skill) if check.status == "error"]
    # Report readers keep the fields they know and drop the rest, so the record changes no report.
    published = sanitize_generation_record(dataset["generation"])
    assert published is not None
    assert published["mode"] == "llm"
    assert "skill_md_truncated" not in published


def test_one_case_generator_stays_quiet_and_records_the_cut(tmp_path, llm_prompts, capsys):
    skill, content = _write_skill(tmp_path, 18_240)

    output_path = generate_dataset.generate_one_case(skill, use_llm=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert _skill_md_section(llm_prompts[-1]) == content[:4000]
    generation = json.loads(output_path.read_text(encoding="utf-8"))["generation"]
    assert generation["skill_md_truncated"] == {"chars_used": 4000, "chars_total": 18_240}


def test_autopilot_reports_the_cut_on_stderr(tmp_path, autopilot_prompts):
    skill, content = _write_skill(tmp_path, 18_240)

    result = _run_autopilot(skill)

    assert result.exit_code == 0, result.output
    assert result.stdout == ""
    assert _notice_lines(result.stderr) == [
        "Autopilot: Generation uses the first 4,000 of 18,240 characters of SKILL.md; "
        f"set {BUDGET_ENV} to change the limit."
    ]
    assert _skill_md_section(autopilot_prompts[-1]) == content[:4000]
    generation = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))["generation"]
    assert generation["skill_md_truncated"] == {"chars_used": 4000, "chars_total": 18_240}


def test_quiet_autopilot_keeps_the_record_without_output(tmp_path, autopilot_prompts):
    skill, _content = _write_skill(tmp_path, 18_240)

    result = _run_autopilot(skill, quiet=True)

    assert result.exit_code == 0, result.output
    assert result.output == ""
    generation = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))["generation"]
    assert generation["skill_md_truncated"] == {"chars_used": 4000, "chars_total": 18_240}


@pytest.mark.parametrize("provider_configured", [True, False], ids=["fits-llm-prompt", "template-without-provider"])
def test_autopilot_has_no_notice_when_nothing_is_cut(tmp_path, monkeypatch, autopilot_prompts, provider_configured):
    monkeypatch.setenv(BUDGET_ENV, "20000")
    if not provider_configured:
        monkeypatch.delenv("SKILL_EVAL_LLM_PROVIDER")
        monkeypatch.delenv("NVIDIA_API_KEY")
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "SKILL_EVAL_LLM_API_KEY"):
            monkeypatch.delenv(name, raising=False)
    skill, content = _write_skill(tmp_path, 18_240 if provider_configured else 30_000)

    result = _run_autopilot(skill)

    assert result.exit_code == 0, result.output
    assert _notice_lines(result.output) == []
    generation = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))["generation"]
    assert "skill_md_truncated" not in generation
    if provider_configured:
        assert _skill_md_section(autopilot_prompts[-1]) == content
    else:
        assert autopilot_prompts == []
        assert generation["mode"] == "template_fallback"


def test_autopilot_rejects_an_unusable_budget_instead_of_falling_back(tmp_path, monkeypatch, autopilot_prompts):
    skill, _content = _write_skill(tmp_path, 18_240)
    monkeypatch.setenv(BUDGET_ENV, "4k")

    result = _run_autopilot(skill)

    assert result.exit_code != 0
    assert f"{BUDGET_ENV} must be a whole number of characters from 1 to 1000000" in result.stderr
    assert "generating one case" not in result.output
    assert "falling back" not in result.output.lower()
    assert autopilot_prompts == []
    assert not (skill / "evals").exists()
