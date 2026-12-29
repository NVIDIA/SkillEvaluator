# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Regression tests for behavior_check judge response parsing.

Root cause (live-reproduced 2026-06-10 by replaying Harbor trial
``evaluator-plugin-001__DrQLA2j`` from run ``aces-nick-e2e-rebased-20260608-092041``
against a real OpenAI-compatible reasoning endpoint): the verifier judge ran ``openai/openai/gpt-5.5``
(a reasoning model, via ``[verifier.env] SKILL_EVAL_JUDGE_MODEL``) with
``max_tokens=1024``.  That budget includes hidden reasoning tokens; on 3 of 4
replay attempts the API returned ``finish_reason="length"`` with
``usage.reasoning_tokens=1024`` and EMPTY visible content, which
``judge_behavior_check`` scored as 0.0 "Could not parse judge response" --
indistinguishable from a genuine zero.  behavior_check is hit (not
accuracy/goal_accuracy) because its per-behavior ``results`` array is the
longest judge output, and gpt-5* judges run without ``temperature=0``
(``_supports_custom_temperature``), so reasoning length varies run-to-run --
hence intermittent (5/16 trials).

Fix contract under test:
- behavior judge requests a reasoning-safe ``max_tokens`` (>= 4096) by default;
- one retry max with a "ONLY minified JSON" reminder on parse failure;
- complete entries are salvaged from a truncated ``results`` array;
- final parse failure is a scoreless structured error with a bounded reason;
- ``_extract_json`` tolerates fenced / prose-wrapped / trailing-junk responses;
- the in-sandbox template copy (``harbor/templates/eval.py``) stays equivalent.
"""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from skillevaluator import provider_config
from skillevaluator.tier3.eval_core import llm_judge

_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "src" / "skillevaluator" / "tier3" / "harbor" / "templates" / "eval.py"
)


def _load_template_module():
    spec = importlib.util.spec_from_file_location("harbor_template_eval_parse", _TEMPLATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


eval_template = _load_template_module()


class _JSONResponse:
    def __init__(self, payload):
        self.payload = payload
        self._stream = io.BytesIO(json.dumps(payload).encode())

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size=-1):
        return self._stream.read(size)


# ---------------------------------------------------------------------------
# Captured offending shapes
# ---------------------------------------------------------------------------

# Exact live failure shape: gpt-5.5 spent the entire 1024-token completion
# budget on reasoning (finish_reason="length", reasoning_tokens=1024) and the
# visible message content came back EMPTY.
EMPTY_REASONING_BURN_RESPONSE = ""

# Adjacent live shape: when some budget is left after reasoning the judge emits
# the results array and hits the cap mid-string.  Structure taken from the
# captured 810-char PARSE_OK replay response (5 entries, minified, starts with
# {"results":[{"step":1,...); reasons redacted, cut applied inside entry 3.
TRUNCATED_RESULTS_RESPONSE = (
    '{"results":[{"step":1,"passed":true,"reason":"Skill doc opened before responding."},'
    '{"step":2,"passed":false,"reason":"Required run command was not executed."},'
    '{"step":3,"passed":true,"reason":"Completed result with artifact URL observed in the'
)

# Same truncation class, but every recovered entry passed: the cap cut entry 4
# of 7 mid-string, so exactly 3 complete all-passed entries are salvageable.
# Scoring those 3/3 instead of 3/7 silently inflates behavior_check to 1.0.
TRUNCATED_ALL_PASSED_RESPONSE = (
    '{"results":[{"step":1,"passed":true,"reason":"observed"},'
    '{"step":2,"passed":true,"reason":"observed"},'
    '{"step":3,"passed":true,"reason":"observed"},'
    '{"step":4,"passed":true,"reason":"cut by the completion cap mid-'
)

VALID_BEHAVIOR_RESPONSE = json.dumps(
    {
        "results": [
            {"step": 1, "passed": True, "reason": "observed"},
            {"step": 2, "passed": True, "reason": "observed"},
        ],
        "score": 1.0,
        "summary": "All expected behaviors were observed.",
    }
)

_PARSED_OBJECT = {"results": [{"step": 1, "passed": True, "reason": "ok"}], "score": 1.0, "summary": "fine"}
_MINIFIED = json.dumps(_PARSED_OBJECT)

# Model formatting drift shapes the parser must tolerate (same fix class).
TOLERATED_SHAPES = [
    pytest.param(_MINIFIED, _PARSED_OBJECT, id="plain-minified"),
    pytest.param(f"```json\n{_MINIFIED}\n```", _PARSED_OBJECT, id="json-fence"),
    pytest.param(f"```\n{_MINIFIED}\n```", _PARSED_OBJECT, id="bare-fence"),
    pytest.param(
        f"Here is my evaluation:\n```json\n{_MINIFIED}\n```\nLet me know if you need more.",
        _PARSED_OBJECT,
        id="prose-wrapped-fence",
    ),
    pytest.param(
        f"Sure! The verdict follows.\n{_MINIFIED}",
        _PARSED_OBJECT,
        id="leading-prose",
    ),
    pytest.param(
        f"{_MINIFIED}\nNote: entry {{step 1}} was judged leniently.",
        _PARSED_OBJECT,
        id="trailing-prose-with-braces",
    ),
]

REJECTED_SHAPES = [
    pytest.param(EMPTY_REASONING_BURN_RESPONSE, id="empty-reasoning-burn"),
    pytest.param(TRUNCATED_RESULTS_RESPONSE, id="truncated-mid-string"),
    pytest.param("no json here at all", id="no-json"),
]


# ---------------------------------------------------------------------------
# _extract_json tolerance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), TOLERATED_SHAPES)
def test_extract_json_tolerates_observed_shapes(text, expected):
    assert llm_judge._extract_json(text) == expected


@pytest.mark.parametrize("text", REJECTED_SHAPES)
def test_extract_json_returns_none_for_unrecoverable_text(text):
    assert llm_judge._extract_json(text) is None


def test_extract_json_preserves_top_level_arrays():
    # harbor.report._generate_suggestions_structured relies on list passthrough.
    assert llm_judge._extract_json('[{"suggestion": "s"}]') == [{"suggestion": "s"}]
    assert eval_template.extract_json('[{"suggestion": "s"}]') == [{"suggestion": "s"}]


def test_extract_json_preserves_prose_wrapped_top_level_arrays():
    text = 'prefix [{"score": 1.0}] trailing prose'
    expected = [{"score": 1.0}]

    assert llm_judge._extract_json(text) == expected
    assert eval_template.extract_json(text) == expected


def test_extract_json_does_not_promote_object_from_truncated_outer_array():
    text = '[{"score":0}'

    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


def test_extract_json_ignores_non_json_bracket_label_before_unique_object():
    text = 'Judge [draft]: {"score": 0.5}'
    expected = {"score": 0.5}

    assert llm_judge._extract_json(text) == expected
    assert eval_template.extract_json(text) == expected


def test_extract_json_keeps_unique_object_before_unmatched_trailing_prose():
    text = '{"score": 0.5}\nNote [draft'
    expected = {"score": 0.5}

    assert llm_judge._extract_json(text) == expected
    assert eval_template.extract_json(text) == expected


def test_extract_json_ignores_closed_non_json_label_before_unique_array():
    text = 'Judge [draft]: [{"score": 0.5}]'
    expected = [{"score": 0.5}]

    assert llm_judge._extract_json(text) == expected
    assert eval_template.extract_json(text) == expected


def test_extract_json_does_not_cross_unclosed_structural_prefix():
    text = '[draft {"score": 0.5}'

    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('{"score": 0} {"score": 1}', id="adjacent-objects"),
        pytest.param(
            '{"score": 0}\n```json\n{"score": 1}\n```',
            id="object-and-conflicting-fence",
        ),
    ],
)
def test_extract_json_rejects_multiple_complete_documents(text):
    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


def test_extract_json_returns_none_for_excessive_nesting():
    text = "[" * 10_000 + '{"score": 1.0}' + "]" * 10_000

    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('{"score": true, "score": 0.5}', id="top-level"),
        pytest.param('{"results": [{"passed": 1, "passed": true}]}', id="nested"),
    ],
)
def test_extract_json_rejects_duplicate_object_members(text):
    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_extract_json_rejects_nonstandard_json_constants(constant):
    text = f'{{"metadata": {constant}}}'

    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


@pytest.mark.parametrize(
    "text",
    [
        pytest.param('{"metadata": 1e999}', id="positive-overflow"),
        pytest.param('{"nested": [{"value": -1e999}]}', id="negative-nested-overflow"),
    ],
)
def test_extract_json_rejects_finite_syntax_that_overflows_to_infinity(text):
    assert llm_judge._extract_json(text) is None
    assert eval_template.extract_json(text) is None


def test_behavior_judge_treats_list_payload_as_unparseable(monkeypatch):
    # A bare array is valid JSON but not a judge object; old code raised
    # AttributeError on parsed.get -- now it takes the structured-error path.
    calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub(["[1, 2, 3]", "[1, 2, 3]"], calls))

    result = llm_judge.judge_behavior_check("conversation", ["b1"])

    assert len(calls) == 2
    assert result["score"] is None
    assert result["status"] == "error"
    assert "unparseable" in result["reason"]


# ---------------------------------------------------------------------------
# Salvage of truncated results arrays
# ---------------------------------------------------------------------------


def test_salvage_recovers_complete_entries_from_truncated_results():
    salvaged = llm_judge._salvage_behavior_results(TRUNCATED_RESULTS_RESPONSE)

    assert [r["step"] for r in salvaged] == [1, 2]
    assert [r["passed"] for r in salvaged] == [True, False]


def test_salvage_rejects_complete_entries_with_overflowed_numeric_metadata():
    text = '{"results":[{"step":1,"passed":true,"metadata":1e999},{"step":2'

    assert llm_judge._salvage_behavior_results(text) == []
    assert eval_template._salvage_behavior_results(text) == []


def test_salvage_returns_empty_for_empty_or_alien_text():
    assert llm_judge._salvage_behavior_results(EMPTY_REASONING_BURN_RESPONSE) == []
    assert llm_judge._salvage_behavior_results("plain prose") == []


# ---------------------------------------------------------------------------
# Behavior judge: max_tokens, retry, salvage, diagnostic failure
# ---------------------------------------------------------------------------


def _scripted_hub(responses, calls):
    """Return a call_public_llm stub replaying *responses* and recording calls."""

    def fake_hub(prompt, **kwargs):
        calls.append({"prompt": prompt, "kwargs": kwargs})
        response = responses[min(len(calls) - 1, len(responses) - 1)]
        return response, None

    return fake_hub


def test_behavior_judge_requests_reasoning_safe_max_tokens(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub([VALID_BEHAVIOR_RESPONSE], calls))

    llm_judge.judge_behavior_check("conversation", ["behavior one"])

    assert calls[0]["kwargs"].get("max_tokens", 0) >= 4096


def test_behavior_judge_keeps_explicit_max_tokens_override(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub([VALID_BEHAVIOR_RESPONSE], calls))

    llm_judge.judge_behavior_check("conversation", ["behavior one"], max_tokens=2048)

    assert calls[0]["kwargs"]["max_tokens"] == 2048


def test_behavior_judge_retries_once_with_minified_json_reminder(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        llm_judge,
        "call_public_llm",
        _scripted_hub([EMPTY_REASONING_BURN_RESPONSE, VALID_BEHAVIOR_RESPONSE], calls),
    )

    result = llm_judge.judge_behavior_check("conversation", ["b1", "b2"])

    assert len(calls) == 2  # exactly one retry
    assert "ONLY" in calls[1]["prompt"]
    assert "JSON" in calls[1]["prompt"]
    assert result["score"] == 1.0
    assert result["reason"] == "All expected behaviors were observed."


def test_behavior_judge_empty_reasoning_burn_yields_scoreless_error(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        llm_judge,
        "call_public_llm",
        _scripted_hub([EMPTY_REASONING_BURN_RESPONSE, EMPTY_REASONING_BURN_RESPONSE], calls),
    )

    result = llm_judge.judge_behavior_check("conversation", ["b1"])

    assert len(calls) == 2  # one retry max, never more
    assert result["score"] is None
    assert result["status"] == "error"
    assert result["results"] == []
    # Diagnostic, filterable reason -- never the old ambiguous string.
    assert result["reason"] != "Could not parse judge response"
    assert "unparseable" in result["reason"]
    assert "response" in result["reason"].lower()


def test_behavior_judge_salvages_truncated_results_after_retry(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        llm_judge,
        "call_public_llm",
        _scripted_hub([TRUNCATED_RESULTS_RESPONSE, TRUNCATED_RESULTS_RESPONSE], calls),
    )

    result = llm_judge.judge_behavior_check("conversation", ["b1", "b2", "b3"])

    assert len(calls) == 2
    # Two complete entries recovered (step 1 passed, step 2 failed) out of
    # THREE expected behaviors; the unrecovered third counts as not-passed.
    assert result["score"] == round(1 / 3, 4)
    assert [r["step"] for r in result["results"]] == [1, 2]
    assert "salvaged" in result["reason"].lower()
    assert "2/3" in result["reason"]


def test_behavior_judge_salvage_scores_against_expected_behavior_count(monkeypatch):
    # Inflation regression: 3 salvaged all-passed entries from 7 expected
    # behaviors must score 3/7 (unrecovered behaviors not-passed), never 3/3.
    calls: list[dict] = []
    monkeypatch.setattr(
        llm_judge,
        "call_public_llm",
        _scripted_hub([TRUNCATED_ALL_PASSED_RESPONSE, TRUNCATED_ALL_PASSED_RESPONSE], calls),
    )
    behaviors = [f"behavior {i}" for i in range(1, 8)]  # 7 expected

    result = llm_judge.judge_behavior_check("conversation", behaviors)

    assert [r["step"] for r in result["results"]] == [1, 2, 3]
    assert result["score"] == round(3 / 7, 4)  # 0.4286, NOT 1.0
    assert "salvaged" in result["reason"].lower()
    assert "3/7" in result["reason"]
    assert "truncated" in result["reason"].lower()


def test_behavior_judge_success_path_unchanged(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub([VALID_BEHAVIOR_RESPONSE], calls))

    result = llm_judge.judge_behavior_check("conversation", ["b1", "b2"])

    assert len(calls) == 1  # no retry on success
    assert result["score"] == 1.0


# ---------------------------------------------------------------------------
# Drift guards: in-sandbox template must stay equivalent to eval_core
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), TOLERATED_SHAPES)
def test_template_extract_json_matches_eval_core_on_tolerated_shapes(text, expected):
    assert eval_template.extract_json(text) == llm_judge._extract_json(text) == expected


@pytest.mark.parametrize("text", REJECTED_SHAPES)
def test_template_extract_json_matches_eval_core_on_rejected_shapes(text):
    assert eval_template.extract_json(text) is None
    assert llm_judge._extract_json(text) is None


def test_template_salvage_matches_eval_core():
    assert eval_template._salvage_behavior_results(TRUNCATED_RESULTS_RESPONSE) == llm_judge._salvage_behavior_results(
        TRUNCATED_RESULTS_RESPONSE
    )


@pytest.mark.parametrize(
    "responses",
    [
        pytest.param([EMPTY_REASONING_BURN_RESPONSE, EMPTY_REASONING_BURN_RESPONSE], id="empty-empty"),
        pytest.param([EMPTY_REASONING_BURN_RESPONSE, VALID_BEHAVIOR_RESPONSE], id="empty-then-valid"),
        pytest.param([TRUNCATED_RESULTS_RESPONSE, TRUNCATED_RESULTS_RESPONSE], id="truncated-truncated"),
        pytest.param([VALID_BEHAVIOR_RESPONSE], id="valid-first-try"),
    ],
)
def test_template_behavior_judge_matches_eval_core(monkeypatch, responses):
    shared_calls: list[dict] = []
    template_calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub(responses, shared_calls))
    monkeypatch.setattr(eval_template, "call_public_llm", _scripted_hub(responses, template_calls))

    shared = llm_judge.judge_behavior_check("conversation", ["b1", "b2"])
    template = eval_template.judge_behavior_check("conversation", ["b1", "b2"])

    assert template == shared
    assert len(template_calls) == len(shared_calls)
    assert template_calls[0]["kwargs"].get("max_tokens", 0) >= 4096


def test_template_behavior_judge_max_tokens_matches_eval_core_constant():
    assert eval_template.BEHAVIOR_JUDGE_MAX_TOKENS == llm_judge.BEHAVIOR_JUDGE_MAX_TOKENS
    assert eval_template.BEHAVIOR_JUDGE_MAX_TOKENS == eval_template.STRUCTURED_JUDGE_MAX_TOKENS
    assert llm_judge.BEHAVIOR_JUDGE_MAX_TOKENS == llm_judge.STRUCTURED_JUDGE_MAX_TOKENS
    assert llm_judge.BEHAVIOR_JUDGE_MAX_TOKENS >= 4096


# Providers without a last-resort judge row in the template. The judge still
# runs against aimlapi (``tier3 validate-grader``, ``--backend nemo-gym``): the
# runner always passes SKILL_EVAL_LLM_MODEL and the fixed endpoint through
# ``_provider_environment``, so the template never falls back to a default.
_NON_TIER3_JUDGE_PROVIDERS = frozenset({"aimlapi", "cometapi"})
_TIER3_JUDGE_CHAT_DEFAULTS = {
    provider: model
    for provider, model in provider_config.CHAT_DEFAULT_MODELS.items()
    if provider not in _NON_TIER3_JUDGE_PROVIDERS
}


def test_template_default_judge_models_match_provider_chat_defaults():
    assert eval_template.DEFAULT_JUDGE_MODELS == _TIER3_JUDGE_CHAT_DEFAULTS


@pytest.mark.parametrize("provider", sorted(_TIER3_JUDGE_CHAT_DEFAULTS))
def test_template_last_resort_judge_follows_the_selected_provider(judge_env, provider):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", provider)

    assert eval_template._selected_judge_model() == _TIER3_JUDGE_CHAT_DEFAULTS[provider]


def test_template_aimlapi_authorization_is_only_for_the_initial_request(judge_env):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    judge_env.setenv("SKILL_EVAL_LLM_MODEL", provider_config.CHAT_DEFAULT_AIMLAPI)
    judge_env.setenv("SKILL_EVAL_LLM_BASE_URL", provider_config.AIMLAPI_BASE_URL)
    judge_env.setenv("SKILL_EVAL_LLM_API_KEY", "aimlapi-test-key")
    requests = _replay(judge_env, [{"choices": [{"message": {"content": "Done"}}]}])

    assert eval_template.call_public_llm("prompt") == ("Done", None)

    (request,) = requests
    assert request.full_url == f"{provider_config.AIMLAPI_BASE_URL}/chat/completions"
    assert request.get_header("Authorization") == "Bearer aimlapi-test-key"
    assert "Authorization" not in request.headers


def test_template_cometapi_authorization_is_only_for_the_initial_request(judge_env):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "cometapi")
    judge_env.setenv("SKILL_EVAL_LLM_MODEL", provider_config.CHAT_DEFAULT_COMETAPI)
    judge_env.setenv("SKILL_EVAL_LLM_BASE_URL", provider_config.COMETAPI_BASE_URL)
    judge_env.setenv("SKILL_EVAL_LLM_API_KEY", "cometapi-test-key")
    requests = _replay(judge_env, [{"choices": [{"message": {"content": "Done"}}]}])

    assert eval_template.call_public_llm("prompt") == ("Done", None)

    (request,) = requests
    assert request.full_url == f"{provider_config.COMETAPI_BASE_URL}/chat/completions"
    assert request.get_header("Authorization") == "Bearer cometapi-test-key"
    assert "Authorization" not in request.headers


@pytest.mark.parametrize(
    "model",
    [
        "gpt-5.6-sol",
        "openai/gpt-5.6-sol",
        "openai/openai/gpt-5.6-sol",
        "gpt-5.4-mini",
        "gpt-6.1-sol",
        "openai/openai/gpt-6.1-sol",
        "gpt-4.1-mini",
        "gpt-oss-120b",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "us.anthropic.claude-opus-5-5",
        "apac.anthropic.claude-opus-5-5",
        "us-gov.anthropic.claude-sonnet-5-5",
        "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
        "bedrock/arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
        "arn:aws:bedrock:eu-west-1:123456789012:inference-profile/eu.anthropic.claude-opus-5-5",
        "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
        "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/team-profile.v2:1",
        "openai/application-inference-profile/team-model",
        "aws/anthropic/bedrock-claude-opus-5",
        "aws/anthropic/bedrock-claude-opus-5-5",
        "claude-3-5-sonnet-20241022",
        "claude-mythos-preview",
        "anthropic/claude-mythos-preview",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ],
)
def test_template_model_capabilities_match_provider_config(model):
    assert eval_template._model_leaf(model) == provider_config._model_leaf(model)
    assert eval_template._supports_custom_temperature(model) == provider_config._supports_custom_temperature(model)
    assert eval_template._is_openai_reasoning_model(model) == provider_config.is_openai_reasoning_model(model)
    assert eval_template._is_claude_5_5_or_later(model) == provider_config.is_claude_5_5_or_later(model)
    assert eval_template._completion_token_limit(model, 512) == provider_config.completion_token_limit(model, 512)
    for provider in ("openai", "openai-compatible", "nv_build", "anthropic", "bedrock"):
        assert eval_template._effective_reasoning_effort(
            provider, model, "medium"
        ) == provider_config.effective_reasoning_effort(provider, model, "medium")


def test_template_budget_effort_and_fallback_constants_match_package():
    assert eval_template.REASONING_MAX_COMPLETION_TOKENS == provider_config.REASONING_MAX_COMPLETION_TOKENS
    assert eval_template.STRUCTURED_JUDGE_MAX_TOKENS == llm_judge.STRUCTURED_JUDGE_MAX_TOKENS
    assert llm_judge.STRUCTURED_JUDGE_MAX_TOKENS == provider_config.MAX_COMPLETION_TOKENS
    assert eval_template.JUDGE_REASONING_EFFORT == llm_judge.JUDGE_REASONING_EFFORT
    assert eval_template.ANTHROPIC_REFUSAL_FALLBACK_MODEL == provider_config.ANTHROPIC_REFUSAL_FALLBACK_MODEL
    assert eval_template.ANTHROPIC_SERVER_SIDE_FALLBACK_BETA == provider_config.ANTHROPIC_SERVER_SIDE_FALLBACK_BETA
    assert eval_template.ANTHROPIC_REFUSAL_FALLBACK_MODEL_ENV == provider_config.ANTHROPIC_REFUSAL_FALLBACK_MODEL_ENV
    assert eval_template._REFUSAL_FALLBACK_DISABLED_VALUES == provider_config._REFUSAL_FALLBACK_DISABLED_VALUES


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        *sorted(provider_config._REFUSAL_FALLBACK_DISABLED_VALUES),
        *(value.upper() for value in sorted(provider_config._REFUSAL_FALLBACK_DISABLED_VALUES)),
        *(value.title() for value in sorted(provider_config._REFUSAL_FALLBACK_DISABLED_VALUES)),
        "claude-opus-5-5",
        " claude-opus-5-5 ",
        "claude-opus-5",
        "us.anthropic.claude-opus-4-8",
    ],
)
def test_template_refusal_fallback_target_matches_package(monkeypatch, value):
    model = "claude-opus-5-5"
    monkeypatch.delenv(provider_config.ANTHROPIC_REFUSAL_FALLBACK_MODEL_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(provider_config.ANTHROPIC_REFUSAL_FALLBACK_MODEL_ENV, value)

    assert eval_template._refusal_fallback_target(model) == provider_config.anthropic_refusal_fallback_model(model)


@pytest.mark.parametrize(
    ("model", "expected_temperature"),
    [
        ("claude-opus-4-8", None),
        ("claude-opus-5", None),
        ("claude-mythos-preview", None),
        ("claude-3-5-sonnet-20241022", 0.3),
    ],
)
def test_template_anthropic_request_uses_model_compatible_temperature(monkeypatch, model, expected_temperature):
    captured = {}

    class Response(io.BytesIO):
        def __init__(self):
            super().__init__(b'{"content":[{"type":"text","text":"Done"}]}')

    def fake_urlopen(request, timeout):
        assert timeout == 90
        captured.update(json.loads(request.data))
        return Response()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)

    content, error = eval_template._call_anthropic("prompt", model, 4096, 0.3)

    assert (content, error) == ("Done", None)
    assert captured["max_tokens"] == 4096
    if expected_temperature is None:
        assert "temperature" not in captured
    else:
        assert captured["temperature"] == expected_temperature


@pytest.mark.parametrize(
    ("model", "expected_temperature"),
    [
        ("us.anthropic.claude-opus-4-8", None),
        ("us.anthropic.claude-opus-5", None),
        ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", 0.3),
    ],
)
def test_template_bedrock_request_uses_model_compatible_temperature(monkeypatch, model, expected_temperature):
    import boto3

    client = MagicMock()
    client.converse.return_value = {"output": {"message": {"content": [{"text": "Done"}]}}}
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: client)

    content, error = eval_template._call_bedrock("prompt", model, 4096, 0.3)

    assert (content, error) == ("Done", None)
    inference_config = client.converse.call_args.kwargs["inferenceConfig"]
    assert inference_config["maxTokens"] == 4096
    if expected_temperature is None:
        assert "temperature" not in inference_config
    else:
        assert inference_config["temperature"] == expected_temperature


@pytest.mark.parametrize(
    ("judge_name", "valid_response"),
    [
        pytest.param(
            "judge_accuracy",
            {
                "criteria": dict.fromkeys(
                    ("ACTION_CORRECT", "FACTUALLY_ACCURATE", "TASK_ADDRESSED", "ACTIONABLE", "FORMAT_FOLLOWED"), True
                ),
                "reason": "recovered",
            },
            id="accuracy",
        ),
        pytest.param(
            "judge_goal_accuracy",
            {
                "achieved": True,
                "score": 1.0,
                "reason": "recovered",
                "user_goal": "complete the task",
                "end_state": "task completed",
            },
            id="custom-goal",
        ),
    ],
)
def test_template_structured_judges_retry_nullable_openai_content(
    monkeypatch,
    judge_name,
    valid_response,
):
    responses = iter(
        [
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": json.dumps(valid_response)}}]},
        ]
    )
    requests = []

    def fake_urlopen(request, timeout):
        assert timeout == 90
        requests.append(json.loads(request.data))
        return _JSONResponse(next(responses))

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://openai-compatible.example/v1")
    monkeypatch.delenv("LLM_JUDGE_FALLBACK_MODELS", raising=False)
    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)

    result = getattr(eval_template, judge_name)("question", "ground truth", "agent response")

    assert result["score"] == 1.0
    assert len(requests) == 2
    assert [request["max_tokens"] for request in requests] == [eval_template.REASONING_MAX_COMPLETION_TOKENS] * 2
    assert "previous reply could not be parsed or validated" in requests[1]["messages"][0]["content"]


@pytest.mark.parametrize("content", [{"nested": "text"}, ["text"], 1])
def test_template_non_string_openai_content_remains_a_provider_error(monkeypatch, content):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return _JSONResponse({"choices": [{"message": {"content": content}}]})

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://openai-compatible.example/v1")
    monkeypatch.delenv("LLM_JUDGE_FALLBACK_MODELS", raising=False)
    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)

    result = eval_template.judge_accuracy("question", "ground truth", "agent response")

    assert len(requests) == 1
    assert result["score"] is None
    assert result["status"] == "error"
    assert result["reason"].startswith("LLM judge error: Public provider call failed")


@pytest.mark.parametrize(
    "model",
    ["gpt-5.6-sol", "openai/gpt-5.6-sol", "openai/openai/gpt-5.6-sol"],
)
def test_template_native_openai_gpt5_payload_matches_eval_core(model):
    kwargs = {
        "model": model,
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai",
        "request_url": llm_judge.OPENAI_CHAT_URL,
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert "max_completion_tokens" in template_payload
    assert "max_tokens" not in template_payload


def test_template_azure_arbitrary_deployment_payload_matches_eval_core(monkeypatch):
    """An Azure deployment named "judge-prod" gets reasoning-model request shaping, in
    both the shared judge and the in-sandbox template, once SKILL_EVAL_LLM_REASONING_MODEL
    names its underlying model -- the deployment name itself stays on the wire."""
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-5-mini")
    kwargs = {
        "model": "judge-prod",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai-compatible",
        "request_url": "https://my-resource.openai.azure.com/openai/v1/chat/completions",
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["model"] == "judge-prod"
    assert "max_completion_tokens" in template_payload
    assert "max_tokens" not in template_payload
    assert "temperature" not in template_payload


def test_template_azure_arbitrary_deployment_without_override_matches_eval_core(monkeypatch):
    """Without SKILL_EVAL_LLM_REASONING_MODEL, "judge-prod" is indistinguishable from a
    non-reasoning deployment in both the shared judge and the in-sandbox template."""
    monkeypatch.delenv("SKILL_EVAL_LLM_REASONING_MODEL", raising=False)
    kwargs = {
        "model": "judge-prod",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai-compatible",
        "request_url": "https://my-resource.openai.azure.com/openai/v1/chat/completions",
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["model"] == "judge-prod"
    assert template_payload["max_tokens"] == 321
    assert "max_completion_tokens" not in template_payload
    assert template_payload["temperature"] == 0.25


def test_template_canonical_azure_chat_url_is_classified_as_azure_openai():
    assert (
        eval_template._is_azure_openai_chat_url(
            "openai-compatible", "https://my-resource.openai.azure.com/openai/v1/chat/completions"
        )
        is True
    )


@pytest.mark.parametrize(
    "request_url",
    [
        pytest.param("https://my-resource.openai.azure.com/openai/v1/chat/completions?route=proxy", id="query"),
        pytest.param("https://my-resource.openai.azure.com/openai/v1/chat/completions#fragment", id="fragment"),
        pytest.param("https://my-resource.openai.azure.com/openai/v1/chat/completions;transport=proxy", id="params"),
        pytest.param("https://my-resource.openai.azure.com/openai/v1/chat/completions/extra", id="other-path"),
        pytest.param("https://my-resource.openai.azure.com.evil.test/openai/v1/chat/completions", id="suffix-host"),
        pytest.param("https://user:pass@my-resource.openai.azure.com/openai/v1/chat/completions", id="userinfo"),
        pytest.param("http://my-resource.openai.azure.com/openai/v1/chat/completions", id="http"),
        pytest.param("https://my-resource.openai.azure.com:444/openai/v1/chat/completions", id="other-port"),
        pytest.param("https://evil.test/openai/v1/chat/completions", id="non-azure-host"),
        pytest.param("https://api.openai.com/v1/chat/completions", id="native-openai-not-azure"),
    ],
)
def test_template_noncanonical_chat_url_is_not_classified_as_azure_openai(request_url):
    """Mirrors the client's non-canonical Azure base-URL cases
    (test_noncanonical_raw_url_is_not_classified_as_azure_openai in test_llm_client.py) for the
    sandboxed template's independent reimplementation, which cannot import the client and so
    needs its own guard against the same host-check being loosened to accept any https host."""
    assert eval_template._is_azure_openai_chat_url("openai-compatible", request_url) is False


def test_template_native_provider_ignores_stray_reasoning_model_override_matches_eval_core(monkeypatch):
    """A stray SKILL_EVAL_LLM_REASONING_MODEL (e.g. left over from a prior Azure setup) must
    not affect a native OpenAI request -- only openai-compatible can have an arbitrary
    deployment name standing in for the real model, so only it reads the override."""
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-5-mini")
    kwargs = {
        "model": "gpt-4o",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai",
        "request_url": llm_judge.OPENAI_CHAT_URL,
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["max_tokens"] == 321
    assert "max_completion_tokens" not in template_payload
    assert template_payload["temperature"] == 0.25


def test_template_independent_judge_model_ignores_primary_deployments_override_matches_eval_core(monkeypatch):
    """SKILL_EVAL_LLM_REASONING_MODEL describes the SKILL_EVAL_LLM_MODEL deployment
    ("judge-prod"). An independently configured judge model (e.g. LLM_JUDGE_MODEL=gpt-4o)
    is a different model and must not inherit that deployment's reasoning shaping, in
    both the shared judge and the in-sandbox template."""
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-5-mini")
    kwargs = {
        "model": "gpt-4o",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai-compatible",
        "request_url": "https://my-resource.openai.azure.com/openai/v1/chat/completions",
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["model"] == "gpt-4o"
    assert template_payload["max_tokens"] == 321
    assert "max_completion_tokens" not in template_payload
    assert template_payload["temperature"] == 0.25


def test_template_fallback_model_ignores_primary_deployments_override_matches_eval_core(monkeypatch):
    """A fallback model (from LLM_JUDGE_FALLBACK_MODELS) is a different model from the
    SKILL_EVAL_LLM_MODEL deployment the reasoning override describes, so it must not
    inherit that override either, in both the shared judge and the in-sandbox template."""
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-5-mini")
    kwargs = {
        "model": "gpt-4o-mini",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai-compatible",
        "request_url": "https://my-resource.openai.azure.com/openai/v1/chat/completions",
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["model"] == "gpt-4o-mini"
    assert template_payload["max_tokens"] == 321
    assert "max_completion_tokens" not in template_payload
    assert template_payload["temperature"] == 0.25


def test_template_claude_behind_the_gateway_ignores_the_deployments_gpt6_override_matches_eval_core(monkeypatch):
    """SKILL_EVAL_LLM_REASONING_MODEL=gpt-6.1-sol describes the judge-prod deployment, not
    every request on the same openai-compatible gateway. A claude-opus-5-5 request must not
    inherit that identity and pick up a reasoning_effort an OpenAI-compatible Claude route
    rejects -- in both the shared judge and the in-sandbox template."""
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    monkeypatch.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-6.1-sol")
    kwargs = {
        "model": "claude-opus-5-5",
        "prompt": "Judge this response",
        "max_tokens": 321,
        "temperature": 0.25,
        "provider": "openai-compatible",
        "request_url": "https://my-resource.openai.azure.com/openai/v1/chat/completions",
    }

    template_payload = eval_template._chat_completion_payload(**kwargs)
    assert template_payload == llm_judge._chat_completion_payload(**kwargs)
    assert template_payload["model"] == "claude-opus-5-5"
    assert template_payload["max_tokens"] == 321
    assert "max_completion_tokens" not in template_payload
    assert "reasoning_effort" not in template_payload


def test_template_schema_and_payload_match_eval_core():
    assert eval_template.ACCURACY_JSON_SCHEMA == llm_judge.ACCURACY_JSON_SCHEMA
    assert eval_template.GOAL_ACCURACY_JSON_SCHEMA == llm_judge.GOAL_ACCURACY_JSON_SCHEMA
    assert eval_template.BEHAVIOR_CHECK_JSON_SCHEMA == llm_judge.BEHAVIOR_CHECK_JSON_SCHEMA
    kwargs = {
        "model": "gpt-4o",
        "prompt": "Judge this response",
        "max_tokens": 512,
        "temperature": 0.0,
        "provider": "openai",
        "request_url": llm_judge.OPENAI_CHAT_URL,
        "response_schema": llm_judge.ACCURACY_JSON_SCHEMA,
        "schema_name": "accuracy_judgment",
    }
    assert eval_template._chat_completion_payload(**kwargs) == llm_judge._chat_completion_payload(**kwargs)


def test_template_salvage_score_matches_eval_core_on_partial_recovery(monkeypatch):
    # Drift guard for the salvage denominator fix: 3 salvaged of 7 expected
    # must score 3/7 in BOTH the shared judge and the in-sandbox template.
    responses = [TRUNCATED_ALL_PASSED_RESPONSE, TRUNCATED_ALL_PASSED_RESPONSE]
    shared_calls: list[dict] = []
    template_calls: list[dict] = []
    monkeypatch.setattr(llm_judge, "call_public_llm", _scripted_hub(responses, shared_calls))
    monkeypatch.setattr(eval_template, "call_public_llm", _scripted_hub(responses, template_calls))
    behaviors = [f"behavior {i}" for i in range(1, 8)]  # 7 expected

    shared = llm_judge.judge_behavior_check("conversation", behaviors)
    template = eval_template.judge_behavior_check("conversation", behaviors)

    assert template == shared
    assert shared["score"] == round(3 / 7, 4)
    assert "3/7" in template["reason"]


# ---------------------------------------------------------------------------
# Reasoning-model request shape, refusals and judge provenance
# ---------------------------------------------------------------------------

VALID_GOAL_RESPONSE = json.dumps(
    {"user_goal": "do it", "end_state": "done", "achieved": True, "score": 1.0, "reason": "met"}
)


@pytest.fixture
def judge_env(monkeypatch):
    for name in (
        "LLM_JUDGE_MODEL",
        "SKILL_EVAL_JUDGE_MODEL",
        "SKILL_EVAL_LLM_MODEL",
        "LLM_JUDGE_FALLBACK_MODELS",
        "SKILL_EVAL_LLM_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "OPENAI_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _anthropic_body(text, *, stop_reason="end_turn", served_by=None, model=None):
    content = []
    if served_by:
        content.append({"type": "fallback", "from": {"model": "requested"}, "to": {"model": served_by}})
    if text:
        content.append({"type": "text", "text": text})
    body = {"content": content, "stop_reason": stop_reason}
    if model:
        body["model"] = model
    return body


def _replay(monkeypatch, replies):
    requests = []
    pending = iter(replies)

    def fake_urlopen(request, timeout):
        requests.append(request)
        return _JSONResponse(next(pending))

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)
    return requests


@pytest.mark.parametrize(("model", "claude_5_5"), [("claude-opus-5-5", True), ("claude-opus-5", False)])
def test_template_anthropic_claude_5_5_sends_effort_and_server_side_fallback(judge_env, model, claude_5_5):
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    requests = _replay(judge_env, [_anthropic_body("Done")])

    assert eval_template._call_anthropic("prompt", model, 4096, 0.0) == ("Done", None)

    payload = json.loads(requests[0].data)
    if claude_5_5:
        assert payload["output_config"] == {"effort": "medium"}
        assert payload["fallbacks"] == [{"model": "claude-opus-4-8"}]
        assert requests[0].get_header("Anthropic-beta") == "server-side-fallback-2026-07-01"
    else:
        assert {"output_config", "fallbacks"}.isdisjoint(payload)
        assert requests[0].get_header("Anthropic-beta") is None


def test_template_anthropic_gateway_gets_effort_without_server_side_fallback(judge_env):
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    judge_env.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    requests = _replay(judge_env, [_anthropic_body("Done")])

    eval_template._call_anthropic("prompt", "claude-opus-5-5", 4096, 0.0)

    payload = json.loads(requests[0].data)
    assert payload["output_config"] == {"effort": "medium"}
    assert "fallbacks" not in payload


@pytest.mark.parametrize(
    "reply",
    [
        _anthropic_body(VALID_GOAL_RESPONSE, served_by="claude-opus-4-8", model="claude-opus-4-8"),
        # Only the fallback block names the model that answered.
        _anthropic_body(VALID_GOAL_RESPONSE, served_by="claude-opus-4-8"),
        # The fallback block is read before the reply's top-level model.
        _anthropic_body(VALID_GOAL_RESPONSE, served_by="claude-opus-4-8", model="claude-opus-5-5"),
        # A turn served by sticky routing carries no fallback block.
        _anthropic_body(VALID_GOAL_RESPONSE, model="claude-opus-4-8"),
    ],
    ids=[
        "fallback-in-this-call",
        "fallback-block-only",
        "fallback-block-before-reply-model",
        "sticky-fallback-turn",
    ],
)
def test_template_required_judge_records_the_model_that_answered(judge_env, reply):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    judge_env.setenv("LLM_JUDGE_MODEL", "claude-opus-5-5")
    _replay(judge_env, [reply])

    result = eval_template._call_required_judge(
        "goal_accuracy", eval_template._judge_goal_accuracy_custom, "q", "gt", "agent", ""
    )

    assert result["score"] == 1.0
    assert result["judge_model_used"] == "claude-opus-4-8"
    assert result["judge_reasoning_effort"] == "medium"
    assert result["judge_fallback_used"] is True


@pytest.mark.parametrize(
    ("first_fallback", "retry_fallback", "retry_reply", "expected_fallback"),
    [
        pytest.param(True, False, "No JSON.", True, id="salvage-older-fallback"),
        pytest.param(False, True, "No JSON.", False, id="salvage-older-primary"),
        pytest.param(False, True, TRUNCATED_RESULTS_RESPONSE, True, id="salvage-latest-fallback"),
        pytest.param(True, False, VALID_BEHAVIOR_RESPONSE, False, id="valid-primary-retry"),
    ],
)
def test_salvaged_judge_model_controls_lift_pairing(
    judge_env, first_fallback, retry_fallback, retry_reply, expected_fallback
):
    from skillevaluator.tier3.harbor.collector import _compute_lift
    from skillevaluator.tier3.harbor.metrics import DEFAULT_METRICS

    models = {False: "claude-opus-5-5", True: "claude-opus-4-8"}
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    judge_env.setenv("LLM_JUDGE_MODEL", models[False])
    requests = _replay(
        judge_env,
        [
            _anthropic_body(TRUNCATED_RESULTS_RESPONSE, stop_reason="max_tokens", model=models[first_fallback]),
            _anthropic_body(retry_reply, model=models[retry_fallback]),
        ],
    )
    result = eval_template._call_required_judge(
        "behavior_check", eval_template.judge_behavior_check, "Observed evidence.", ["One", "Two"]
    )
    scores = dict.fromkeys(DEFAULT_METRICS, 1.0)
    treatment = {
        **scores,
        "entry_id": "case-1",
        "behavior_check": result["score"],
        "details": {"behavior_check": result},
    }
    control = {**scores, "entry_id": "case-1", "details": {"behavior_check": {"judge_model_used": models[False]}}}
    lift = _compute_lift({}, {}, [treatment], [control], ["case-1"])

    assert ("behavior_check" not in lift) is expected_fallback
    assert lift.get("judge_mixed_cases", {}) == ({"behavior_check": 1} if expected_fallback else {})
    assert result["judge_model_used"] == models[expected_fallback]
    assert result["judge_fallback_used"] is True
    assert result["score"] == (1.0 if retry_reply == VALID_BEHAVIOR_RESPONSE else 0.5)
    assert len(requests) == 2


@pytest.mark.parametrize("module", [llm_judge, eval_template], ids=["shared", "standalone"])
def test_salvage_keeps_its_reply_provenance(module):
    source = {"provider": "anthropic", "model": "source-model"}
    replies = iter([(TRUNCATED_RESULTS_RESPONSE, None, source), ("No JSON.", None, {"model": "retry-model"})])
    extract = llm_judge._extract_json if module is llm_judge else eval_template.extract_json
    parsed, error, provenance = module._call_validated_json_judge(
        "prompt",
        lambda payload: module._behavior_payload_error(payload, 3),
        lambda *_args, **_kwargs: next(replies),
        extract,
        salvage=lambda text: {"results": rows} if (rows := module._salvage_behavior_results(text)) else None,
    )
    assert error is None and len(parsed["results"]) == 2
    assert provenance == source


def test_template_required_judge_records_the_reasoning_effort_sent_for_a_declared_deployment(judge_env):
    """An Azure deployment named "judge-prod" sends reasoning_effort=medium once
    SKILL_EVAL_LLM_REASONING_MODEL names its real GPT-6 identity -- the recorded judge
    provenance must match what the request actually sent, not the deployment name."""
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    judge_env.setenv("SKILL_EVAL_LLM_API_KEY", "test-key")
    judge_env.setenv("SKILL_EVAL_LLM_BASE_URL", "https://my-resource.openai.azure.com/openai/v1")
    judge_env.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    judge_env.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-6.1-sol")
    _replay(judge_env, [{"choices": [{"message": {"content": VALID_GOAL_RESPONSE}}]}])

    result = eval_template._call_required_judge(
        "goal_accuracy", eval_template._judge_goal_accuracy_custom, "q", "gt", "agent", ""
    )

    assert result["score"] == 1.0
    assert result["judge_model_used"] == "judge-prod"
    assert result["judge_reasoning_effort"] == "medium"


def test_template_required_judge_ignores_the_declared_deployment_for_an_independent_judge_model(judge_env):
    """LLM_JUDGE_MODEL names its own model, independently of the primary deployment's
    SKILL_EVAL_LLM_REASONING_MODEL override, so its recorded provenance must not inherit it."""
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    judge_env.setenv("SKILL_EVAL_LLM_API_KEY", "test-key")
    judge_env.setenv("SKILL_EVAL_LLM_BASE_URL", "https://my-resource.openai.azure.com/openai/v1")
    judge_env.setenv("SKILL_EVAL_LLM_MODEL", "judge-prod")
    judge_env.setenv("SKILL_EVAL_LLM_REASONING_MODEL", "gpt-6.1-sol")
    judge_env.setenv("LLM_JUDGE_MODEL", "gpt-4o")
    _replay(judge_env, [{"choices": [{"message": {"content": VALID_GOAL_RESPONSE}}]}])

    result = eval_template._call_required_judge(
        "goal_accuracy", eval_template._judge_goal_accuracy_custom, "q", "gt", "agent", ""
    )

    assert result["score"] == 1.0
    assert result["judge_model_used"] == "gpt-4o"
    assert result["judge_reasoning_effort"] is None


def test_template_anthropic_reply_model_is_ignored_without_server_side_fallback(judge_env):
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    judge_env.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    _replay(judge_env, [_anthropic_body("Done", model="gateway-deployment-name")])
    provenance = {"provider": "anthropic", "model": "claude-opus-5-5"}

    assert eval_template._call_anthropic("prompt", "claude-opus-5-5", 4096, 0.0, provenance=provenance) == (
        "Done",
        None,
    )
    assert provenance["model"] == "claude-opus-5-5"


def test_template_anthropic_refusal_tries_the_configured_fallback_model(judge_env):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    judge_env.setenv("LLM_JUDGE_FALLBACK_MODELS", "claude-opus-4-8")
    requests = _replay(judge_env, [_anthropic_body("", stop_reason="refusal"), _anthropic_body("Done")])

    content, error, provenance = eval_template._call_public_llm_with_provenance("prompt", model="claude-opus-5-5")

    assert (content, error) == ("Done", None)
    assert provenance == {"provider": "anthropic", "model": "claude-opus-4-8"}
    assert [json.loads(request.data)["model"] for request in requests] == ["claude-opus-5-5", "claude-opus-4-8"]


def test_template_refusal_without_a_fallback_is_a_judge_error(judge_env):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    judge_env.setenv("ANTHROPIC_API_KEY", "test-key")
    _replay(judge_env, [_anthropic_body("", stop_reason="refusal")])

    content, error = eval_template.call_public_llm("prompt", model="claude-opus-5-5")

    assert content is None
    assert "declined the request" in error


@pytest.mark.parametrize(
    "first_reply",
    [
        pytest.param({"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}, id="filter"),
        pytest.param({"choices": [{"message": {"content": None, "refusal": "I can't help."}}]}, id="refusal"),
        pytest.param({"choices": [{"finish_reason": "length", "message": {"content": ""}}]}, id="empty"),
    ],
)
def test_template_openai_refusal_or_empty_reply_tries_the_fallback_model(judge_env, first_reply):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    judge_env.setenv("OPENAI_API_KEY", "test-key")
    judge_env.setenv("SKILL_EVAL_LLM_BASE_URL", "https://gateway.example/v1")
    judge_env.setenv("LLM_JUDGE_FALLBACK_MODELS", "fallback-model")
    _replay(judge_env, [first_reply, {"choices": [{"message": {"content": "Done"}}]}])

    content, error, provenance = eval_template._call_public_llm_with_provenance("prompt", model="primary-model")

    assert (content, error, provenance["model"]) == ("Done", None, "fallback-model")


@pytest.mark.parametrize(
    "model",
    [
        "us.anthropic.claude-opus-5-5",
        "eu.anthropic.claude-sonnet-5-5",
        "apac.anthropic.claude-opus-5-5",
        "us-gov.anthropic.claude-sonnet-5-5",
    ],
)
def test_template_bedrock_classifier_refusal_retries_on_opus_4_8(monkeypatch, model):
    import boto3

    client = MagicMock()
    client.converse.side_effect = [
        {"stopReason": "content_filtered", "output": {"message": {"content": []}}},
        {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "Done"}]}}},
    ]
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: client)
    provenance = {"provider": "bedrock", "model": model}

    content, error = eval_template._call_bedrock("prompt", model, 4096, 0.0, provenance=provenance)

    fallback = model.split("anthropic.", 1)[0] + "anthropic.claude-opus-4-8"
    assert (content, error) == ("Done", None)
    assert [call.kwargs["modelId"] for call in client.converse.call_args_list] == [model, fallback]
    assert provenance["model"] == fallback


def test_template_bedrock_refusal_without_a_fallback_route_is_reported(monkeypatch):
    import boto3

    client = MagicMock()
    client.converse.return_value = {"stopReason": "content_filtered", "output": {"message": {"content": []}}}
    monkeypatch.setattr(boto3, "client", lambda *_args, **_kwargs: client)

    with pytest.raises(eval_template._JudgeRefusedError):
        eval_template._call_bedrock("prompt", "us.anthropic.claude-opus-5", 4096, 0.0)

    assert client.converse.call_count == 1


@pytest.mark.parametrize(("model", "enabled"), [("gpt-5.6-sol", False), ("gpt-6.1-sol", False), ("gpt-4.1-mini", True)])
def test_template_ragas_goal_scorer_skips_reasoning_judges(judge_env, model, enabled):
    judge_env.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    judge_env.setenv("OPENAI_API_KEY", "test-key")
    judge_env.setenv("LLM_JUDGE_MODEL", model)

    assert eval_template._ragas_goal_accuracy_enabled() is enabled
