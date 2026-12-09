# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM judge request-payload compatibility tests."""

from __future__ import annotations

import email.message
import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
from tests.conftest import MockUrllibResponse, load_harbor_eval_template

from skillevaluator.provider_config import (
    CHAT_CHEAP_OPENAI,
    CHAT_DEFAULT_OPENAI,
    REASONING_MAX_COMPLETION_TOKENS,
    _supports_custom_temperature,
)
from skillevaluator.tier3.eval_core import llm_judge


@pytest.mark.parametrize("model", ["gpt-5.6-sol", "openai/gpt-5.6-sol", "openai/openai/gpt-5.6-sol"])
def test_native_openai_gpt5_uses_max_completion_tokens_without_temperature(model: str) -> None:
    """Verify native OpenAI gpt-5 requests use max_completion_tokens without temperature."""
    payload = llm_judge._chat_completion_payload(
        model=model,
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.25,
        provider="openai",
        request_url=llm_judge.OPENAI_CHAT_URL,
    )

    assert payload == {
        "model": model,
        "max_completion_tokens": REASONING_MAX_COMPLETION_TOKENS,
        "messages": [{"role": "user", "content": "Judge this response"}],
        "stream": False,
    }
    assert "max_tokens" not in payload
    assert "temperature" not in payload


@pytest.mark.parametrize(
    "model",
    [
        CHAT_DEFAULT_OPENAI,
        CHAT_CHEAP_OPENAI,
        f"openai/{CHAT_DEFAULT_OPENAI}",
        f"openai/openai/{CHAT_DEFAULT_OPENAI}",
    ],
)
def test_gpt5_family_rejects_custom_temperature(model: str) -> None:
    """Verify gpt-5 models do not support custom temperature."""
    assert not _supports_custom_temperature(model)


def test_older_models_accept_custom_temperature() -> None:
    """Verify legacy model families support custom temperature."""
    assert _supports_custom_temperature("gpt-4.1-mini")
    assert _supports_custom_temperature("claude-opus-4-6")
    assert _supports_custom_temperature("claude-opus-4-20250514")
    assert _supports_custom_temperature("claude-3-5-sonnet-20241022")


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-7",
        "claude-opus-4-8",
        "anthropic/claude-opus-4-8",
        "azure/anthropic/claude-opus-4-8",
        "us.anthropic.claude-opus-4-8",
        "bedrock/us.anthropic.claude-opus-4-8",
        "claude-opus-5",
        "anthropic/claude-opus-5",
        "us.anthropic.claude-opus-5",
        "bedrock/us.anthropic.claude-opus-5",
        "claude-sonnet-5",
        "claude-mythos-5",
        "claude-mythos-preview",
        "anthropic/claude-mythos-preview",
        # An application inference profile can route to any of these (#919).
        "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
    ],
)
def test_newer_claude_models_reject_custom_temperature(model: str) -> None:
    """Verify newer Claude models do not accept custom temperature."""
    assert not _supports_custom_temperature(model)


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "openai/openai/gpt-6.1-sol"])
def test_gpt6_judge_payload_sends_judge_reasoning_effort(model: str) -> None:
    payload = llm_judge._chat_completion_payload(
        model=model,
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.0,
        provider="openai",
        request_url=llm_judge.OPENAI_CHAT_URL,
    )

    assert payload["reasoning_effort"] == llm_judge.JUDGE_REASONING_EFFORT
    assert payload["max_completion_tokens"] == REASONING_MAX_COMPLETION_TOKENS
    assert "temperature" not in payload


def test_call_public_llm_returns_partial_text_from_a_truncated_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value.choices = [
        MagicMock(finish_reason="length", message=MagicMock(content='{"results": [', refusal=None))
    ]

    with patch("openai.OpenAI", return_value=mock_openai):
        assert llm_judge.call_public_llm("Judge this response") == ('{"results": [', None)


def test_call_public_llm_reports_a_refusal_as_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value.choices = [
        MagicMock(finish_reason="content_filter", message=MagicMock(content="", refusal=None))
    ]

    with patch("openai.OpenAI", return_value=mock_openai):
        content, error = llm_judge.call_public_llm("Judge this response")

    assert content is None
    assert error is not None and "declined the request" in error


def test_call_public_llm_uses_production_gpt5_payload_without_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify call_public_llm formats gpt-5 payload with max_completion_tokens and no temperature."""
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("SKILL_EVAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value.choices = [MagicMock(message=MagicMock(content="Done"))]

    with patch("openai.OpenAI", return_value=mock_openai):
        content, error = llm_judge.call_public_llm("Judge this response", max_tokens=4096, temperature=0.0)

    assert (content, error) == ("Done", None)
    call_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_completion_tokens"] == REASONING_MAX_COMPLETION_TOKENS
    assert "temperature" not in call_kwargs


@pytest.mark.parametrize(
    ("judge_name", "valid_response"),
    [
        (
            "judge_accuracy",
            json.dumps(
                {
                    "criteria": {
                        "ACTION_CORRECT": True,
                        "FACTUALLY_ACCURATE": True,
                        "TASK_ADDRESSED": True,
                        "ACTIONABLE": True,
                        "FORMAT_FOLLOWED": True,
                    },
                    "score": 1.0,
                    "reason": "recovered",
                }
            ),
        ),
        (
            "judge_goal_accuracy",
            json.dumps({"achieved": True, "score": 1.0, "reason": "recovered"}),
        ),
    ],
)
def test_shared_structured_judges_retry_empty_sdk_response(
    monkeypatch: pytest.MonkeyPatch,
    judge_name: str,
    valid_response: str,
) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        MagicMock(choices=[MagicMock(message=MagicMock(content=""))]),
        MagicMock(choices=[MagicMock(message=MagicMock(content=valid_response))]),
    ]

    with patch("openai.OpenAI", return_value=mock_openai):
        result = getattr(llm_judge, judge_name)("question", "ground truth", "agent response")

    assert result["score"] == 1.0
    assert mock_openai.chat.completions.create.call_count == 2
    calls = mock_openai.chat.completions.create.call_args_list
    assert [call.kwargs["max_tokens"] for call in calls] == [llm_judge.STRUCTURED_JUDGE_MAX_TOKENS] * 2
    assert "previous reply could not be parsed or validated" in calls[1].kwargs["messages"][1]["content"]


def test_shared_structured_judge_does_not_retry_sdk_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = RuntimeError("transport unavailable")

    with patch("openai.OpenAI", return_value=mock_openai):
        result = llm_judge.judge_accuracy("question", "ground truth", "agent response")

    assert result["score"] is None
    assert result["status"] == "error"
    assert mock_openai.chat.completions.create.call_count == 1


@pytest.mark.parametrize(
    ("provider", "request_url"),
    [
        ("nv_build", llm_judge.NVIDIA_BUILD_CHAT_URL),
        ("openai", "https://openai-compatible.example/v1/chat/completions"),
    ],
)
def test_non_native_gpt5_requests_keep_max_tokens(provider: str, request_url: str) -> None:
    payload = llm_judge._chat_completion_payload(
        model=CHAT_DEFAULT_OPENAI,
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.0,
        provider=provider,
        request_url=request_url,
    )

    assert payload["max_tokens"] == REASONING_MAX_COMPLETION_TOKENS
    assert "max_completion_tokens" not in payload
    assert "temperature" not in payload


def test_native_openai_non_gpt5_keeps_max_tokens() -> None:
    payload = llm_judge._chat_completion_payload(
        model="gpt-4.1-mini",
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.0,
        provider="openai",
        request_url=llm_judge.OPENAI_CHAT_URL,
    )

    assert payload["max_tokens"] == 321
    assert payload["temperature"] == 0.0
    assert "max_completion_tokens" not in payload


def test_completion_token_payload_resolves_provider_and_url_when_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.delenv("SKILL_EVAL_LLM_BASE_URL", raising=False)

    payload = llm_judge._chat_completion_payload(
        model=CHAT_DEFAULT_OPENAI,
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.0,
    )

    assert payload["max_completion_tokens"] == REASONING_MAX_COMPLETION_TOKENS
    assert "max_tokens" not in payload
    assert "temperature" not in payload


def _judge_token_key(provider: str, request_url: str) -> str:
    payload = llm_judge._chat_completion_payload(
        model=CHAT_DEFAULT_OPENAI,
        prompt="Judge this response",
        max_tokens=321,
        temperature=0.0,
        provider=provider,
        request_url=request_url,
    )
    (token_key,) = {"max_tokens", "max_completion_tokens"} & payload.keys()
    return token_key


@pytest.mark.parametrize(
    "request_url",
    [
        "https://api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions/",
        "HTTPS://API.OPENAI.COM/v1/chat/completions",
        "https://api.openai.com:443/v1/chat/completions",
    ],
)
def test_native_openai_completion_token_url_accepts_only_canonical_variants(request_url: str) -> None:
    assert _judge_token_key("OPENAI", request_url) == "max_completion_tokens"


@pytest.mark.parametrize(
    ("provider", "request_url"),
    [
        ("nv_build", "https://api.openai.com/v1/chat/completions"),
        ("openai-compatible", "https://api.openai.com/v1/chat/completions"),
        ("openai", "http://api.openai.com/v1/chat/completions"),
        ("openai", "https://api.openai.com.evil.example/v1/chat/completions"),
        ("openai", "https://user@api.openai.com/v1/chat/completions"),
        ("openai", "https://api.openai.com/v1/chat/completions?route=proxy"),
        ("openai", "https://api.openai.com/v1/chat/completions?"),
        ("openai", "https://api.openai.com/v1/chat/completions#fragment"),
        ("openai", "https://api.openai.com/v1/chat/completions#"),
        ("openai", "https://api.openai.com/v1/chat/completions;proxy"),
        ("openai", "https://api.openai.com/v1/chat/completions;"),
        ("openai", "https://api.openai.com/v1/chat/completionsbeta"),
        ("openai", "https://api.openai.com:444/v1/chat/completions"),
        ("openai", "https://api.openai.com:/v1/chat/completions"),
        ("openai", "https://api.openai.com:invalid/v1/chat/completions"),
        ("openai", "https://api.openai.com\r/v1/chat/completions"),
        ("openai", "https://api.openai.com\n/v1/chat/completions"),
        ("openai", "https://api.openai.com\t/v1/chat/completions"),
        ("openai", " https://api.openai.com/v1/chat/completions"),
        ("openai", "https://api.openai.com/v1/chat/completions "),
    ],
)
def test_deceptive_openai_urls_keep_max_tokens(provider: str, request_url: str) -> None:
    assert _judge_token_key(provider, request_url) == "max_tokens"


@pytest.mark.parametrize(
    ("judge_name", "call_args", "expected_schema_name", "valid_response"),
    [
        (
            "judge_accuracy",
            ("question", "ground truth", "agent response"),
            "accuracy_judgment",
            json.dumps(
                {
                    "criteria": {
                        "ACTION_CORRECT": True,
                        "FACTUALLY_ACCURATE": True,
                        "TASK_ADDRESSED": True,
                        "ACTIONABLE": True,
                        "FORMAT_FOLLOWED": True,
                    },
                    "score": 1.0,
                    "reason": "all good",
                }
            ),
        ),
        (
            "judge_goal_accuracy",
            ("question", "ground truth", "agent response"),
            "goal_accuracy_judgment",
            json.dumps(
                {
                    "user_goal": "do x",
                    "end_state": "did x",
                    "achieved": True,
                    "score": 1.0,
                    "reason": "achieved",
                }
            ),
        ),
        (
            "judge_behavior_check",
            ("conversation", ["behavior 1"]),
            "behavior_check_judgment",
            json.dumps(
                {
                    "results": [{"step": 1, "passed": True, "reason": "observed"}],
                    "score": 1.0,
                    "summary": "observed",
                }
            ),
        ),
    ],
)
def test_structured_judges_pass_openai_response_format_schema(
    monkeypatch: pytest.MonkeyPatch,
    judge_name: str,
    call_args: tuple,
    expected_schema_name: str,
    valid_response: str,
) -> None:
    """Verify OpenAI/compatible judge calls pass strict json_schema in both shared judge and template."""
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.delenv("SKILL_EVAL_LLM_MODEL", raising=False)

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=valid_response))]
    )
    with patch("openai.OpenAI", return_value=mock_openai):
        result = getattr(llm_judge, judge_name)(*call_args)

    assert result["score"] == 1.0
    sdk_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert "response_format" in sdk_kwargs
    rf = sdk_kwargs["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == expected_schema_name
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"]["type"] == "object"
    assert rf["json_schema"]["schema"]["additionalProperties"] is False

    # Verify Harbor template parity on the HTTP boundary
    eval_template = load_harbor_eval_template("harbor_template_eval_slice1")
    captured_requests: list[dict] = []
    resp = MockUrllibResponse({"choices": [{"message": {"content": valid_response}}]})

    monkeypatch.setattr(
        eval_template.urllib.request,
        "urlopen",
        lambda req, **_: captured_requests.append(json.loads(req.data)) or resp,
    )
    template_result = getattr(eval_template, judge_name)(*call_args)
    assert template_result["score"] == 1.0
    assert len(captured_requests) == 1
    assert captured_requests[0]["response_format"] == rf


def test_structured_judges_pass_anthropic_output_config_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Anthropic judge calls pass output_config.format.json_schema instead of response_format."""
    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "all good",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    mock_anthropic = MagicMock()
    mock_block = MagicMock()
    mock_block.type = "text"
    mock_block.text = valid_response
    mock_anthropic.messages.create.return_value = MagicMock(content=[mock_block])

    with patch("anthropic.Anthropic", return_value=mock_anthropic):
        result = llm_judge.judge_accuracy("question", "ground truth", "agent response")

    assert result["score"] == 1.0
    anth_kwargs = mock_anthropic.messages.create.call_args.kwargs
    assert "response_format" not in anth_kwargs
    assert "output_config" in anth_kwargs
    assert anth_kwargs["output_config"]["format"]["type"] == "json_schema"
    assert anth_kwargs["output_config"]["format"]["schema"] == llm_judge.ACCURACY_JSON_SCHEMA

    eval_template = load_harbor_eval_template("harbor_template_eval_anth")
    captured_requests: list[dict] = []
    anth_resp = MockUrllibResponse({"content": [{"type": "text", "text": valid_response}]})

    monkeypatch.setattr(
        eval_template.urllib.request,
        "urlopen",
        lambda req, **_: captured_requests.append(json.loads(req.data)) or anth_resp,
    )
    template_result = eval_template.judge_accuracy("question", "ground truth", "agent response")
    assert template_result["score"] == 1.0
    assert "response_format" not in captured_requests[0]
    assert captured_requests[0]["output_config"] == anth_kwargs["output_config"]


def test_accuracy_and_behavior_prompts_use_boolean_instructions() -> None:
    """Verify judge prompts do not instruct 'YES or NO' strings when schema requires booleans."""
    assert "YES or NO" not in llm_judge.ACCURACY_PROMPT
    assert "YES (observed) or NO" not in llm_judge.BEHAVIOR_CHECK_PROMPT


@pytest.fixture(autouse=True)
def _clear_schema_unsupported_targets():
    from skillevaluator.inference import client as inference_client

    target_set = getattr(inference_client, "_SCHEMA_UNSUPPORTED_TARGETS", None)
    if isinstance(target_set, set):
        target_set.clear()
    yield
    if isinstance(target_set, set):
        target_set.clear()


@pytest.mark.parametrize("status_code", [400, 422])
def test_client_and_template_downgrade_on_400_422_and_memoize_across_calls(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """Verify HTTP 400/422 on schema calls downgrades to prompt-only and memoizes the model."""
    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "downgraded ok",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "legacy-unsupported-model")

    class _BadRequestError(Exception):
        def __init__(self, code: int):
            super().__init__(f"HTTP {code}: response_format of type 'json_schema' is not supported")
            self.status_code = code

    sdk_calls: list[dict] = []

    def fake_sdk_create(**kwargs):
        sdk_calls.append(kwargs)
        if "response_format" in kwargs:
            raise _BadRequestError(status_code)
        return MagicMock(choices=[MagicMock(message=MagicMock(content=valid_response))])

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = fake_sdk_create

    with patch("openai.OpenAI", return_value=mock_openai):
        # Call 1: tries with response_format -> gets 400/422 -> retries without response_format -> succeeds
        res1 = llm_judge.judge_accuracy("q1", "gt1", "ans1")
        # Call 2: memoized! Should skip response_format on first attempt (only 1 SDK call for Call 2)
        res2 = llm_judge.judge_accuracy("q2", "gt2", "ans2")

    assert res1["score"] == 1.0
    assert res2["score"] == 1.0
    assert len(sdk_calls) == 3
    assert "response_format" in sdk_calls[0]
    assert "response_format" not in sdk_calls[1]
    assert "response_format" not in sdk_calls[2]

    # Verify Harbor template parity for 400/422 downgrade + memoization
    eval_template = load_harbor_eval_template(f"harbor_template_eval_{status_code}")
    http_requests: list[dict] = []
    ok_resp = MockUrllibResponse({"choices": [{"message": {"content": valid_response}}]})

    def fake_urlopen(req, **_):
        payload = json.loads(req.data)
        http_requests.append(payload)
        if "response_format" in payload:
            raise urllib.error.HTTPError(
                req.full_url,
                status_code,
                "Bad Request",
                email.message.Message(),
                io.BytesIO(b'{"error": "json_schema not supported"}'),
            )
        return ok_resp

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)
    tres1 = eval_template.judge_accuracy("q1", "gt1", "ans1")
    tres2 = eval_template.judge_accuracy("q2", "gt2", "ans2")

    assert tres1["score"] == 1.0
    assert tres2["score"] == 1.0
    assert len(http_requests) == 3
    assert "response_format" in http_requests[0]
    assert "response_format" not in http_requests[1]
    assert "response_format" not in http_requests[2]


@pytest.mark.parametrize(
    ("message", "param", "expected"),
    [
        # DeepSeek rejects response_format json_schema with this wording and no "param".
        ("This response_format type is unavailable now", None, True),
        ("This response_format type is unavailable now", "response_format", True),
        ("structured outputs are unavailable on this endpoint", None, True),
        # "unavailable" on its own is an availability problem, not a schema rejection.
        ("The model is currently unavailable, please retry", None, False),
        ("Service unavailable", None, False),
    ],
)
def test_message_rejects_schema_option_recognizes_unavailable(
    message: str,
    param: str | None,
    expected: bool,
) -> None:
    """Verify an 'unavailable' schema option is a rejection in both the client and the Harbor template."""
    from skillevaluator.inference import client as inference_client

    assert inference_client._message_rejects_schema_option(message, param) is expected
    eval_template = load_harbor_eval_template("harbor_template_eval_unavailable")
    assert eval_template._message_rejects_schema_option(message, param) is expected


def test_deepseek_unavailable_response_format_is_a_schema_error() -> None:
    """Verify DeepSeek's 400 body downgrades the judge in both the client and the Harbor template."""
    from skillevaluator.inference import client as inference_client

    body = {
        "error": {
            "message": "This response_format type is unavailable now",
            "type": "invalid_request_error",
            "param": None,
            "code": "invalid_request_error",
        }
    }

    class _BadRequestError(Exception):
        def __init__(self) -> None:
            super().__init__("Error code: 400")
            self.status_code = 400
            self.body = body

    assert inference_client._is_schema_unsupported_error(_BadRequestError()) is True

    eval_template = load_harbor_eval_template("harbor_template_eval_deepseek")
    http_error = urllib.error.HTTPError(
        "https://api.deepseek.com/v1/chat/completions",
        400,
        "Bad Request",
        email.message.Message(),
        io.BytesIO(json.dumps(body).encode()),
    )
    assert eval_template._is_schema_unsupported_http_error(http_error) is True


def test_transient_429_preserves_schema_and_does_not_memoize_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 429 retries with backoff while keeping response_format intact."""
    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "retried 429 with schema",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_BASE_DELAY", "0.0")
    monkeypatch.setattr("time.sleep", lambda _s: None)

    class _RateLimitError(Exception):
        status_code = 429

    sdk_calls: list[dict] = []

    def fake_sdk_create(**kwargs):
        sdk_calls.append(kwargs)
        if len(sdk_calls) == 1:
            raise _RateLimitError("rate limited")
        return MagicMock(choices=[MagicMock(message=MagicMock(content=valid_response))])

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = fake_sdk_create

    with patch("openai.OpenAI", return_value=mock_openai):
        res = llm_judge.judge_accuracy("q", "gt", "ans")

    assert res["score"] == 1.0
    assert len(sdk_calls) == 2
    assert "response_format" in sdk_calls[0]
    assert "response_format" in sdk_calls[1]


def test_template_model_fallback_isolates_schema_memoization_per_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify memoizing primary-model as schema-unsupported does not strip schema from fallback-model."""
    import io
    import urllib.error

    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "fallback model with schema",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://openai-compatible.example/v1")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "old-primary-model")
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_MODELS", "modern-fallback-model")

    eval_template = load_harbor_eval_template("harbor_template_eval_fallback_iso")
    http_requests: list[dict] = []
    ok_resp = MockUrllibResponse({"choices": [{"message": {"content": valid_response}}]})

    def fake_urlopen(req, **_):
        payload = json.loads(req.data)
        http_requests.append(payload)
        if payload["model"] == "old-primary-model":
            if "response_format" in payload:
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    email.message.Message(),
                    io.BytesIO(b'{"error": "json_schema not supported"}'),
                )
            raise urllib.error.HTTPError(
                req.full_url,
                404,
                "Not Found",
                email.message.Message(),
                io.BytesIO(b'{"error": "model not found"}'),
            )
        return ok_resp

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)
    res = eval_template.judge_accuracy("q", "gt", "ans")
    assert res["score"] == 1.0
    assert [r["model"] for r in http_requests] == [
        "old-primary-model",
        "old-primary-model",
        "modern-fallback-model",
    ]
    assert "response_format" in http_requests[0]
    assert "response_format" not in http_requests[1]
    assert "response_format" in http_requests[2]


def test_reasoning_token_exhaustion_missing_message_retries_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing 'message' or message=None on finish_reason='length' is treated as empty content."""
    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "recovered from missing message",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = [
        MagicMock(choices=[MagicMock(message=None)]),
        MagicMock(choices=[MagicMock(message=MagicMock(content=valid_response))]),
    ]
    with patch("openai.OpenAI", return_value=mock_openai):
        res = llm_judge.judge_accuracy("q", "gt", "ans")
    assert res["score"] == 1.0

    eval_template = load_harbor_eval_template("harbor_template_eval_missing_msg")
    responses = iter(
        [
            MockUrllibResponse({"choices": [{"finish_reason": "length", "index": 0, "message": None}]}),
            MockUrllibResponse(
                {"choices": [{"finish_reason": "stop", "index": 0, "message": {"content": valid_response}}]}
            ),
        ]
    )

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", lambda _req, **_: next(responses))
    tres = eval_template.judge_accuracy("q", "gt", "ans")
    assert tres["score"] == 1.0


def test_persistent_400_after_schema_downgrade_fails_fast_without_infinite_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify if downgraded prompt-only call also returns HTTP 400, it fails fast after 2 calls."""
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-secret-key-9999999")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "broken-model")

    class _BadRequestError(Exception):
        status_code = 400

    sdk_calls: list[dict] = []

    def fake_sdk_create(**kwargs):
        sdk_calls.append(kwargs)
        if "response_format" in kwargs:
            raise _BadRequestError("response_format is not supported; echoed test-secret-key-9999999")
        raise _BadRequestError("HTTP 400 echoed test-secret-key-9999999")

    mock_openai = MagicMock()
    mock_openai.chat.completions.create.side_effect = fake_sdk_create

    with patch("openai.OpenAI", return_value=mock_openai):
        res = llm_judge.judge_accuracy("q", "gt", "ans")

    assert res["score"] is None
    assert res["status"] == "error"
    assert "test-secret-key-9999999" not in res["reason"]
    assert "[REDACTED]" in res["reason"]
    assert len(sdk_calls) == 2
    assert "response_format" in sdk_calls[0]
    assert "response_format" not in sdk_calls[1]


@pytest.mark.parametrize(
    "schema_error",
    ["output_config: Extra inputs are not permitted", "output_config.format is not supported"],
)
def test_anthropic_downgrades_on_400_and_memoizes_across_calls(
    monkeypatch: pytest.MonkeyPatch, schema_error: str
) -> None:
    """Verify Anthropic provider downgrades output_config on HTTP 400 and memoizes across calls."""
    import io
    import urllib.error

    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "anthropic downgraded ok",
        }
    )
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "claude-3-haiku-20240307")

    class _BadRequestError(Exception):
        status_code = 400

    anth_calls: list[dict] = []

    def fake_messages_create(**kwargs):
        anth_calls.append(kwargs)
        if "output_config" in kwargs:
            raise _BadRequestError(schema_error)
        block = MagicMock()
        block.type = "text"
        block.text = valid_response
        return MagicMock(content=[block])

    mock_anthropic = MagicMock()
    mock_anthropic.messages.create.side_effect = fake_messages_create

    with patch("anthropic.Anthropic", return_value=mock_anthropic):
        res1 = llm_judge.judge_accuracy("q1", "gt1", "ans1")
        res2 = llm_judge.judge_accuracy("q2", "gt2", "ans2")

    assert res1["score"] == 1.0
    assert res2["score"] == 1.0
    assert len(anth_calls) == 3
    assert "output_config" in anth_calls[0]
    assert "output_config" not in anth_calls[1]
    assert "output_config" not in anth_calls[2]

    eval_template = load_harbor_eval_template("harbor_template_eval_anth_400")
    http_requests: list[dict] = []
    anth_resp = MockUrllibResponse({"content": [{"type": "text", "text": valid_response}]})

    def fake_urlopen(req, timeout=90):
        payload = json.loads(req.data)
        http_requests.append(payload)
        if "output_config" in payload:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                email.message.Message(),
                io.BytesIO(json.dumps({"error": schema_error}).encode()),
            )
        return anth_resp

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)
    tres1 = eval_template.judge_accuracy("q1", "gt1", "ans1")
    tres2 = eval_template.judge_accuracy("q2", "gt2", "ans2")

    assert tres1["score"] == 1.0
    assert tres2["score"] == 1.0
    assert len(http_requests) == 3
    assert "output_config" in http_requests[0]
    assert "output_config" not in http_requests[1]
    assert "output_config" not in http_requests[2]


def test_judge_schema_not_spoofed_by_transcript_containing_accuracy_tokens(monkeypatch):
    """Ensure judge_goal_accuracy and judge_behavior_check pass explicit schemas and are not spoofed by SKILL_IDENTIFIED/ACTION_CORRECT in the agent transcript."""
    import sys
    from types import SimpleNamespace

    from skillevaluator.inference import client as client_mod
    from skillevaluator.tier3.eval_core import llm_judge

    client_mod._SCHEMA_UNSUPPORTED_TARGETS.clear()
    monkeypatch.setenv("LLM_JUDGE_PROVIDER", "openai")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "google/gemini-3.8-flash")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    captured_kwargs: list[dict] = []

    class FakeCompletions:
        def create(self, **kwargs):
            captured_kwargs.append(kwargs)
            schema_name = kwargs.get("response_format", {}).get("json_schema", {}).get("name")
            if schema_name == "goal_accuracy_judgment":
                content = '{"user_goal": "g", "end_state": "e", "achieved": true, "score": 1.0, "reason": "ok"}'
            else:
                content = '{"results": [{"step": 1, "passed": true, "reason": "ok"}], "score": 1.0, "summary": "ok"}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    adversarial_transcript = "Checked SKILL_IDENTIFIED and ACTION_CORRECT in llm_judge.py"
    goal_res = llm_judge.judge_goal_accuracy("goal", "expected", adversarial_transcript)
    beh_res = llm_judge.judge_behavior_check(adversarial_transcript, ["rule"])

    assert goal_res["score"] == 1.0
    assert beh_res["score"] == 1.0
    assert captured_kwargs[0]["response_format"]["json_schema"]["name"] == "goal_accuracy_judgment"
    assert captured_kwargs[1]["response_format"]["json_schema"]["name"] == "behavior_check_judgment"


def test_schema_builders_and_downgrade_warning_log(monkeypatch, caplog):
    """Verify _build_openai_response_format, _build_anthropic_output_config, and warning log on 400 downgrade."""
    import logging
    import sys
    from types import SimpleNamespace

    from skillevaluator.inference import client as client_mod
    from skillevaluator.tier3.eval_core import llm_judge

    assert client_mod._build_openai_response_format({"type": "object"}, "my_schema") == {
        "type": "json_schema",
        "json_schema": {
            "name": "my_schema",
            "strict": True,
            "schema": {"type": "object"},
        },
    }
    assert client_mod._build_anthropic_output_config({"type": "object"}) == {
        "format": {
            "type": "json_schema",
            "schema": {"type": "object"},
        }
    }

    client_mod._SCHEMA_UNSUPPORTED_TARGETS.clear()
    monkeypatch.setenv("LLM_JUDGE_PROVIDER", "openai")
    monkeypatch.setenv("LLM_JUDGE_MODEL", "legacy/model-400")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    valid_response = json.dumps(
        {
            "criteria": {
                "ACTION_CORRECT": True,
                "FACTUALLY_ACCURATE": True,
                "TASK_ADDRESSED": True,
                "ACTIONABLE": True,
                "FORMAT_FOLLOWED": True,
            },
            "score": 1.0,
            "reason": "ok",
        }
    )

    class FakeBadRequestError(Exception):
        def __init__(self, message: str):
            super().__init__(message)
            self.status_code = 400

    class FakeCompletions:
        def create(self, **kwargs):
            if "response_format" in kwargs:
                raise FakeBadRequestError("400 response_format not supported")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=valid_response))])

    class FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    with caplog.at_level(logging.WARNING):
        res = llm_judge.judge_accuracy("q", "gt", "ans")

    assert res["score"] == 1.0
    assert any("Structured output schema unsupported" in rec.message for rec in caplog.records)


@pytest.mark.parametrize(
    "error_message",
    [
        "context_length_exceeded: maximum context length is 8192 tokens",
        "Invalid parameter: max_tokens. response_format is supported for this model.",
        "response_format is supported but max_tokens is not allowed",
    ],
)
def test_unrelated_400_does_not_disable_schema_flags(error_message: str) -> None:
    """An unrelated bad parameter must not disable schema even when the error mentions it."""
    import httpx
    import openai

    from skillevaluator.inference import client as client_mod
    from skillevaluator.inference.client import LLMClient

    client_mod._SCHEMA_UNSUPPORTED_TARGETS.clear()
    schema_flags_sent: list[bool] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read())
        schema_flags_sent.append("response_format" in payload)
        if len(schema_flags_sent) <= 2:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": error_message,
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "criteria": {
                                        "ACTION_CORRECT": True,
                                        "FACTUALLY_ACCURATE": True,
                                        "TASK_ADDRESSED": True,
                                        "ACTIONABLE": True,
                                        "FORMAT_FOLLOWED": True,
                                    },
                                    "score": 1.0,
                                    "reason": "ok",
                                }
                            )
                        }
                    }
                ]
            },
        )

    client = LLMClient(
        model="gpt-5.6-sol",
        base_url="https://api.openai.com/v1",
        api_key="test-openai-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
    )

    with pytest.raises(openai.BadRequestError):
        client.completions("sys", "oversized_1", response_schema={"type": "object"})

    with pytest.raises(openai.BadRequestError):
        client.completions("sys", "oversized_2", response_schema={"type": "object"})

    res = client.completions("sys", "valid_3", response_schema={"type": "object"})
    assert res

    assert schema_flags_sent == [True, True, True]
    assert len(client_mod._SCHEMA_UNSUPPORTED_TARGETS) == 0


def test_schema_downgrade_memoized_only_on_confirmed_success() -> None:
    """Verify target is only memoized into _SCHEMA_UNSUPPORTED_TARGETS when fallback succeeds."""
    import httpx
    import openai

    from skillevaluator.inference import client as client_mod
    from skillevaluator.inference.client import LLMClient

    client_mod._SCHEMA_UNSUPPORTED_TARGETS.clear()
    target_key = ("openai", "https://api.openai.com/v1", "gpt-5.6-sol")

    calls_a: list[bool] = []

    def mock_handler_failure(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read())
        calls_a.append("response_format" in payload)
        if "response_format" in payload:
            return httpx.Response(400, json={"error": {"message": "response_format is not supported"}})
        return httpx.Response(500, json={"error": {"message": "Internal server error"}})

    client_a = LLMClient(
        model="gpt-5.6-sol",
        base_url="https://api.openai.com/v1",
        api_key="test-openai-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock_handler_failure)),
    )

    with pytest.raises(openai.InternalServerError):
        client_a.completions("sys", "prompt", response_schema={"type": "object"})

    assert calls_a == [True, False]
    assert target_key not in client_mod._SCHEMA_UNSUPPORTED_TARGETS

    calls_b: list[bool] = []

    def mock_handler_success(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read())
        calls_b.append("response_format" in payload)
        if "response_format" in payload:
            return httpx.Response(400, json={"error": {"message": "response_format is not supported"}})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    client_b = LLMClient(
        model="gpt-5.6-sol",
        base_url="https://api.openai.com/v1",
        api_key="test-openai-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock_handler_success)),
    )

    res = client_b.completions("sys", "prompt", response_schema={"type": "object"})
    assert res == "ok"
    assert calls_b == [True, False]
    assert target_key in client_mod._SCHEMA_UNSUPPORTED_TARGETS


@pytest.mark.parametrize(
    "error_message",
    [
        "context_length_exceeded",
        "Invalid parameter: max_tokens. response_format is supported for this model.",
        "response_format is supported but max_tokens is not allowed",
    ],
)
def test_harbor_eval_template_unrelated_400_does_not_disable_schema(
    monkeypatch: pytest.MonkeyPatch, error_message: str
) -> None:
    """Verify template eval.py does not treat unrelated 400 as schema capability failure."""
    eval_template = load_harbor_eval_template("harbor_template_eval_unrelated_400")

    eval_template._SCHEMA_UNSUPPORTED_TARGETS.clear()
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-fake")

    http_requests: list[dict] = []
    ok_resp = MockUrllibResponse(
        {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "criteria": {
                                    "ACTION_CORRECT": True,
                                    "FACTUALLY_ACCURATE": True,
                                    "TASK_ADDRESSED": True,
                                    "ACTIONABLE": True,
                                    "FORMAT_FOLLOWED": True,
                                },
                                "score": 1.0,
                                "reason": "ok",
                            }
                        )
                    }
                }
            ]
        }
    )

    call_count = 0

    def fake_urlopen(req, timeout=90):
        nonlocal call_count
        call_count += 1
        payload = json.loads(req.data)
        http_requests.append(payload)
        if call_count == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                email.message.Message(),
                io.BytesIO(json.dumps({"error": {"message": error_message}}).encode()),
            )
        return ok_resp

    monkeypatch.setattr(eval_template.urllib.request, "urlopen", fake_urlopen)

    res1 = eval_template.judge_accuracy("q1", "gt1", "ans1")
    assert res1["status"] == "error"
    assert res1["score"] is None
    assert len(http_requests) == 1
    assert "response_format" in http_requests[0]
    assert len(eval_template._SCHEMA_UNSUPPORTED_TARGETS) == 0

    res2 = eval_template.judge_accuracy("q2", "gt2", "ans2")
    assert res2["score"] == 1.0
    assert len(http_requests) == 2
    assert "response_format" in http_requests[1]
    assert len(eval_template._SCHEMA_UNSUPPORTED_TARGETS) == 0


@pytest.mark.parametrize(
    "message",
    [
        "Unrecognized request argument supplied: response_format",
        "response_format is an unknown parameter",
        "output_config.format is an unexpected argument",
        "tool_choice is not supported with this model",
    ],
)
def test_schema_rejection_grammar_accepts_direct_option_errors(message: str) -> None:
    """Verify structured schema rejection regex matches direct option error messages."""
    from skillevaluator.inference import client as client_mod

    eval_template = load_harbor_eval_template("harbor_template_eval_rejection_grammar")
    assert client_mod._message_rejects_schema_option(message)
    assert eval_template._message_rejects_schema_option(message)


def test_application_inference_profile_request_sends_no_temperature() -> None:
    """#919: Bedrock rejects temperature for Claude Opus 5.5 behind an application inference profile."""
    from skillevaluator.inference.client import _temperature_kwargs

    arn = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6"
    assert _temperature_kwargs(arn, 0.0) == {}
    assert _temperature_kwargs("claude-3-5-sonnet-20241022", 0.0) == {"temperature": 0.0}
    # A gateway catalog ID that only contains the same words keeps the requested temperature.
    assert _temperature_kwargs("openai/application-inference-profile/team-model", 0.2) == {"temperature": 0.2}


@pytest.mark.parametrize(
    ("policy", "override"),
    [("append", "primary"), (" Replace ", "primary"), ("append", " \t ")],
    ids=["append", "replace", "blank-override"],
)
def test_host_judge_tries_only_distinct_configured_models_on_missing_model(monkeypatch, policy, override):
    import httpx
    import openai

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_JUDGE_MODEL", override)
    monkeypatch.setenv("SKILL_EVAL_JUDGE_MODEL", "lower-priority")
    primary = override.strip() or "lower-priority"
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_MODELS", f"{primary}, backup, backup, last")
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_POLICY", policy)
    missing = openai.NotFoundError(
        "model not found",
        response=httpx.Response(404, request=httpx.Request("POST", "https://example.test/")),
        body={"code": "model_not_found"},
    )
    with patch("openai.OpenAI") as sdk:
        create = sdk.return_value.chat.completions.create
        reply = MagicMock()
        reply.choices = [MagicMock(finish_reason="stop", message=MagicMock(content="result", refusal=None))]
        create.side_effect = [missing, missing, reply]
        assert llm_judge.call_public_llm("prompt") == ("result", None)
        assert [call.kwargs["model"] for call in create.call_args_list] == [primary, "backup", "last"]
        create.reset_mock()
        create.side_effect = missing
        content, error = llm_judge.call_public_llm("prompt", model=" explicit ", allow_model_fallback=False)
        assert content is None and "model not found" in error
        assert [call.kwargs["model"] for call in create.call_args_list] == ["explicit"]


@pytest.mark.parametrize(
    ("provider", "status", "error", "expected_models"),
    [
        ("openai", 401, {"message": "Invalid API key"}, ["primary"]),
        ("openai", 429, {"code": "insufficient_quota", "message": "Quota exceeded"}, ["primary", "primary"]),
        ("anthropic", 404, {"type": "not_found_error", "message": "model: primary"}, ["primary", "backup"]),
        ("anthropic", 404, {"type": "not_found_error", "message": "Not found"}, ["primary"]),
        ("openai", 404, {"message": "The model `primary` does not exist."}, ["primary", "backup"]),
        ("openai", 404, {"message": "Endpoint not found."}, ["primary"]),
        (
            "openai",
            403,
            {"code": "insufficient_quota", "message": "Not allowed to access model until credits are replenished."},
            ["primary"],
        ),
        (
            "openai",
            400,
            {"code": "invalid_parameter", "param": "temperature", "message": "Invalid model parameter: temperature."},
            ["primary"],
        ),
        ("nv_build", 403, {"code": "key_model_access_denied", "message": "Access denied."}, ["primary", "backup"]),
        ("bedrock", 400, {"message": "The provided model identifier is invalid."}, ["primary", "backup"]),
        (
            "bedrock",
            403,
            {"message": "You don't have access to the model with the specified model ID."},
            ["primary", "backup"],
        ),
        ("bedrock", 403, {"message": "The service rejected the credentials."}, ["primary"]),
    ],
    ids=[
        "authentication",
        "quota",
        "anthropic-missing-model",
        "anthropic-generic-404",
        "compatible-missing-model",
        "compatible-generic-404",
        "quota-with-model-access-wording",
        "invalid-request-parameter",
        "build-model-access-code",
        "bedrock-invalid-model",
        "bedrock-model-access",
        "bedrock-generic-403",
    ],
)
def test_host_judge_falls_back_only_for_model_specific_errors(monkeypatch, provider, status, error, expected_models):
    from functools import partial

    import httpx

    from skillevaluator.inference.client import LLMClient

    sdk_http = httpx
    model_ids = {"primary": "primary", "backup": "backup"}
    if provider == "anthropic":
        import anthropic

        model_ids = {"primary": "claude-opus-5-5", "backup": "claude-opus-4-8"}
        if not issubclass(anthropic.DefaultHttpxClient, httpx.Client):
            import httpx2 as sdk_http

    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_MODELS", model_ids["backup"])
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_POLICY", "replace")
    monkeypatch.setenv("SKILL_EVAL_LLM_MAX_RETRIES", "1")
    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_BASE_DELAY", "0")
    requested = []
    choices = [{"finish_reason": "stop", "message": {"role": "assistant", "content": "result"}}]

    def respond(request):
        model = json.loads(request.content)["model"]
        requested.append(model)
        if model == model_ids["primary"]:
            return sdk_http.Response(status, json={"error": error})
        if provider == "anthropic":
            return sdk_http.Response(
                200, json={"content": [{"type": "text", "text": "result"}], "stop_reason": "end_turn"}
            )
        return sdk_http.Response(200, json={"choices": choices})

    if provider == "bedrock":
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        import litellm

        def bedrock_completion(*, model, **kwargs):
            requested.append(model.removeprefix("bedrock/"))
            if model == "bedrock/primary":
                failure = litellm.BadRequestError if status == 400 else litellm.PermissionDeniedError
                response = httpx.Response(status, request=httpx.Request("POST", "https://example.test/"))
                raise failure(error["message"], model=model, llm_provider="bedrock", response=response)
            return litellm.ModelResponse(choices=choices)

        monkeypatch.setattr(litellm, "completion", bedrock_completion)
    with sdk_http.Client(transport=sdk_http.MockTransport(respond)) as transport:
        monkeypatch.setattr("skillevaluator.inference.client.LLMClient", partial(LLMClient, http_client=transport))
        content, detail = llm_judge.call_public_llm("prompt", model=model_ids["primary"])
    assert requested == [model_ids[name] for name in expected_models]
    if expected_models[-1] == "backup":
        assert (content, detail) == ("result", None)
    else:
        assert content is None and error["message"] in detail


@pytest.mark.parametrize(
    ("policy", "expect_target"), [("", True), ("append", True), (" Replace ", False), ("other", None)]
)
def test_host_judge_native_claude_respects_fallback_policy(monkeypatch, policy, expect_target):
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("LLM_JUDGE_FALLBACK_POLICY", policy)
    with patch("anthropic.Anthropic") as sdk:
        create = sdk.return_value.messages.create
        if expect_target is None:
            assert llm_judge.call_public_llm("prompt") == (None, "LLM_JUDGE_FALLBACK_POLICY must be append or replace")
            sdk.assert_not_called()
            return
        create.return_value.content = [MagicMock(type="text", text="result")]
        create.return_value.stop_reason = "end_turn"
        assert llm_judge.call_public_llm("prompt", model="claude-opus-5-5") == ("result", None)
        request = create.call_args.kwargs
        assert ("fallbacks" in request.get("extra_body", {})) == expect_target
        assert ("anthropic-beta" in request.get("extra_headers", {})) == expect_target
