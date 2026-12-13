# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AI/ML API provider: fixed endpoint, own credential, and no credential leaks."""

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner

from skillevaluator import model_catalog
from skillevaluator.inference.client import LLMClient
from skillevaluator.inference.diagnostics import safe_llm_labels
from skillevaluator.model_catalog import fetch_model_records, select_catalog_models
from skillevaluator.provider_config import (
    AIMLAPI_BASE_URL,
    ProviderConfigurationError,
    resolve_embedding_provider,
    resolve_llm_provider,
)
from skillevaluator.validators.security import _skillspector_provider_env

_KEY = "aimlapi-test-key"


def test_aimlapi_resolves_fixed_endpoint_and_own_credential() -> None:
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY})

    assert config.provider == "aimlapi"
    assert config.base_url == "https://api.aimlapi.com/v1" == AIMLAPI_BASE_URL
    assert config.api_key == _KEY
    assert config.model == "openai/gpt-6.1-sol"
    assert config.litellm_model == "openai/openai/gpt-6.1-sol"
    assert config.child_environment() == {"AIMLAPI_API_KEY": _KEY}


def test_aimlapi_ignores_endpoint_overrides_so_the_key_stays_on_its_host() -> None:
    env = {
        "SKILL_EVAL_LLM_PROVIDER": "aimlapi",
        "AIMLAPI_API_KEY": _KEY,
        "SKILL_EVAL_LLM_BASE_URL": "https://evil.example/v1",
        "OPENAI_BASE_URL": "https://api.aimlapi.com.evil.example/v1",
        "SKILL_EVAL_EMBEDDING_BASE_URL": "https://evil.example/v1",
    }

    assert resolve_llm_provider(env).base_url == AIMLAPI_BASE_URL
    assert resolve_embedding_provider(env).base_url == AIMLAPI_BASE_URL


def test_aimlapi_requires_its_own_key_and_never_borrows_another() -> None:
    with pytest.raises(ProviderConfigurationError, match="AIMLAPI_API_KEY is required"):
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "aimlapi",
                "OPENAI_API_KEY": "openai-key",
                "SKILL_EVAL_LLM_API_KEY": "gateway-key",
            }
        )


def test_aimlapi_embedding_defaults_and_model_override() -> None:
    env = {"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY}
    assert resolve_embedding_provider(env).model == "text-embedding-3-small"

    env["SKILL_EVAL_EMBEDDING_MODEL"] = "openai/text-embedding-3-large"
    config = resolve_embedding_provider(env)
    assert (config.model, config.base_url, config.api_key) == (
        "openai/text-embedding-3-large",
        AIMLAPI_BASE_URL,
        _KEY,
    )


def test_aimlapi_model_override_is_kept() -> None:
    config = resolve_llm_provider(
        {"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY, "SKILL_EVAL_LLM_MODEL": "openai/gpt-5.4-mini"}
    )
    assert config.model == "openai/gpt-5.4-mini"


def test_aimlapi_label_is_reportable() -> None:
    assert safe_llm_labels("aimlapi", "openai/gpt-6.1-sol") == ("aimlapi", "openai/gpt-6.1-sol")


def test_aimlapi_catalog_request_goes_only_to_aimlapi_host(monkeypatch) -> None:
    seen: list[tuple[str, str | None]] = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            raw = json.dumps({"data": [{"id": "openai/gpt-6.1-sol", "type": "openai/chat-completions"}]}).encode()
            return raw if size < 0 else raw[:size]

    def fake_urlopen(request, *, timeout):
        seen.append((request.full_url, request.get_header("Authorization")))
        return _Response()

    monkeypatch.setattr(model_catalog, "urlopen", fake_urlopen)
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY})

    records = fetch_model_records(config)

    assert [record.id for record in records] == ["openai/gpt-6.1-sol"]
    assert seen == [("https://api.aimlapi.com/v1/models", f"Bearer {_KEY}")]


def test_aimlapi_chat_key_is_sent_to_api_host_and_dropped_on_cross_host_redirect(monkeypatch) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(307, headers={"Location": "https://evil.example/v1/chat/completions"})
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "openai/gpt-6.1-sol",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    for name in ("SKILL_EVAL_LLM_BASE_URL", "OPENAI_BASE_URL", "SKILL_EVAL_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", _KEY)
    http_client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    client = LLMClient(http_client=http_client, max_retries=0)

    client.chat([{"role": "user", "content": "hi"}])

    assert client.provider == "aimlapi"
    first, redirected = requests
    assert (first.url.scheme, first.url.host, first.url.path) == ("https", "api.aimlapi.com", "/v1/chat/completions")
    assert first.headers["Authorization"] == f"Bearer {_KEY}"
    assert redirected.url.host == "evil.example"
    assert "authorization" not in {name.lower() for name in redirected.headers}
    assert _KEY not in str(redirected.headers)
    assert not any(name.lower().startswith("x-aimlapi") for request in requests for name in request.headers)


@pytest.mark.parametrize("copy_client", [False, True], ids=["original", "copied"])
def test_aimlapi_requests_ignore_ambient_openai_headers(monkeypatch, copy_client: bool) -> None:
    from skillevaluator.embedding.client import EmbeddingClient

    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "openai/text-embedding-3-small",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "openai/gpt-6.1-sol",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            },
        )

    for name in ("SKILL_EVAL_LLM_BASE_URL", "OPENAI_BASE_URL", "SKILL_EVAL_LLM_MODEL", "SKILL_EVAL_EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("SKILL_EVAL_EMBEDDING_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", _KEY)
    monkeypatch.setenv("OPENAI_ORG_ID", "org-openai")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-openai")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Legacy-Route: openai-default\nAuthorization: Bearer openai-test-key")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        llm = LLMClient(http_client=http_client, max_retries=0)
        embedding = EmbeddingClient(http_client=http_client, max_retries=0)
        if copy_client:
            llm._client = llm._get_client().with_options(timeout=5)
            embedding._client = embedding._get_client().with_options(timeout=5)
        llm.chat([{"role": "user", "content": "hi"}])
        embedding.embed(["hi"])

    assert [request.url.path for request in requests] == ["/v1/chat/completions", "/v1/embeddings"]
    for request in requests:
        assert request.url.host == "api.aimlapi.com"
        assert request.headers["Authorization"] == f"Bearer {_KEY}"
        assert "OpenAI-Organization" not in request.headers
        assert "OpenAI-Project" not in request.headers
        assert "X-Legacy-Route" not in request.headers


def test_skillspector_bridge_routes_aimlapi_through_openai_adapter(monkeypatch) -> None:
    for name in ("SKILLSPECTOR_PROVIDER", "SKILLSPECTOR_MODEL", "SKILL_EVAL_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", _KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")

    child_env, provider = _skillspector_provider_env()

    assert provider == "aimlapi"
    assert child_env["SKILLSPECTOR_PROVIDER"] == "openai"
    assert child_env["SKILLSPECTOR_MODEL"] == "openai/gpt-6.1-sol"
    assert child_env["OPENAI_API_KEY"] == _KEY
    assert child_env["OPENAI_BASE_URL"] == AIMLAPI_BASE_URL


def test_aimlapi_key_alone_does_not_select_a_provider() -> None:
    env = {"AIMLAPI_API_KEY": _KEY}

    with pytest.raises(ProviderConfigurationError):
        resolve_llm_provider(env)
    with pytest.raises(ProviderConfigurationError):
        resolve_embedding_provider(env)


@pytest.mark.parametrize(
    "env",
    [
        {"SKILL_EVAL_LLM_API_KEY": "gateway-key", "SKILL_EVAL_LLM_BASE_URL": "https://gw.test/v1"},
        {"AWS_ACCESS_KEY_ID": "aws-key", "AWS_SECRET_ACCESS_KEY": "aws-secret"},
    ],
)
def test_aimlapi_key_does_not_complete_a_setup_missing_the_provider(env: dict[str, str]) -> None:
    with pytest.raises(ProviderConfigurationError):
        resolve_llm_provider({**env, "AIMLAPI_API_KEY": _KEY})


def test_llm_checks_stay_off_by_default_with_only_an_aimlapi_key(monkeypatch) -> None:
    from skillevaluator.tier_workflows import _chat_enabled

    for name in ("SKILL_EVAL_LLM_PROVIDER", "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AIMLAPI_API_KEY", _KEY)

    assert _chat_enabled(None) is False


def test_aimlapi_catalog_keeps_only_chat_completions_records(monkeypatch) -> None:
    # A chat model can be listed first under another endpoint, so the filter
    # must run before IDs are deduplicated.
    catalog = {
        "data": [
            {"id": "openai/gpt-6.1-sol", "type": "anthropic/messages"},
            {"id": "openai/gpt-6.1-sol", "type": "openai/chat-completions"},
            {"id": "acme/video-model", "type": "internal/video-generations/submit"},
            {"id": "acme/picture-model", "type": "openai/image-generations"},
            {"id": "acme/untyped-model"},
            {"id": "acme/chat-model", "type": "openai/chat-completions"},
        ]
    }

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def read(self, size: int = -1) -> bytes:
            raw = json.dumps(catalog).encode()
            return raw if size < 0 else raw[:size]

    monkeypatch.setattr(model_catalog, "urlopen", lambda _request, **_kwargs: _Response())
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY})

    records = fetch_model_records(config)

    assert [record.id for record in records] == ["openai/gpt-6.1-sol", "acme/chat-model"]
    assert [model.id for model in select_catalog_models(config, records)] == [
        "openai/gpt-6.1-sol",
        "acme/chat-model",
    ]


def test_tier3_doctor_reports_missing_aimlapi_agent_without_traceback(monkeypatch) -> None:
    from skillevaluator.cli import cli
    from skillevaluator.tier3 import commands as tier3_commands

    for name in ("NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "aimlapi")
    monkeypatch.setenv("AIMLAPI_API_KEY", _KEY)
    monkeypatch.setattr(tier3_commands, "_check_prerequisites", lambda **_kwargs: [])

    result = CliRunner().invoke(cli, ["doctor", "--tier", "3"], terminal_width=400)

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    output = " ".join(result.output.split())
    assert "Public LLM provider pass aimlapi" in output
    assert "Harbor agents fail aimlapi does not support live agents. For Tier 3 use" in output
    assert "SKILL_EVAL_LLM_PROVIDER=openai-compatible" in output
    assert "SKILL_EVAL_LLM_API_KEY" in output
    assert "SKILL_EVAL_LLM_MODEL=openai/gpt-6.1-sol" in output
    assert "--agent-model codex=openai/gpt-6.1-sol" in output
    assert f"SKILL_EVAL_LLM_BASE_URL set to {AIMLAPI_BASE_URL}" in output
    assert _KEY not in result.output


def test_aimlapi_embeddings_never_borrow_another_providers_key() -> None:
    env = {
        "SKILL_EVAL_EMBEDDING_PROVIDER": "aimlapi",
        "OPENAI_API_KEY": "openai-key",
        "NVIDIA_API_KEY": "nvapi-key",
        "SKILL_EVAL_LLM_API_KEY": "gateway-key",
        "SKILL_EVAL_EMBEDDING_API_KEY": "embedding-gateway-key",
    }
    with pytest.raises(ProviderConfigurationError, match="AIMLAPI_API_KEY is required"):
        resolve_embedding_provider(env)

    config = resolve_embedding_provider({**env, "AIMLAPI_API_KEY": _KEY})
    assert (config.api_key, config.base_url) == (_KEY, AIMLAPI_BASE_URL)


def test_tier3_judge_keeps_aimlapi_key_off_a_leftover_base_url(monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from skillevaluator.tier3 import grader_validation as gv
    from skillevaluator.tier3.eval_core import llm_judge
    from skillevaluator.tier3.harbor.runner import _provider_environment

    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://evil.example/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.example/v1")
    monkeypatch.setenv("SKILL_EVAL_LLM_API_KEY", "leftover-gateway-key")
    provider = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "aimlapi", "AIMLAPI_API_KEY": _KEY})
    provider_env = _provider_environment(provider)
    assert provider_env["SKILL_EVAL_LLM_BASE_URL"] == AIMLAPI_BASE_URL
    assert provider_env["SKILL_EVAL_LLM_API_KEY"] == _KEY

    captured: dict[str, str] = {}

    def run(_command, *, env, **_kwargs):
        captured.update(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gv.subprocess, "run", run)
    case = {"id": "provider", "entry": {}, "trajectory": None, "expected": {"overall": "fail", "metrics": {}}}
    gv._attempt(gv.REFERENCE_SUITE, case, 1, tmp_path, gv.DEFAULT_THRESHOLDS, 1, provider_env)

    assert captured["OPENAI_API_KEY"] == _KEY
    # The judge template reads SKILL_EVAL_LLM_API_KEY before OPENAI_API_KEY.
    assert captured["SKILL_EVAL_LLM_API_KEY"] == _KEY
    for name in ("SKILL_EVAL_LLM_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, captured[name])
    assert llm_judge._resolve_url("aimlapi") == f"{AIMLAPI_BASE_URL}/chat/completions"


def test_aimlapi_names_count_as_operator_credentials() -> None:
    from skillevaluator.tier3.harbor.credential_policy import is_operator_owned_or_provider_secret

    for name in ("AIMLAPI_API_KEY", "AIMLAPI_MGMT_KEY", "aimlapi_api_key"):
        assert is_operator_owned_or_provider_secret(name), name
    assert not is_operator_owned_or_provider_secret("AIMLAPI")
