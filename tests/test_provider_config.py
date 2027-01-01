# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public provider-configuration behavior."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from skillevaluator.provider_config import (
    MAX_COMPLETION_TOKENS,
    REASONING_MAX_COMPLETION_TOKENS,
    ProviderConfig,
    ProviderConfigurationError,
    _supports_custom_temperature,
    capability_model,
    completion_token_limit,
    effective_reasoning_effort,
    is_claude_5_5_or_later,
    is_openai_reasoning_model,
    reasoning_model_override,
    resolve_embedding_provider,
    resolve_llm_provider,
    skillspector_reasoning_effort,
)

PROVIDER_CONTRACT = Path(__file__).parent / "fixtures" / "public_provider_contract.json"


def test_openai_provider_uses_standard_openai_credentials() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "test-openai-key",
        }
    )

    assert config.provider == "openai"
    assert config.api_key == "test-openai-key"
    assert config.credential_env == "OPENAI_API_KEY"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.litellm_model.startswith("openai/")
    assert config.child_environment() == {
        "OPENAI_API_KEY": "test-openai-key",
        "OPENAI_BASE_URL": "https://api.openai.com/v1",
    }


def test_openai_provider_uses_gpt_6_1_sol_by_default() -> None:
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-openai-key"})

    assert config.model == "gpt-6.1-sol"
    assert config.litellm_model == "openai/gpt-6.1-sol"


def test_anthropic_provider_uses_claude_opus_5_5_by_default() -> None:
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test-anthropic-key"})

    assert config.model == "claude-opus-5-5"
    assert config.litellm_model == "anthropic/claude-opus-5-5"


def test_bedrock_provider_uses_claude_opus_5_5_us_profile_by_default() -> None:
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "bedrock"})

    assert config.model == "us.anthropic.claude-opus-5-5"
    assert config.litellm_model == "bedrock/us.anthropic.claude-opus-5-5"


def test_chat_default_models_are_the_single_source_of_truth() -> None:
    from skillevaluator.constants import DIMENSION_JUDGE_MODEL
    from skillevaluator.provider_config import (
        CHAT_CHEAP_OPENAI,
        CHAT_DEFAULT_ANTHROPIC,
        CHAT_DEFAULT_BEDROCK,
        CHAT_DEFAULT_MODELS,
        CHAT_DEFAULT_NVIDIA,
        CHAT_DEFAULT_OPENAI,
    )

    assert CHAT_DEFAULT_MODELS["openai"] == CHAT_DEFAULT_OPENAI == "gpt-6.1-sol"
    assert CHAT_DEFAULT_MODELS["anthropic"] == CHAT_DEFAULT_ANTHROPIC == "claude-opus-5-5"
    assert CHAT_DEFAULT_MODELS["bedrock"] == CHAT_DEFAULT_BEDROCK == "us.anthropic.claude-opus-5-5"
    assert CHAT_DEFAULT_MODELS["nv_build"] == CHAT_DEFAULT_NVIDIA == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert CHAT_CHEAP_OPENAI == "gpt-5.4-mini"
    assert DIMENSION_JUDGE_MODEL == CHAT_DEFAULT_OPENAI


def test_skillspector_defaults_cover_every_provider_and_keep_supported_claude_models() -> None:
    from skillevaluator.provider_config import CHAT_DEFAULT_MODELS, SKILLSPECTOR_DEFAULT_MODELS

    assert SKILLSPECTOR_DEFAULT_MODELS.keys() == CHAT_DEFAULT_MODELS.keys()
    # Literals, re-validated against the pinned SkillSpector release before they change.
    assert SKILLSPECTOR_DEFAULT_MODELS == {
        "openai": "gpt-6.1-sol",
        "anthropic": "claude-opus-5-5",
        "bedrock": "us.anthropic.claude-opus-5-5",
        "nv_build": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "openai-compatible": "nvidia/nvidia/nemotron-3-super-120b-long-ctx",
        "aimlapi": "openai/gpt-6.1-sol",
        "cometapi": "gpt-6.1-sol",
    }


@pytest.mark.parametrize(
    ("model", "effort"),
    [
        ("gpt-6.1-sol", "medium"),
        ("openai/openai/gpt-6.1-sol", "medium"),
        ("gpt-5.6-sol", None),
        ("claude-opus-5-5", None),
        ("us.anthropic.claude-opus-5-5", None),
        ("aws/anthropic/bedrock-claude-opus-5-5", None),
        ("nvidia/nemotron-3.5-lightning-30b-a3b", None),
    ],
)
def test_skillspector_reasoning_effort_is_set_only_for_gpt_6_models(model: str, effort: str | None) -> None:
    assert skillspector_reasoning_effort(model) == effort


@pytest.mark.parametrize(
    ("model", "reasoning", "claude_5_5", "custom_temperature"),
    [
        ("gpt-5.6-sol", True, False, False),
        ("openai/openai/gpt-5.6-sol", True, False, False),
        ("gpt-6.1-sol", True, False, False),
        ("openai/openai/gpt-6.1-sol", True, False, False),
        ("gpt-4.1-mini", False, False, True),
        ("claude-opus-5", False, False, False),
        ("claude-opus-5-5", False, True, False),
        ("claude-sonnet-5-5", False, True, False),
        ("us.anthropic.claude-opus-5-5", False, True, False),
        # Bedrock geographies beyond two letters: apac and the us-gov partition.
        ("apac.anthropic.claude-opus-5-5", False, True, False),
        ("us-gov.anthropic.claude-sonnet-5-5", False, True, False),
        ("azure/anthropic/claude-opus-5-5", False, True, False),
        # Gateway catalogs prefix vendor words; the old leaf check sent these a temperature.
        ("aws/anthropic/bedrock-claude-opus-5", False, False, False),
        ("aws/anthropic/bedrock-claude-opus-5-5", False, True, False),
        # An application inference profile ARN hides its model: no custom temperature (#919).
        ("arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6", False, False, False),
        (
            "bedrock/arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
            False,
            False,
            False,
        ),
        (
            "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:application-inference-profile/a1b2c3d4e5f6",
            False,
            False,
            False,
        ),
        # The documented ID grammar allows "-", ":" and ".".
        ("arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/team-profile.v2:1", False, False, False),
        # A gateway catalog ID with the same words is not a Bedrock ARN and keeps its temperature.
        ("openai/application-inference-profile/team-model", False, False, True),
        # A system inference profile or foundation model ARN still names the model.
        ("arn:aws:bedrock:eu-west-1:123456789012:inference-profile/eu.anthropic.claude-opus-5-5", False, True, False),
        ("claude-3-5-sonnet-20241022", False, False, True),
        ("nvidia/nemotron-3.5-lightning-30b-a3b", False, False, True),
    ],
)
def test_model_capability_helpers(model: str, reasoning: bool, claude_5_5: bool, custom_temperature: bool) -> None:
    assert is_openai_reasoning_model(model) is reasoning
    assert is_claude_5_5_or_later(model) is claude_5_5
    assert _supports_custom_temperature(model) is custom_temperature
    expected_limit = REASONING_MAX_COMPLETION_TOKENS if reasoning else MAX_COMPLETION_TOKENS
    assert completion_token_limit(model, MAX_COMPLETION_TOKENS) == expected_limit


@pytest.mark.parametrize(
    ("provider", "model", "effort"),
    [
        ("openai", "gpt-6.1-sol", "high"),
        ("openai-compatible", "openai/openai/gpt-6.1-sol", "high"),
        ("anthropic", "claude-opus-5-5", "high"),
        # Other models keep their default effort, and Bedrock and gateway Claude routes get none.
        ("openai", "gpt-5.6-sol", None),
        ("anthropic", "claude-opus-5", None),
        ("bedrock", "us.anthropic.claude-opus-5-5", None),
        ("openai-compatible", "aws/anthropic/bedrock-claude-opus-5-5", None),
        ("nv_build", "nvidia/nemotron-3.5-lightning-30b-a3b", None),
    ],
)
def test_reasoning_effort_is_sent_only_where_the_route_accepts_it(
    provider: str, model: str, effort: str | None
) -> None:
    assert effective_reasoning_effort(provider, model, "high") == effort


@pytest.mark.parametrize(
    ("configured_base_url", "expected_base_url"),
    [
        ("https://gateway.example", "https://gateway.example"),
        ("https://gateway.example/", "https://gateway.example"),
        ("https://gateway.example/v1", "https://gateway.example"),
        ("https://gateway.example/v1/", "https://gateway.example"),
        ("https://gateway.example/team/v1/", "https://gateway.example/team"),
        ("https://localhost/v1", "https://localhost"),
        ("http://gateway.internal:8080/v1", "http://gateway.internal:8080"),
        ("http://anthropic_proxy:8000/v1", "http://anthropic_proxy:8000"),
        ("https://xn--bcher-kva.example:8443/team/v1", "https://xn--bcher-kva.example:8443/team"),
        ("https://bücher.example/v1", "https://xn--bcher-kva.example"),
        ("https://faß.de/v1", "https://xn--fa-hia.de"),
        ("https://οδός.example/v1", "https://xn--pxavk3b.example"),
        ("https://bücher.example.:8443/team/v1", "https://xn--bcher-kva.example.:8443/team"),
        ("http://127.0.0.1:8080/v1", "http://127.0.0.1:8080"),
        ("http://[::1]:8080/team/v1", "http://[::1]:8080/team"),
        ("http://[fe80::1%25eth0]:8080/team/v1", "http://[fe80::1%25eth0]:8080/team"),
        ("http://127.0.0.1:8080/bücher/v1", "http://127.0.0.1:8080/b%C3%BCcher"),
        ("https://gateway.example/caf%C3%A9/v1", "https://gateway.example/caf%C3%A9"),
        ("https://gateway.example/caf%c3%a9/v1", "https://gateway.example/caf%C3%A9"),
        ("https://gateway.example/opaque%ff/v1", "https://gateway.example/opaque%FF"),
        ("https://gateway.example/tenant%25west/v1", "https://gateway.example/tenant%25west"),
        ("https://gateway.example/100%25/v1", "https://gateway.example/100%25"),
        ("https://gateway.example/team/%76%31", "https://gateway.example/team"),
        ("https://gateway.example/team/v1///", "https://gateway.example/team"),
        (
            "https://gateway.example/teams;v=1/@me+you/v1",
            "https://gateway.example/teams;v=1/@me+you",
        ),
    ],
)
def test_anthropic_base_url_is_normalized_to_an_unversioned_root(
    configured_base_url: str,
    expected_base_url: str,
) -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "ANTHROPIC_BASE_URL": configured_base_url,
        }
    )

    assert config.base_url == expected_base_url


def test_anthropic_base_url_remains_unset_for_the_official_default() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
        }
    )

    assert config.base_url is None
    assert config.child_environment() == {"ANTHROPIC_API_KEY": "test-anthropic-key"}


def test_anthropic_skill_eval_base_url_takes_precedence_and_is_normalized() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://selected.example/team/v1/",
            "ANTHROPIC_BASE_URL": "https://ignored.example/v1",
        }
    )

    assert config.base_url == "https://selected.example/team"
    assert config.child_environment()["ANTHROPIC_BASE_URL"] == "https://selected.example/team"


@pytest.mark.parametrize(
    "configured_base_url",
    [
        "gateway.example/v1",
        "file:///etc/passwd",
        "https:///team/v1",
        "https://:443/v1",
        "https://url-user:url-secret@gateway.example/v1",
        "https://gateway.example/v1?token=url-secret",
        "https://gateway.example/v1#token=url-secret",
        "https://gateway.example/v1/messages",
        "https://gateway.example\\team\\v1",
        "https://gateway.example/v1\n",
        "https://gateway.example:not-a-port/v1",
        "https://gateway.example:/v1",
        "https://gateway example/v1",
        "https://gateway%2eexample/v1",
        "https://gateway.example|evil/v1",
        "https://999.1.1.1/v1",
        "https://[v1.not-ipv6]/v1",
        "https://gateway.example/%76%31/%6dessages",
        "https://gateway.example/team%2Fv1",
        "https://gateway.example/team%5cv1",
        "https://gateway.example/team%0av1",
        "https://gateway.example/team%",
        "https://gateway.example/team%2",
        "https://gateway.example/team%GG",
        "https://gateway.example/../team/v1",
        "https://gateway.example/%2e%2e/team/v1",
        "https://gateway.example/%2576%2531/%256dessages",
        "https://gateway.example/%252e%252e/team/v1",
        "https://gateway.example/team%252Fv1",
        "https://gateway.example/team%255Cv1",
        "https://gateway.example/team%250Av1",
        "https://gateway.example/%25%37%36%25%33%31/%25%36%64essages",
        "https://gateway.example/team%25%32%46v1",
        "https://gateway.example/team//v1",
        "https://☃.example/v1",
    ],
)
def test_anthropic_base_url_rejects_unsafe_or_non_root_values(configured_base_url: str) -> None:
    with pytest.raises(ProviderConfigurationError) as exc_info:
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "anthropic",
                "ANTHROPIC_API_KEY": "test-anthropic-key",
                "ANTHROPIC_BASE_URL": configured_base_url,
            }
        )

    message = str(exc_info.value)
    assert "ANTHROPIC_BASE_URL" in message
    assert configured_base_url not in message
    assert "url-user" not in message
    assert "url-secret" not in message


def test_anthropic_base_url_error_names_the_selected_precedence_variable_without_credentials() -> None:
    with pytest.raises(ProviderConfigurationError) as exc_info:
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "anthropic",
                "ANTHROPIC_API_KEY": "test-anthropic-key",
                "SKILL_EVAL_LLM_BASE_URL": "https://url-user:url-secret@selected.example/v1",
                "ANTHROPIC_BASE_URL": "https://valid-fallback.example/v1",
            }
        )

    message = str(exc_info.value)
    assert "SKILL_EVAL_LLM_BASE_URL" in message
    assert "ANTHROPIC_BASE_URL" not in message
    assert "url-user" not in message
    assert "url-secret" not in message


def test_nvidia_build_uses_public_build_endpoint() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "nv_build",
            "NVIDIA_API_KEY": "test-nvidia-key",
        }
    )

    assert config.provider == "nv_build"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"
    assert config.api_key == "test-nvidia-key"
    assert config.credential_env == "NVIDIA_API_KEY"
    assert config.model == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert config.child_environment() == {"NVIDIA_API_KEY": "test-nvidia-key"}


def test_public_provider_matches_shared_contract_fixture() -> None:
    assert PROVIDER_CONTRACT.is_file(), "shared public-provider contract fixture is required"
    contract = json.loads(PROVIDER_CONTRACT.read_text(encoding="utf-8"))
    config = resolve_llm_provider({contract["credential_env"]: "nvapi-contract-test"})

    assert contract == {
        "contract_version": "2026-07-08.1",
        "provider": "nv_build",
        "credential_env": "NVIDIA_API_KEY",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "credential_owner": "operator",
        "allowed_editions": ["external", "internal"],
    }
    assert config.provider == contract["provider"]
    assert config.credential_env == contract["credential_env"]
    assert config.base_url == contract["base_url"]


def test_nvidia_build_ignores_unrelated_credential_names() -> None:
    legacy_name = "NVI" + "DIA" + "_INFERENCE_KEY"  # oss-boundary-anchor: provider-retired-credential

    with pytest.raises(ProviderConfigurationError, match="NVIDIA_API_KEY"):
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "nv_build",
                legacy_name: "must-not-be-consumed",
            }
        )


def test_nvidia_build_is_inferred_from_its_public_key() -> None:
    config = resolve_llm_provider({"NVIDIA_API_KEY": "test-nvidia-key"})

    assert config.provider == "nv_build"


@pytest.mark.parametrize(
    "resolver,variable,choices",
    [
        (
            resolve_llm_provider,
            "SKILL_EVAL_LLM_PROVIDER",
            {"aimlapi", "anthropic", "bedrock", "cometapi", "nv_build", "openai", "openai-compatible"},
        ),
        (
            resolve_embedding_provider,
            "SKILL_EVAL_EMBEDDING_PROVIDER",
            {"aimlapi", "cometapi", "nv_build", "openai", "openai-compatible"},
        ),
    ],
)
@pytest.mark.parametrize(
    "credentials",
    [
        {"NVIDIA_API_KEY": "nvidia-key", "OPENAI_API_KEY": "openai-key"},
        {"NVIDIA_API_KEY": "nvidia-key", "ANTHROPIC_API_KEY": "anthropic-key"},
        {"OPENAI_API_KEY": "openai-key", "ANTHROPIC_API_KEY": "anthropic-key"},
    ],
)
def test_multiple_public_credentials_require_explicit_provider(credentials, resolver, variable, choices) -> None:
    with pytest.raises(ProviderConfigurationError) as error:
        resolver(credentials)

    message = str(error.value)
    assert message.startswith(f"{variable} is required.\n")
    assert "multiple public provider credentials" in message.lower()
    accepted = message.split("Accepted values:\n  ", 1)[1].splitlines()[0]
    assert set(accepted.split(", ")) == choices
    example = message.split(f"export {variable}=", 1)[1].splitlines()[0]
    assert resolver({**credentials, variable: example}).provider == example
    assert max(map(len, message.splitlines())) <= 80
    assert all(secret not in message for secret in credentials.values())


def test_nvidia_build_normalizes_the_key_forwarded_to_children() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "nv_build",
            "NVIDIA_API_KEY": "  normalized-key\n",
        }
    )

    assert config.api_key == "normalized-key"
    assert config.child_environment() == {"NVIDIA_API_KEY": "normalized-key"}


@pytest.mark.parametrize("model_override", [None, "custom-embedding-model"])
def test_nvidia_build_endpoint_cannot_be_redirected(model_override: str | None) -> None:
    llm = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "nv_build",
            "SKILL_EVAL_LLM_BASE_URL": "https://redirect.example/v1",
            "NVIDIA_API_KEY": "test-nvidia-key",
        }
    )
    embedding_env = {
        "SKILL_EVAL_EMBEDDING_PROVIDER": "nv_build",
        "SKILL_EVAL_EMBEDDING_BASE_URL": "https://redirect.example/v1",
        "NVIDIA_API_KEY": "test-nvidia-key",
    }
    if model_override:
        embedding_env["SKILL_EVAL_EMBEDDING_MODEL"] = model_override
    embedding = resolve_embedding_provider(embedding_env)

    assert llm.base_url == "https://integrate.api.nvidia.com/v1"
    assert embedding.base_url == "https://integrate.api.nvidia.com/v1"
    assert embedding.model == (model_override or "nvidia/nemotron-3.5-embed-1b")
    assert embedding.litellm_model == f"openai/{embedding.model}"


def test_openai_compatible_provider_requires_explicit_endpoint() -> None:
    with pytest.raises(ProviderConfigurationError) as exc_info:
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
                "SKILL_EVAL_LLM_API_KEY": "test-key",
            }
        )
    assert str(exc_info.value) == "SKILL_EVAL_LLM_BASE_URL is required for the selected provider."


def test_reasoning_model_override_is_unset_by_default() -> None:
    assert reasoning_model_override("judge-prod", {}) is None


def test_reasoning_model_override_treats_blank_as_unset() -> None:
    assert (
        reasoning_model_override(
            "judge-prod", {"SKILL_EVAL_LLM_MODEL": "judge-prod", "SKILL_EVAL_LLM_REASONING_MODEL": "   "}
        )
        is None
    )


def test_reasoning_model_override_strips_whitespace() -> None:
    assert (
        reasoning_model_override(
            "judge-prod",
            {"SKILL_EVAL_LLM_MODEL": "judge-prod", "SKILL_EVAL_LLM_REASONING_MODEL": "  gpt-5-mini  "},
        )
        == "gpt-5-mini"
    )


def test_reasoning_model_override_ignores_a_model_it_does_not_describe() -> None:
    """The override is paired with SKILL_EVAL_LLM_MODEL's deployment. An independently
    configured judge model (e.g. LLM_JUDGE_MODEL) or fallback model must not inherit it."""
    env = {"SKILL_EVAL_LLM_MODEL": "judge-prod", "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini"}
    assert reasoning_model_override("gpt-4o", env) is None


def test_reasoning_model_override_requires_a_configured_deployment() -> None:
    assert reasoning_model_override("judge-prod", {"SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini"}) is None


def test_capability_model_falls_back_to_deployment_name_by_default() -> None:
    config = ProviderConfig(
        provider="openai-compatible",
        model="judge-prod",
        api_key="test-key",
        base_url="https://my-resource.openai.azure.com/openai/v1",
        litellm_model="openai/judge-prod",
    )

    assert capability_model(config) == "judge-prod"


def test_capability_model_prefers_the_declared_reasoning_model() -> None:
    config = ProviderConfig(
        provider="openai-compatible",
        model="judge-prod",
        api_key="test-key",
        base_url="https://my-resource.openai.azure.com/openai/v1",
        litellm_model="openai/judge-prod",
        reasoning_model="gpt-5-mini",
    )

    assert capability_model(config) == "gpt-5-mini"


def test_resolve_llm_provider_reads_reasoning_model_override_for_openai_compatible() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_API_KEY": "test-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://my-resource.openai.azure.com/openai/v1",
            "SKILL_EVAL_LLM_MODEL": "judge-prod",
            "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini",
        }
    )

    assert config.model == "judge-prod"
    assert config.reasoning_model == "gpt-5-mini"
    assert capability_model(config) == "gpt-5-mini"


@pytest.mark.parametrize(
    ("provider", "extra_env"),
    [
        ("openai", {"OPENAI_API_KEY": "test-key"}),
        ("anthropic", {"ANTHROPIC_API_KEY": "test-key"}),
        ("nv_build", {"NVIDIA_API_KEY": "test-key"}),
        ("bedrock", {}),
    ],
)
def test_resolve_llm_provider_ignores_reasoning_model_override_for_unambiguous_providers(
    provider: str, extra_env: dict[str, str]
) -> None:
    """Only openai-compatible can have `model` be an arbitrary deployment name. A stray
    SKILL_EVAL_LLM_REASONING_MODEL (e.g. left over from a prior Azure setup) must not
    silently override a model identity that was never ambiguous for any other provider."""
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": provider,
            "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini",
            **extra_env,
        }
    )

    assert config.reasoning_model is None
    assert capability_model(config) == config.model


def test_resolve_llm_provider_leaves_reasoning_model_unset_by_default() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_API_KEY": "test-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://my-resource.openai.azure.com/openai/v1",
            "SKILL_EVAL_LLM_MODEL": "judge-prod",
        }
    )

    assert config.reasoning_model is None


def test_child_environment_propagates_reasoning_model_override() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_API_KEY": "test-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://my-resource.openai.azure.com/openai/v1",
            "SKILL_EVAL_LLM_MODEL": "judge-prod",
            "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini",
        }
    )

    assert config.child_environment()["SKILL_EVAL_LLM_REASONING_MODEL"] == "gpt-5-mini"


def test_child_environment_omits_reasoning_model_when_unset() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_API_KEY": "test-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://my-resource.openai.azure.com/openai/v1",
            "SKILL_EVAL_LLM_MODEL": "judge-prod",
        }
    )

    assert "SKILL_EVAL_LLM_REASONING_MODEL" not in config.child_environment()


def test_anthropic_requires_explicit_embedding_provider() -> None:
    with pytest.raises(ProviderConfigurationError, match="SKILL_EVAL_EMBEDDING_PROVIDER"):
        resolve_embedding_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "anthropic",
                "ANTHROPIC_API_KEY": "test-anthropic-key",
            }
        )


def test_llm_provider_error_lists_supported_choices() -> None:
    with pytest.raises(ProviderConfigurationError) as exc_info:
        resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "private-hub"})

    assert (
        str(exc_info.value)
        == "SKILL_EVAL_LLM_PROVIDER must be one of: aimlapi, anthropic, bedrock, cometapi, nv_build, openai, openai-compatible."
    )


def test_explicit_openai_embedding_provider_uses_standard_openai_credentials() -> None:
    config = resolve_embedding_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": "test-anthropic-key",
            "SKILL_EVAL_EMBEDDING_PROVIDER": "openai",
            "OPENAI_API_KEY": "test-openai-key",
        }
    )

    assert config.provider == "openai"
    assert config.api_key == "test-openai-key"
    assert config.credential_env == "OPENAI_API_KEY"
    assert config.model == "text-embedding-3-small"


def test_openai_compatible_embedding_child_environment_preserves_embedding_variables() -> None:
    config = resolve_embedding_provider(
        {
            "SKILL_EVAL_EMBEDDING_PROVIDER": "openai-compatible",
            "SKILL_EVAL_EMBEDDING_MODEL": "local-embedding-model",
            "SKILL_EVAL_EMBEDDING_API_KEY": "local-embedding-key",
            "SKILL_EVAL_EMBEDDING_BASE_URL": "http://localhost:11434/v1",
            "SKILL_EVAL_LLM_API_KEY": "unused-llm-key",
            "SKILL_EVAL_LLM_BASE_URL": "http://localhost:9000/v1",
        }
    )

    assert config.child_environment() == {
        "SKILL_EVAL_EMBEDDING_API_KEY": "local-embedding-key",
        "SKILL_EVAL_EMBEDDING_BASE_URL": "http://localhost:11434/v1",
    }


def test_openai_compatible_embedding_fallback_key_does_not_reassign_chat_endpoint() -> None:
    config = resolve_embedding_provider(
        {
            "SKILL_EVAL_EMBEDDING_PROVIDER": "openai-compatible",
            "SKILL_EVAL_EMBEDDING_MODEL": "local-embedding-model",
            "SKILL_EVAL_EMBEDDING_BASE_URL": "http://localhost:11434/v1",
            "SKILL_EVAL_LLM_API_KEY": "fallback-llm-key",
            "SKILL_EVAL_LLM_BASE_URL": "http://localhost:9000/v1",
        }
    )

    assert config.child_environment() == {
        "SKILL_EVAL_LLM_API_KEY": "fallback-llm-key",
        "SKILL_EVAL_EMBEDDING_BASE_URL": "http://localhost:11434/v1",
    }


@pytest.mark.parametrize(
    ("provider", "credential_name"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("nv_build", "NVIDIA_API_KEY"),
    ],
)
def test_standard_provider_rejects_blank_explicit_chat_model(provider: str, credential_name: str) -> None:
    with pytest.raises(ProviderConfigurationError, match="SKILL_EVAL_LLM_MODEL"):
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": provider,
                "SKILL_EVAL_LLM_MODEL": "   ",
                credential_name: "test-key",
            }
        )


def test_explicit_chat_model_is_trimmed() -> None:
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "nv_build",
            "SKILL_EVAL_LLM_MODEL": "  openai/gpt-oss-120b  ",
            "NVIDIA_API_KEY": "test-key",
        }
    )

    assert config.model == "openai/gpt-oss-120b"
    assert config.litellm_model == "openai/openai/gpt-oss-120b"


@pytest.mark.parametrize(
    ("resolve_provider", "variable"),
    [
        (resolve_llm_provider, "SKILL_EVAL_LLM_PROVIDER"),
        (resolve_embedding_provider, "SKILL_EVAL_EMBEDDING_PROVIDER"),
    ],
)
def test_aimlapi_key_prompts_for_explicit_selection(
    resolve_provider: Callable[[dict[str, str]], ProviderConfig], variable: str
) -> None:
    with pytest.raises(ProviderConfigurationError, match=f"export {variable}=aimlapi"):
        resolve_provider({"AIMLAPI_API_KEY": "aimlapi-test-key"})


@pytest.mark.parametrize(
    ("resolve_provider", "variable"),
    [
        (resolve_llm_provider, "SKILL_EVAL_LLM_PROVIDER"),
        (resolve_embedding_provider, "SKILL_EVAL_EMBEDDING_PROVIDER"),
    ],
)
def test_cometapi_key_prompts_for_explicit_selection(
    resolve_provider: Callable[[dict[str, str]], ProviderConfig], variable: str
) -> None:
    with pytest.raises(ProviderConfigurationError, match=f"export {variable}=cometapi"):
        resolve_provider({"COMETAPI_API_KEY": "cometapi-test-key"})


def test_no_credential_llm_error_leads_with_copyable_setup() -> None:
    with pytest.raises(ProviderConfigurationError) as err:
        resolve_llm_provider({})
    message = str(err.value)
    assert message.startswith("No provider is configured.\n\n")
    assert "  export SKILL_EVAL_LLM_PROVIDER=nv_build\n" in message
    assert "  export NVIDIA_API_KEY='your-api-key'\n" in message
    assert "  Get a key: https://build.nvidia.com" in message.splitlines()
    assert "OPENAI_API_KEY" in message
    assert "ANTHROPIC_API_KEY" in message
    assert "https://docs.nvidia.com/skills/skillevaluator/configuration" in message
    # Advanced endpoint/model setup belongs in the linked documentation.
    assert "SKILL_EVAL_LLM_BASE_URL" not in message
    assert "SKILL_EVAL_LLM_API_KEY" not in message
    assert "SKILL_EVAL_LLM_MODEL" not in message


def test_no_credential_embedding_error_omits_non_embedding_providers() -> None:
    # Anthropic/Bedrock are rejected by the embedding resolver, so the
    # no-credential message must not recommend them (or the ANTHROPIC key).
    with pytest.raises(ProviderConfigurationError) as err:
        resolve_embedding_provider({})
    message = str(err.value)
    assert "ANTHROPIC_API_KEY" not in message
    assert "anthropic" not in message
    assert "bedrock" not in message
    assert "NVIDIA_API_KEY" in message
    assert "OPENAI_API_KEY" in message
    assert "  export SKILL_EVAL_EMBEDDING_PROVIDER=nv_build\n" in message
    assert "SKILL_EVAL_EMBEDDING_MODEL" not in message
    assert "https://docs.nvidia.com/skills/skillevaluator/configuration" in message


def test_embedding_rejection_of_llm_only_providers_names_the_fix() -> None:
    with pytest.raises(ProviderConfigurationError, match=r"nv_build\|openai\|aimlapi\|cometapi\|openai-compatible"):
        resolve_embedding_provider({"ANTHROPIC_API_KEY": "test-anthropic-key"})


def test_resolve_llm_provider_vertex_openapi_adc(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve Vertex AI OpenAPI endpoint using Google Application Default Credentials without API key."""
    monkeypatch.setattr("skillevaluator.provider_config._get_google_access_token", lambda **_kwargs: "mock-adc-token")
    base_url = (
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/endpoints/openapi"
    )
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_BASE_URL": base_url,
            "SKILL_EVAL_LLM_MODEL": "judge-prod",
            "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini",
        }
    )

    assert config.provider == "openai-compatible"
    assert config.model == "judge-prod"
    assert capability_model(config) == "gpt-5-mini"
    assert config.base_url == base_url
    assert config.api_key == "mock-adc-token"
    assert config.credential_env == "ADC"

    # Verify child_environment does NOT export credential when credential_env is ADC
    child_env = config.child_environment()
    assert child_env.get("SKILL_EVAL_LLM_BASE_URL") == base_url
    assert child_env["SKILL_EVAL_LLM_REASONING_MODEL"] == "gpt-5-mini"
    assert "SKILL_EVAL_LLM_API_KEY" not in child_env
    assert "mock-adc-token" not in child_env.values()


def test_resolve_llm_provider_vertex_openapi_adc_openai_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve openai provider pointing to Vertex OpenAPI endpoint using ADC."""
    monkeypatch.setattr("skillevaluator.provider_config._get_google_access_token", lambda **_kwargs: "mock-adc-token")
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi"
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai",
            "OPENAI_BASE_URL": base_url,
            "SKILL_EVAL_LLM_MODEL": "google/gemini-3.8-flash",
            "SKILL_EVAL_LLM_REASONING_MODEL": "gpt-5-mini",
        }
    )

    assert config.provider == "openai"
    assert capability_model(config) == "google/gemini-3.8-flash"
    assert config.api_key == "mock-adc-token"
    assert config.credential_env == "ADC"
    child_env = config.child_environment()
    assert child_env["OPENAI_API_KEY"] == "mock-adc-token"
    assert child_env["OPENAI_BASE_URL"] == base_url
    assert "SKILL_EVAL_LLM_REASONING_MODEL" not in child_env


def test_resolve_llm_provider_vertex_openapi_adc_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise ProviderConfigurationError when ADC token acquisition returns None."""
    monkeypatch.setattr("skillevaluator.provider_config._get_google_access_token", lambda **_kwargs: None)
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi"
    with pytest.raises(ProviderConfigurationError, match="Google Application Default Credentials"):
        resolve_llm_provider(
            {
                "SKILL_EVAL_LLM_PROVIDER": "openai",
                "OPENAI_BASE_URL": base_url,
                "SKILL_EVAL_LLM_MODEL": "google/gemini-3.8-flash",
            }
        )


@pytest.mark.parametrize(
    ("keys", "api_key", "credential_env"),
    [
        ({"SKILL_EVAL_LLM_API_KEY": "skill-eval-key-123"}, "skill-eval-key-123", "SKILL_EVAL_LLM_API_KEY"),
        ({"OPENAI_API_KEY": "sk-test \n", "SKILL_EVAL_LLM_API_KEY": "other"}, "sk-test", "OPENAI_API_KEY"),
        ({"OPENAI_API_KEY": " \n", "SKILL_EVAL_LLM_API_KEY": " sk-test"}, "sk-test", "SKILL_EVAL_LLM_API_KEY"),
    ],
)
def test_openai_provider_supports_skill_eval_llm_api_key(keys: dict, api_key: str, credential_env: str) -> None:
    """Resolve the first non-blank key, stripped, falling back to SKILL_EVAL_LLM_API_KEY."""
    config = resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "openai", **keys})
    assert config.provider == "openai"
    assert config.api_key == api_key
    assert config.credential_env == credential_env
    assert config.child_environment()[credential_env] == api_key


def test_openai_provider_vertex_openapi_with_explicit_key() -> None:
    """Resolve openai provider on Vertex OpenAPI with explicit SKILL_EVAL_LLM_API_KEY without calling ADC."""
    base_url = "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi"
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai",
            "OPENAI_BASE_URL": base_url,
            "SKILL_EVAL_LLM_API_KEY": "test-openai-key",
            "SKILL_EVAL_LLM_MODEL": "google/gemini-3.8-flash",
        }
    )
    assert config.provider == "openai"
    assert config.api_key == "test-openai-key"
    assert config.credential_env == "SKILL_EVAL_LLM_API_KEY"


@pytest.mark.parametrize("keys", [{}, {"OPENAI_API_KEY": " ", "SKILL_EVAL_LLM_API_KEY": "\n"}])
def test_openai_provider_missing_both_keys_raises(keys: dict) -> None:
    """Raise ProviderConfigurationError when neither OPENAI_API_KEY nor SKILL_EVAL_LLM_API_KEY is set."""
    with pytest.raises(ProviderConfigurationError, match="OPENAI_API_KEY or SKILL_EVAL_LLM_API_KEY is required"):
        resolve_llm_provider({"SKILL_EVAL_LLM_PROVIDER": "openai", **keys})


@pytest.mark.parametrize(
    "invalid_override",
    ["not-a-number", "-5", "0", "nan", "inf", "-inf"],
)
def test_compute_adc_job_timeout_falls_back_to_effective_ceiling_on_invalid_override(
    invalid_override: str,
) -> None:
    """Fall back to effective_ceiling when configured_timeout_sec is malformed, non-positive, or non-finite."""
    from skillevaluator.provider_config import compute_adc_job_timeout

    timeout = compute_adc_job_timeout(
        expiry_epoch=1900.0,
        now_epoch=1000.0,
        configured_timeout_sec=invalid_override,
    )
    assert timeout == pytest.approx(810.0)


def test_sync_refreshed_adc_persistent_env_scrubs_expiry_and_updates_existing_key() -> None:
    """Scrub CREDENTIAL_EXPIRY_ENV and update OPENAI_API_KEY only when already present and non-empty."""
    from skillevaluator.provider_config import CREDENTIAL_EXPIRY_ENV, sync_refreshed_adc_persistent_env

    persistent = {
        CREDENTIAL_EXPIRY_ENV: "1700003600",
        "OPENAI_API_KEY": "ya29.stale-token",
    }
    updated = sync_refreshed_adc_persistent_env(persistent, fresh_token="ya29.fresh-token")
    assert updated is True
    assert CREDENTIAL_EXPIRY_ENV not in persistent
    assert persistent["OPENAI_API_KEY"] == "ya29.fresh-token"

    without_key = {CREDENTIAL_EXPIRY_ENV: "1700003600"}
    assert sync_refreshed_adc_persistent_env(without_key, fresh_token="ya29.fresh-token") is False
    assert CREDENTIAL_EXPIRY_ENV not in without_key
    assert "OPENAI_API_KEY" not in without_key


_OPENAI_COMPATIBLE_ENV = {
    "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
    "SKILL_EVAL_LLM_API_KEY": "test-gateway-key",
    "SKILL_EVAL_LLM_BASE_URL": "https://gateway.example/v1",
}


def test_openai_compatible_extra_headers_are_parsed_and_uuid_is_shared_within_one_client() -> None:
    config = resolve_llm_provider(
        {
            **_OPENAI_COMPATIBLE_ENV,
            "SKILL_EVAL_LLM_EXTRA_HEADERS": '{"x-opencode-session": "{uuid}", "X-Team": "eval-{uuid}"}',
        }
    )

    headers = config.extra_headers_dict()
    session = headers["x-opencode-session"]
    uuid.UUID(session)
    assert headers["X-Team"] == f"eval-{session}"
    assert "SKILL_EVAL_LLM_EXTRA_HEADERS" not in config.child_environment()


def test_openai_compatible_extra_headers_uuid_differs_between_clients() -> None:
    env = {**_OPENAI_COMPATIBLE_ENV, "SKILL_EVAL_LLM_EXTRA_HEADERS": '{"x-opencode-session": "{uuid}"}'}

    first = resolve_llm_provider(env).extra_headers_dict()["x-opencode-session"]
    second = resolve_llm_provider(env).extra_headers_dict()["x-opencode-session"]

    assert first != second


def test_openai_compatible_without_extra_headers_sends_none() -> None:
    assert resolve_llm_provider(_OPENAI_COMPATIBLE_ENV).extra_headers == ()
    assert resolve_llm_provider({**_OPENAI_COMPATIBLE_ENV, "SKILL_EVAL_LLM_EXTRA_HEADERS": "  "}).extra_headers == ()


def test_openai_compatible_vertex_adc_retains_extra_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("skillevaluator.provider_config._get_google_access_token", lambda **_kwargs: "mock-adc-token")
    config = resolve_llm_provider(
        {
            "SKILL_EVAL_LLM_PROVIDER": "openai-compatible",
            "SKILL_EVAL_LLM_BASE_URL": "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/l/endpoints/openapi",
            "SKILL_EVAL_LLM_EXTRA_HEADERS": '{"X-Team": "evaluation"}',
        }
    )

    assert config.extra_headers_dict() == {"X-Team": "evaluation"}
    assert "evaluation" not in repr(config)


@pytest.mark.parametrize(
    "env",
    [
        {"SKILL_EVAL_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-openai-key"},
        {"SKILL_EVAL_LLM_PROVIDER": "nv_build", "NVIDIA_API_KEY": "test-nvidia-key"},
        {"SKILL_EVAL_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test-anthropic-key"},
    ],
)
def test_other_providers_ignore_extra_headers(env: dict[str, str]) -> None:
    config = resolve_llm_provider({**env, "SKILL_EVAL_LLM_EXTRA_HEADERS": '{"x-opencode-session": "{uuid}"}'})

    assert config.extra_headers == ()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("not json", "must be a JSON object"),
        ('["x-a", "secret-value"]', "must be a JSON object, not a JSON list"),
        ('{"Authorization": "Bearer secret-value"}', "must not set Authorization"),
        ('{"content-type": "secret-value"}', "must not set content-type"),
        ('{"bad name": "secret-value"}', "invalid header name"),
        ('{"x-a": 1}', "must be a string, not int"),
        ('{"x-a": "secret-value\\r\\nx-b: injected"}', "must not contain line breaks"),
        ('{"X-A": "secret-value", "x-a": "other"}', "sets x-a more than once"),
        ('{"x-a": 1, "x-a": "secret-value"}', "has a repeated JSON key"),
        ('{"X-Team": "évaluation secret-value"}', "must be ASCII"),
        ('{"X-Team": " secret-value"}', "or surrounding whitespace"),
    ],
)
def test_invalid_extra_headers_fail_without_echoing_values(raw: str, expected: str) -> None:
    with pytest.raises(ProviderConfigurationError) as excinfo:
        resolve_llm_provider({**_OPENAI_COMPATIBLE_ENV, "SKILL_EVAL_LLM_EXTRA_HEADERS": raw})

    message = str(excinfo.value)
    assert "SKILL_EVAL_LLM_EXTRA_HEADERS" in message
    assert expected in message
    assert "secret-value" not in message


def test_openai_compatible_embedding_whitespace_overrides_fall_back_to_llm_config() -> None:
    config = resolve_embedding_provider(
        {
            "SKILL_EVAL_EMBEDDING_PROVIDER": " openai-compatible ",
            "SKILL_EVAL_EMBEDDING_API_KEY": "   ",
            "SKILL_EVAL_EMBEDDING_BASE_URL": "\t ",
            "SKILL_EVAL_LLM_API_KEY": "fallback-llm-key",
            "SKILL_EVAL_LLM_BASE_URL": "https://gateway.example/v1/",
        }
    )

    assert config.provider == "openai-compatible"
    assert config.api_key == "fallback-llm-key"
    assert config.base_url == "https://gateway.example/v1"
    assert config.credential_env == "SKILL_EVAL_LLM_API_KEY"


def test_openai_embedding_whitespace_provider_and_base_url_fall_back() -> None:
    config = resolve_embedding_provider(
        {
            "SKILL_EVAL_EMBEDDING_PROVIDER": "   ",
            "SKILL_EVAL_EMBEDDING_BASE_URL": "  \t ",
            "OPENAI_API_KEY": "test-openai-key",
        }
    )

    assert config.provider == "openai"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.credential_env == "OPENAI_API_KEY"

    custom = resolve_embedding_provider(
        {
            "SKILL_EVAL_EMBEDDING_PROVIDER": " openai ",
            "SKILL_EVAL_EMBEDDING_BASE_URL": "  https://embeddings.example/v1/ ",
            "OPENAI_API_KEY": "test-openai-key",
        }
    )
    assert custom.provider == "openai"
    assert custom.base_url == "https://embeddings.example/v1"
