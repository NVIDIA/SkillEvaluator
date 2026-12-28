# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified public-provider LLM client for SkillEvaluator.

Provides a single ``LLMClient`` class for public provider-backed checks. The
class supports two usage patterns:

1. **Direct** -- call ``completions()`` or ``extract_json_from_response()``
   with explicit system/user prompts, or ``chat()`` with a multi-turn history.
2. **Template-method** -- subclass and override ``get_system_prompt``,
   ``create_user_prompt``, ``parse_response``, and
   ``get_fallback_response``, then call ``process(**kwargs)``.

The provider is resolved lazily from ``SKILL_EVAL_LLM_PROVIDER`` and its
provider-native credential. Importing this module never requires a key.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import urllib.error
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from skillevaluator.constants import LLM_VERIFY_TEMPERATURE
from skillevaluator.inference.diagnostics import llm_failure_diagnostic
from skillevaluator.inference.json_span import (
    MAX_JSON_NESTING,
    STRICT_JSON_DECODE_HOOKS,
    balanced_json_container_end,
    json_nesting_within_limit,
)
from skillevaluator.inference.retry import RetryConfig, resolve_retry_config, retry_call_with_backoff
from skillevaluator.inference.types import (
    EmptyLLMResponseError,
    LLMClientError,
    LLMClientRefusedError,
    LLMClientTruncatedError,
)
from skillevaluator.logging_config import get_logger
from skillevaluator.provider_config import (
    ANTHROPIC_SERVER_SIDE_FALLBACK_BETA,
    CHAT_DEFAULT_MODELS,
    MAX_COMPLETION_TOKENS,
    OPENAI_BASE_URL,
    ProviderConfig,
    ProviderConfigurationError,
    _supports_custom_temperature,
    anthropic_refusal_fallback_model,
    capability_model,
    completion_token_limit,
    effective_reasoning_effort,
    has_bedrock_bearer_token,
    is_claude_5_5_or_later,
    is_openai_reasoning_model,
    reasoning_model_override,
    resolve_extra_headers,
    resolve_llm_provider,
)

logger = get_logger(__name__)
# Let the global CLI verbosity control cache diagnostics.
cache_logger = logging.getLogger(f"{__package__}.prompt_cache")

_NATIVE_OPENAI_AUTHORITIES = frozenset({"api.openai.com", "api.openai.com:443"})
_NATIVE_OPENAI_PATHS = frozenset({"/v1", "/v1/"})

_BEDROCK_BEARER_TOKEN_ENV = "AWS_BEARER_TOKEN_BEDROCK"


class _BedrockTokenWindow:
    """Blank AWS_BEARER_TOKEN_BEDROCK while Bedrock calls are in flight, then restore it exactly.

    LiteLLM's Bedrock Responses route picks its token as `api_key or <this variable>`, so an empty
    `api_key` still falls back to a whitespace-only value and sends it as a Bearer header. LiteLLM
    has no per-call setting that skips that fallback. Concurrent calls share one blanked window:
    the first saves the value and the last puts it back.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holders = 0
        self._saved: str | None = None

    @contextmanager
    def blank(self) -> Iterator[None]:
        with self._lock:
            if self._holders == 0:
                self._saved = os.environ.get(_BEDROCK_BEARER_TOKEN_ENV)
                os.environ[_BEDROCK_BEARER_TOKEN_ENV] = ""
            self._holders += 1
        try:
            yield
        finally:
            with self._lock:
                self._holders -= 1
                if self._holders == 0:
                    if self._saved is None:
                        os.environ.pop(_BEDROCK_BEARER_TOKEN_ENV, None)
                    else:
                        os.environ[_BEDROCK_BEARER_TOKEN_ENV] = self._saved
                    self._saved = None


_bedrock_token_window = _BedrockTokenWindow()

_BEDROCK_RUNTIME_ENDPOINT = "AWS_BEDROCK_RUNTIME_ENDPOINT"
_BEDROCK_MANTLE_ENDPOINT = "BEDROCK_MANTLE_API_BASE"
_BEDROCK_PLATFORM_ENDPOINTS = ("ANTHROPIC_AWS_BASE_URL", "ANTHROPIC_AWS_API_BASE")


def _require_https_for_bedrock_bearer_endpoint(setting: str, endpoint: str | None) -> None:
    """Reject an active override before LiteLLM can send bearer credentials."""
    if not endpoint:
        return
    try:
        target = urlsplit(endpoint)
        uses_https = target.scheme == "https" and target.hostname is not None
    except ValueError:
        uses_https = False
    if not uses_https:
        raise LLMClientError(f"{setting} must use HTTPS with a Bedrock bearer token.")


def _bedrock_bearer_runtime_override(
    model: str,
    *,
    aws_region_name: str | None,
    aliases: Mapping[str, str],
    sdk_api_base: str | None,
    has_fallbacks: bool,
) -> str | None:
    """Validate the active LiteLLM route and return its explicit runtime override."""
    from litellm.llms.bedrock.common_utils import BedrockModelInfo
    from litellm.responses.bridge_check import responses_api_bridge_check
    from litellm.secret_managers.main import get_secret_str
    from litellm.types.router import GenericLiteLLMParams
    from litellm.utils import ProviderConfigManager, get_llm_provider

    if has_fallbacks:
        # A LiteLLM fallback can select a different route from the initial request.
        for setting in (_BEDROCK_RUNTIME_ENDPOINT, _BEDROCK_MANTLE_ENDPOINT, *_BEDROCK_PLATFORM_ENDPOINTS):
            _require_https_for_bedrock_bearer_endpoint(setting, get_secret_str(setting))
        _require_https_for_bedrock_bearer_endpoint("LiteLLM api_base", sdk_api_base)

    # Resolve the Mantle region with the same request parameter as the completion.
    params = GenericLiteLLMParams(aws_region_name=aws_region_name)
    model, provider, _, api_base = get_llm_provider(model=aliases.get(model, model), litellm_params=params)
    if provider not in {"bedrock", "bedrock_mantle"}:
        return None

    # LiteLLM can select Responses first and fall back to chat for a chat-only model.
    model_info, model = responses_api_bridge_check(model, provider, api_base=api_base)
    native_responses = False
    if model_info.get("mode") == "responses":
        model, provider, _, api_base = get_llm_provider(
            model=model, custom_llm_provider=provider, api_base=api_base, litellm_params=params
        )
        native_responses = (
            ProviderConfigManager.get_provider_responses_api_config(provider, model=model, api_base=api_base)
            is not None
        )
        if not native_responses and model in aliases:
            # The reverse bridge calls completion again with the stripped model and provider.
            model, provider, _, api_base = get_llm_provider(
                model=aliases[model], custom_llm_provider=provider, api_base=api_base, litellm_params=params
            )
    route = BedrockModelInfo.get_bedrock_route(model) if not native_responses else None

    if provider == "bedrock_mantle" or route == "mantle":
        settings = (_BEDROCK_MANTLE_ENDPOINT,)
        if provider == "bedrock_mantle" and not native_responses:
            api_base = api_base or sdk_api_base
    elif route == "claude_platform":
        settings = _BEDROCK_PLATFORM_ENDPOINTS
        api_base = api_base or sdk_api_base
    else:
        settings = (_BEDROCK_RUNTIME_ENDPOINT,)

    if api_base:
        _require_https_for_bedrock_bearer_endpoint("LiteLLM api_base", api_base)
        return None
    for setting in settings:
        if endpoint := get_secret_str(setting):
            _require_https_for_bedrock_bearer_endpoint(setting, endpoint)
            # Leave URL normalization to the SDK for Mantle and Claude Platform.
            return endpoint if setting == _BEDROCK_RUNTIME_ENDPOINT else None
    return None


def _effective_openai_base_url(explicit_base_url: str | None) -> str:
    if explicit_base_url is not None:
        return explicit_base_url
    return os.environ.get("OPENAI_BASE_URL", OPENAI_BASE_URL)


def _is_canonical_openai_base_url(base_url: str | None) -> bool:
    if (
        not isinstance(base_url, str)
        or base_url != base_url.strip()
        or any(ord(character) < 0x20 or ord(character) == 0x7F for character in base_url)
        or any(delimiter in base_url for delimiter in ("?", "#", ";", "\\"))
    ):
        return False

    try:
        endpoint = urlsplit(base_url)
        endpoint_port = endpoint.port
    except (TypeError, ValueError):
        return False

    return (
        endpoint.scheme.casefold() == "https"
        and endpoint.netloc.casefold() in _NATIVE_OPENAI_AUTHORITIES
        and endpoint.hostname is not None
        and endpoint.hostname.casefold() == "api.openai.com"
        and endpoint_port in {None, 443}
        and endpoint.path in _NATIVE_OPENAI_PATHS
        and endpoint.username is None
        and endpoint.password is None
        and not endpoint.query
        and not endpoint.fragment
    )


def _is_native_openai_endpoint(config: ProviderConfig) -> bool:
    return config.provider.casefold() == "openai" and _is_canonical_openai_base_url(config.base_url)


# Azure OpenAI's reasoning deployments enforce the same max_completion_tokens requirement as native OpenAI.
_AZURE_OPENAI_HOST_SUFFIXES = (".openai.azure.com", ".cognitiveservices.azure.com")


def _is_azure_openai_base_url(base_url: str | None) -> bool:
    if (
        not isinstance(base_url, str)
        or base_url != base_url.strip()
        or any(ord(character) < 0x20 or ord(character) == 0x7F for character in base_url)
        or any(delimiter in base_url for delimiter in ("?", "#", ";", "\\"))
    ):
        return False

    try:
        endpoint = urlsplit(base_url)
        endpoint_port = endpoint.port
    except (TypeError, ValueError):
        return False

    return (
        endpoint.scheme.casefold() == "https"
        and endpoint.hostname is not None
        and endpoint.hostname.casefold().endswith(_AZURE_OPENAI_HOST_SUFFIXES)
        and endpoint_port in {None, 443}
        and endpoint.path.rstrip("/") == "/openai/v1"
        and endpoint.username is None
        and endpoint.password is None
        and not endpoint.query
        and not endpoint.fragment
    )


def _is_azure_openai_endpoint(config: ProviderConfig) -> bool:
    return config.provider.casefold() == "openai-compatible" and _is_azure_openai_base_url(config.base_url)


def _sdk_targets_native_openai(client: Any) -> bool:
    try:
        request_url = str(client.base_url.join("chat/completions"))
    except (AttributeError, TypeError, ValueError):
        return False
    suffix = "/chat/completions"
    return request_url.endswith(suffix) and _is_canonical_openai_base_url(request_url[: -len(suffix)])


def _is_native_anthropic_endpoint(config: ProviderConfig) -> bool:
    return config.provider == "anthropic" and (
        not config.base_url or urlsplit(config.base_url).hostname == "api.anthropic.com"
    )


def _token_limit_kwargs(config: ProviderConfig, max_tokens: int | None) -> dict[str, int]:
    if max_tokens is None:
        return {}
    model = capability_model(config)
    max_tokens = completion_token_limit(model, max_tokens)
    if is_openai_reasoning_model(model) and (_is_native_openai_endpoint(config) or _is_azure_openai_endpoint(config)):
        return {"max_completion_tokens": max_tokens}
    return {"max_tokens": max_tokens}


# The Anthropic SDK refuses a non-streaming request above 21,333 output tokens
# (its estimate exceeds 10 minutes) before sending it, so a raised reasoning
# budget is capped on that transport.
_ANTHROPIC_NONSTREAMING_MAX_TOKENS = 16384


def _anthropic_max_tokens(model: str, max_tokens: int) -> int:
    """Clamp ``max_tokens`` to the Anthropic SDK's per-model non-streaming limit.

    The SDK refuses a non-streaming request above that limit (8,192 for
    Claude Opus 4 and 4.1) before sending it.
    """
    try:
        from anthropic._constants import MODEL_NONSTREAMING_TOKENS
    except ImportError:
        return max_tokens
    limit = MODEL_NONSTREAMING_TOKENS.get(model)
    return min(max_tokens, limit) if isinstance(limit, int) else max_tokens


def _temperature_kwargs(model: str, temperature: float | None) -> dict[str, float]:
    if temperature is None or not _supports_custom_temperature(model):
        return {}
    return {"temperature": temperature}


class SchemaTargetKey(NamedTuple):
    """Identify a provider, base URL, and model target for schema capability memoization."""

    provider: str
    base_url: str
    model: str


_SCHEMA_UNSUPPORTED_TARGETS: set[SchemaTargetKey | tuple[str, str, str]] = set()


def _build_openai_response_format(schema: dict[str, Any], schema_name: str = "judge_response") -> dict[str, Any]:
    """Build OpenAI-compatible JSON schema response_format payload."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": schema,
        },
    }


def _build_anthropic_output_config(schema: dict[str, Any]) -> dict[str, Any]:
    """Build Anthropic Messages API output_config payload."""
    return {
        "format": {
            "type": "json_schema",
            "schema": schema,
        }
    }


_UNSUPPORTED_REASON_INDICATORS: tuple[str, ...] = (
    "unsupported",
    "not supported",
    "extra input",
    "extra inputs",
    "unknown parameter",
    "unknown field",
    "unknown argument",
    "unrecognized request argument",
    "unrecognized parameter",
    "unexpected keyword argument",
    "unexpected argument",
    "invalid parameter",
    "invalid argument",
    "not permitted",
    "not allowed",
    "disallowed",
    "unavailable",
)

# Gateways can turn a schema into a forced tool call, so a tool_choice rejection is a schema rejection too.
_SCHEMA_OPTION_PATTERN = (
    r"(?:response_format|response format|output_config|json_schema|structured[_ ]outputs?|tool_choice)"
)
_SCHEMA_REJECTION_REASON = (
    r"(?:unsupported|not supported|unavailable|not permitted|not allowed|disallowed|"
    r"unknown (?:parameter|field|argument)|unrecognized (?:request argument|parameter)|"
    r"unexpected (?:keyword )?argument|extra inputs?(?: are not permitted)?)"
)
_SCHEMA_REJECTION_AFTER_OPTION = re.compile(
    rf"\b{_SCHEMA_OPTION_PATTERN}\b(?:\.[a-z0-9_]+)*"
    rf"(?:\s+type)?"
    rf"(?:\s+of\s+type\s+['\"]?[a-z0-9_]+['\"]?)?"
    rf"\s*(?:(?:is|are|was|were)\s+(?:an?\s+)?|:\s*)?"
    rf"{_SCHEMA_REJECTION_REASON}\b",
    re.IGNORECASE,
)
_SCHEMA_REJECTION_BEFORE_OPTION = re.compile(
    rf"\b(?:unsupported|not supported|unavailable|extra inputs?(?: are not permitted)?|"
    rf"unknown (?:parameter|field|argument)|unrecognized (?:request argument|parameter)|"
    rf"unexpected (?:keyword argument|argument)|invalid (?:parameter|argument)|"
    rf"not permitted|not allowed|disallowed)\b"
    rf"(?:\s+supplied)?[\s:'\"\[\]{{}}(),-]{{0,32}}\b{_SCHEMA_OPTION_PATTERN}\b",
    re.IGNORECASE,
)


def _message_rejects_schema_option(text: str, param: str | None = None) -> bool:
    """Match a rejection of the schema option itself, not unrelated error text."""
    if param:
        if not re.search(rf"\b{_SCHEMA_OPTION_PATTERN}\b", param, re.IGNORECASE):
            return False
        return any(indicator in text.lower() for indicator in _UNSUPPORTED_REASON_INDICATORS)
    return bool(_SCHEMA_REJECTION_AFTER_OPTION.search(text) or _SCHEMA_REJECTION_BEFORE_OPTION.search(text))


def _is_schema_unsupported_error(exc: Exception) -> bool:
    """Determine whether an exception indicates structured output schema is unsupported."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is None and isinstance(exc, urllib.error.HTTPError):
        status_code = exc.code

    is_type_error = isinstance(exc, TypeError)
    if status_code not in {400, 422} and not is_type_error:
        return False

    parts: list[str] = [str(exc), getattr(exc, "message", "")]
    error_param: str | None = None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        parts.append(str(body))
        error_dict = body.get("error")
        if isinstance(error_dict, dict):
            parts.append(str(error_dict.get("message", "")))
            param = error_dict.get("param")
            if isinstance(param, str):
                error_param = param
    elif isinstance(body, str):
        parts.append(body)

    response = getattr(exc, "response", None)
    if response is not None:
        text = getattr(response, "text", None)
        if isinstance(text, str):
            parts.append(text)

    if isinstance(exc, urllib.error.HTTPError):
        try:
            body_bytes = exc.read()
            exc.fp = io.BytesIO(body_bytes)
            parts.append(body_bytes.decode("utf-8", "replace"))
        except Exception:
            pass

    full_text = " ".join(part for part in parts if part)
    return _message_rejects_schema_option(full_text, error_param)


def _call_with_schema_fallback(
    call_fn: Any,
    build_kwargs: Callable[[bool], dict[str, Any]],
    *,
    target_key: SchemaTargetKey,
    use_schema: bool,
) -> Any:
    """Invoke call_fn and downgrade to prompt-only on confirmed HTTP 400/422 schema errors.

    ``build_kwargs(include_schema)`` returns the provider request with or
    without its structured-output option, so each provider keeps its other
    request fields on the downgrade.
    """
    try:
        return call_fn(**build_kwargs(use_schema))
    except Exception as exc:
        if use_schema and _is_schema_unsupported_error(exc):
            logger.warning(
                "Structured output schema unsupported by provider=%s model=%s; "
                "downgrading to prompt-only JSON and memoizing target.",
                target_key.provider,
                target_key.model,
            )
            result = call_fn(**build_kwargs(False))
            _SCHEMA_UNSUPPORTED_TARGETS.add(target_key)
            return result
        raise


# OpenAI-compatible finish_reason and Anthropic stop_reason values.
_REFUSAL_STOP_REASONS = frozenset({"content_filter", "refusal"})
_TRUNCATION_STOP_REASONS = frozenset({"length", "max_tokens"})


def _checked_content(content: str, stop_reason: object, refusal: object = None) -> str:
    """Return model text, raising typed errors for refusals, truncation and empty replies."""
    if stop_reason in _REFUSAL_STOP_REASONS or (isinstance(refusal, str) and refusal):
        raise LLMClientRefusedError(f"LLM provider declined the request (stop reason: {stop_reason})")
    if stop_reason in _TRUNCATION_STOP_REASONS:
        raise LLMClientTruncatedError("LLM response stopped at the output-token limit", content)
    if not content:
        raise EmptyLLMResponseError("LLM returned empty response content")
    return content


_CHAT_TURN_ROLES = frozenset({"user", "assistant"})


def _split_chat_history(messages: Sequence[Mapping[str, str]]) -> tuple[str | None, list[dict[str, str]]]:
    """Split an OpenAI-style history into its leading system text and its conversation turns."""
    if not messages:
        raise LLMClientError("chat requires at least one message")
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role") if isinstance(message, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str):
            raise LLMClientError("chat message content must be a string")
        if role == "system":
            if turns:
                raise LLMClientError("chat system messages must come before the user and assistant turns")
            system_parts.append(content)
        elif role in _CHAT_TURN_ROLES:
            turns.append({"role": str(role), "content": content})
        else:
            raise LLMClientError("chat message role must be system, user or assistant")
    if not turns:
        raise LLMClientError("chat requires at least one user or assistant message")
    return ("\n\n".join(system_parts) if system_parts else None), turns


def _chat_messages(system_prompt: str | None, turns: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return an OpenAI-style message list: the optional system message, then the turns."""
    system = [{"role": "system", "content": system_prompt}] if system_prompt is not None else []
    return [*system, *(dict(turn) for turn in turns)]


def _anthropic_served_model(response: Any, *, requested_fallback: bool) -> str | None:
    """Return the model that wrote an Anthropic reply when it can differ from the requested one.

    A server-side ``fallback`` block names the model that took over. A turn
    served by sticky routing, which sends repeats of a fallen-back request
    straight to the fallback model, carries no block. For a request that asked
    for server-side fallback, the top-level ``model`` then names the model
    that wrote the reply. ``None`` means the requested model answered.
    """
    served_model = None
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) != "fallback":
            continue
        served = getattr(block, "to", None)
        model = served.get("model") if isinstance(served, dict) else getattr(served, "model", None)
        if isinstance(model, str) and model:
            served_model = model
    if served_model is None and requested_fallback:
        model = getattr(response, "model", None)
        if isinstance(model, str) and model:
            served_model = model
    return served_model


def _extract_choice_content(response: Any) -> str:
    choices = getattr(response, "choices", None) or []
    first_choice = choices[0] if choices else None
    message = getattr(first_choice, "message", None) if first_choice is not None else None
    content = getattr(message, "content", None) if message is not None else ""
    return _checked_content(
        content.strip() if content else "",
        getattr(first_choice, "finish_reason", None),
        getattr(message, "refusal", None),
    )


_JSON_CONTAINER_START = re.compile(r"[{\[]")


def _embedded_json_objects(text: str) -> list[dict[str, Any]]:
    """Return the complete top-level JSON objects embedded in prose.

    Each ``{`` or ``[`` starts a string-aware balanced span that is decoded as a
    whole and then skipped, so nothing nested inside a span is ever promoted:
    not the members of a valid object or array, and not an object inside a
    span that fails to decode. Decoded arrays are not counted, so chunk
    citations such as ``[1]`` stay harmless. A span that never closes, closes
    with a mismatched bracket or nests too deeply ends the scan, because its
    extent is unknown. Spans never overlap, so the work stays linear in the
    reply length.
    """
    objects: list[dict[str, Any]] = []
    cursor = 0
    while (match := _JSON_CONTAINER_START.search(text, cursor)) is not None:
        start = match.start()
        end = balanced_json_container_end(text, start)
        if end is None:
            break
        try:
            value = json.loads(text[start:end], **STRICT_JSON_DECODE_HOOKS)
        except (RecursionError, ValueError):
            value = None
        if isinstance(value, dict):
            objects.append(value)
        cursor = end
    return objects


def _single_json_reply(reply: str) -> Any:
    """Parse a judge reply: JSON, optionally inside one fence around the whole reply.

    Without structured output a model can put a line of prose before the
    object. That reply is accepted only when a scan of the whole original reply
    reaches its end and finds exactly one answer: an object, or a list of
    objects such as the dimensions list. A draft followed by another answer,
    inside or outside a fence, or a bracket that never closes, is rejected as
    ambiguous. A bracketed span that is not JSON, such as prose wrapped in
    ``[...]``, is scanned inside, so an answer it wraps still counts. Lists of
    plain values such as a ``[1]`` citation are ignored.
    """
    content = reply.strip().lstrip("\ufeff")
    if content.startswith("```") and content.endswith("```") and "\n" in content:
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(content)
    except ValueError:
        answers: list[Any] = []
        cursor = 0
        while (match := _JSON_CONTAINER_START.search(reply, cursor)) is not None:
            end = balanced_json_container_end(reply, match.start())
            if end is None:
                raise
            try:
                value = json.loads(reply[match.start() : end], **STRICT_JSON_DECODE_HOOKS)
            except (RecursionError, ValueError):
                # Not JSON as a whole: look inside it for a wrapped answer.
                cursor = match.start() + 1
                continue
            if isinstance(value, dict) or (
                isinstance(value, list) and value and all(isinstance(item, dict) for item in value)
            ):
                answers.append(value)
            cursor = end
        if len(answers) != 1:
            raise
        return answers[0]


class LLMClient:
    """Public-provider client for chat completions.

    Supports two usage modes:

    1. **Direct** -- call :meth:`completions` or
       :meth:`extract_json_from_response` with explicit prompts, or
       :meth:`chat` with a multi-turn history.
    2. **Template-method** -- subclass and override
       :meth:`get_system_prompt`, :meth:`create_user_prompt`,
       :meth:`parse_response`, and :meth:`get_fallback_response`, then
       call :meth:`process`.

    Subclasses may override the ``default_*`` class attributes to change
    model, token limit, temperature, or reasoning effort without touching
    ``__init__``, and set ``response_schema`` to request structured output
    from :meth:`process`. A subclass whose :meth:`parse_response` keeps the
    complete entries of a cut-off reply sets ``salvage_truncated_response``.
    A subclass that sets ``reasoning_max_tokens`` gets that larger default
    budget for each request whose resolved model matches one of its
    ``reasoning_model_markers``; an explicit ``max_tokens`` skips that default
    adjustment, subject to provider and model limits.
    """

    default_model: str | None = None
    default_max_tokens: int | None = None
    default_temperature: float | None = LLM_VERIFY_TEMPERATURE
    reasoning_max_tokens: int | None = None
    reasoning_model_markers: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    response_schema: dict[str, Any] | None = None
    schema_name: str = "judge_response"
    salvage_truncated_response: bool = False

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        retry_max_delay: float | None = None,
        http_client: Any = None,
        timeout: float | None = None,
        allow_refusal_fallback: bool = True,
    ) -> None:
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._max_tokens = max_tokens if max_tokens is not None else self.default_max_tokens
        self._max_tokens_explicit = max_tokens is not None
        self._temperature = temperature if temperature is not None else self.default_temperature
        self._reasoning_effort = reasoning_effort if reasoning_effort is not None else self.default_reasoning_effort
        retry_cfg = resolve_retry_config()
        self._retry_config = RetryConfig(
            max_retries=max_retries if max_retries is not None else retry_cfg.max_retries,
            base_delay=retry_base_delay if retry_base_delay is not None else retry_cfg.base_delay,
            max_delay=retry_max_delay if retry_max_delay is not None else retry_cfg.max_delay,
        )
        self._allow_refusal_fallback = allow_refusal_fallback
        self._http_client = http_client
        # Seconds for each provider request, Bedrock's litellm call included;
        # None keeps the provider default. The OpenAI and Anthropic SDKs ignore
        # an http_client's timeout that equals httpx's 5-second default, so the
        # bound is passed explicitly instead of inherited from the client.
        self._timeout = timeout
        self._client: Any = None
        self._client_lock = threading.Lock()
        self._provider_config: ProviderConfig | None = None
        self._provider_config_lock = threading.Lock()
        self.last_failure: str | None = None
        # Per thread, because one client can serve concurrent calls.
        self._call_state = threading.local()

    # -- public read-only properties for introspection --------------------

    @property
    def model(self) -> str:
        return self._model or self._resolved_config().model

    @property
    def provider(self) -> str:
        return self._resolved_config().provider

    @property
    def model_used(self) -> str | None:
        """Return the model that answered this thread's last :meth:`completions` or :meth:`chat` call.

        For an Anthropic reply, a server-side ``fallback`` content block names
        the model that answered, on any endpoint. Only a native Claude API
        request for a Claude 5.5 or later model, which asks for server-side
        fallback, also reads the reply's top-level ``model`` when there is no
        block. Otherwise it is the configured model. ``None`` before a call
        succeeds and after a call fails, except that :meth:`process` names the
        model that wrote a reply cut off at the output-token limit when it
        keeps that reply's complete entries.
        """
        return getattr(self._call_state, "model_used", None)

    @property
    def base_url(self) -> str | None:
        return self._base_url or self._resolved_config().base_url

    @property
    def api_key(self) -> str | None:
        return self._api_key or self._resolved_config().api_key

    @property
    def temperature(self) -> float | None:
        return self._temperature

    @property
    def reasoning_effort(self) -> str | None:
        """Return the reasoning effort sent to the resolved model, or ``None`` for its default."""
        config = self._resolved_config()
        return effective_reasoning_effort(config.provider, capability_model(config), self._reasoning_effort)

    @property
    def max_retries(self) -> int:
        """Return the maximum number of retry attempts for transient errors."""
        return self._retry_config.max_retries

    @property
    def retry_base_delay(self) -> float:
        """Return the initial base backoff delay in seconds."""
        return self._retry_config.base_delay

    @property
    def retry_max_delay(self) -> float:
        """Return the maximum delay ceiling in seconds for a retry backoff."""
        return self._retry_config.max_delay

    # -- client management ------------------------------------------------

    def _resolved_config(self) -> ProviderConfig:
        """Resolve and cache the selected public provider configuration."""
        with self._provider_config_lock:
            if self._provider_config is None:
                self._provider_config = self._load_provider_config()
            return self._provider_config

    def _load_provider_config(self) -> ProviderConfig:
        if self._api_key or self._base_url:
            base_url = _effective_openai_base_url(self._base_url)
            provider = "openai" if _is_canonical_openai_base_url(base_url) else "openai-compatible"
            model = self._model or self.default_model or CHAT_DEFAULT_MODELS[provider]
            try:
                extra_headers = resolve_extra_headers() if provider == "openai-compatible" else ()
            except ProviderConfigurationError as exc:
                raise LLMClientError(str(exc)) from exc
            return ProviderConfig(
                provider=provider,
                model=model,
                api_key=self._api_key,
                base_url=base_url,
                litellm_model=f"openai/{model}",
                extra_headers=extra_headers,
                reasoning_model=reasoning_model_override(model) if provider == "openai-compatible" else None,
            )

        try:
            config = resolve_llm_provider()
        except ProviderConfigurationError as exc:
            raise LLMClientError(str(exc)) from exc
        if self._model:
            reasoning_model = reasoning_model_override(self._model) if config.provider == "openai-compatible" else None
            config = replace(
                config,
                model=self._model,
                litellm_model=_litellm_model(config.provider, self._model),
                reasoning_model=reasoning_model,
            )
        return config

    def _request_max_tokens(self, config: ProviderConfig) -> int | None:
        """Return the output-token budget for a request to the resolved target.

        An explicit ``max_tokens`` skips this default adjustment. Provider and
        model limits still apply. Otherwise a subclass that sets
        ``reasoning_max_tokens`` gets that budget when the resolved model --
        or its declared ``reasoning_model``, for a deployment name that does
        not itself match -- matches one of its ``reasoning_model_markers``,
        capped on the Anthropic transport.
        """
        if self.reasoning_max_tokens is None or self._max_tokens_explicit:
            return self._max_tokens
        model = capability_model(config).lower()
        if not any(marker in model for marker in self.reasoning_model_markers):
            return self._max_tokens
        budget = max(self._max_tokens or 0, self.reasoning_max_tokens)
        if config.provider == "anthropic":
            return min(budget, _ANTHROPIC_NONSTREAMING_MAX_TOKENS)
        return budget

    def _get_client(self) -> Any:
        """Lazily construct the SDK client for the selected provider."""
        if self._client is not None:
            return self._client

        # Tier 2 workers share this client. Construct one SDK connection pool,
        # but release the lock before any worker sends a completion request.
        with self._client_lock:
            if self._client is None:
                self._client = self._create_client()
            return self._client

    def _create_client(self) -> Any:
        """Build and validate a client before publishing it to other threads."""
        config = self._resolved_config()

        if config.provider == "bedrock":
            return config

        if not config.api_key:
            raise LLMClientError(f"No API key resolved for {config.provider}.")

        if config.provider == "anthropic":
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise LLMClientError(
                    "The 'anthropic' package is required for Anthropic LLM operations. Install with: pip install 'skillevaluator[llm]'"
                ) from exc
            client_kwargs: dict[str, Any] = {"api_key": config.api_key, "max_retries": 0}
            if config.base_url:
                client_kwargs["base_url"] = config.base_url
            if self._http_client is not None:
                client_kwargs["http_client"] = self._http_client
            if self._timeout is not None:
                client_kwargs["timeout"] = self._timeout
            return Anthropic(**client_kwargs)

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMClientError(
                "The 'openai' package is required for LLM operations. Install it with: pip install openai"
            ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": config.api_key,
            "base_url": config.base_url,
            "max_retries": 0,
        }
        if self._http_client is not None:
            client_kwargs["http_client"] = self._http_client
        if self._timeout is not None:
            client_kwargs["timeout"] = self._timeout
        if config.provider == "openai-compatible" and config.extra_headers:
            client_kwargs["default_headers"] = config.extra_headers_dict()
        if config.provider == "aimlapi":
            from skillevaluator.utils.aimlapi_client import AIMLAPIOpenAI

            client = AIMLAPIOpenAI(**client_kwargs)
        else:
            client = OpenAI(**client_kwargs)
        if (
            config.base_url is not None
            and not _is_canonical_openai_base_url(config.base_url)
            and _sdk_targets_native_openai(client)
        ):
            client.close()
            raise LLMClientError(
                f"OpenAI base URL is a noncanonical alias for the native OpenAI endpoint. Use {OPENAI_BASE_URL}."
            )
        return client

    # -- direct-use methods -----------------------------------------------

    def completions(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_response",
    ) -> str:
        """Send a chat completion request and return the response text.

        Raises :class:`LLMClientError` when the response is empty. On success
        :attr:`model_used` names the model that answered.
        """
        return self._complete_messages(
            system_prompt,
            [{"role": "user", "content": user_prompt}],
            response_schema=response_schema,
            schema_name=schema_name,
        )

    def chat(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Send a multi-turn conversation and return the reply text.

        ``messages`` is an OpenAI-style history: optional leading ``system``
        messages, then ``user`` and ``assistant`` turns. Anthropic receives the
        system text in its separate ``system`` field. On the native Anthropic
        endpoint, nonblank system text gets a prompt-cache breakpoint. An
        eligible prefix costs more to write and less to read within the
        provider's five-minute cache lifetime.

        Retries, the typed refusal, truncation and empty-reply errors, Anthropic
        server-side fallback and the ADC token refresh work as in
        :meth:`completions`, and provider SDK errors are raised unchanged after
        the retries. An invalid history raises :class:`LLMClientError` before any
        client is created. On success :attr:`model_used` names the model that
        answered.
        """
        self._call_state.model_used = None
        system_prompt, turns = _split_chat_history(messages)
        return self._complete_messages(system_prompt, turns, cache_system_prompt=True)

    def _complete_messages(
        self,
        system_prompt: str | None,
        turns: list[dict[str, str]],
        *,
        response_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_response",
        cache_system_prompt: bool = False,
    ) -> str:
        """Send ``turns`` after an optional system prompt and return the response text.

        With *cache_system_prompt*, the native Anthropic endpoint gets a prompt
        cache breakpoint on the system text, which every turn of a chat resends.
        """
        self._call_state.model_used = None
        config = self._resolved_config()
        client = self._get_client()
        target_key = SchemaTargetKey(config.provider, config.base_url or "", config.model)
        max_tokens = self._request_max_tokens(config)
        reasoning_effort = self.reasoning_effort
        answered_by = config.model

        def _invoke_provider() -> str:
            nonlocal answered_by
            use_schema = response_schema is not None and target_key not in _SCHEMA_UNSUPPORTED_TARGETS
            if config.provider == "anthropic":
                fallback_model = (
                    anthropic_refusal_fallback_model(config.model)
                    if self._allow_refusal_fallback
                    and is_claude_5_5_or_later(config.model)
                    and _is_native_anthropic_endpoint(config)
                    else None
                )
                requests_fallback = fallback_model is not None
                system: str | list[dict[str, Any]] | None = system_prompt
                cache_system = (
                    cache_system_prompt
                    and system_prompt is not None
                    and bool(system_prompt.strip())
                    and _is_native_anthropic_endpoint(config)
                )
                if cache_system:
                    system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]

                def _anthropic_kwargs(include_schema: bool) -> dict[str, Any]:
                    call_kwargs: dict[str, Any] = {
                        "model": config.model,
                        "max_tokens": _anthropic_max_tokens(config.model, max_tokens or MAX_COMPLETION_TOKENS),
                        **({"system": system} if system is not None else {}),
                        "messages": [dict(turn) for turn in turns],
                        **_temperature_kwargs(config.model, self._temperature),
                    }
                    output_config: dict[str, Any] = {}
                    if include_schema and response_schema is not None:
                        output_config.update(_build_anthropic_output_config(response_schema))
                    if reasoning_effort is not None:
                        output_config["effort"] = reasoning_effort
                    if output_config:
                        call_kwargs["output_config"] = output_config
                    if requests_fallback:
                        # Server-side fallback (beta): a safety-classifier refusal is retried on
                        # the fallback model within the same call. Older SDKs lack typed fields.
                        call_kwargs["extra_headers"] = {"anthropic-beta": ANTHROPIC_SERVER_SIDE_FALLBACK_BETA}
                        call_kwargs["extra_body"] = {"fallbacks": [{"model": fallback_model}]}
                    return call_kwargs

                response = _call_with_schema_fallback(
                    client.messages.create,
                    _anthropic_kwargs,
                    target_key=target_key,
                    use_schema=use_schema,
                )
                if cache_system:
                    usage = getattr(response, "usage", None)
                    tokens_written = getattr(usage, "cache_creation_input_tokens", None)
                    tokens_read = getattr(usage, "cache_read_input_tokens", None)
                    if tokens_written is not None or tokens_read is not None:
                        cache_logger.debug(
                            "Anthropic prompt cache tokens written=%s, read=%s", tokens_written, tokens_read
                        )
                answered_by = _anthropic_served_model(response, requested_fallback=requests_fallback) or config.model
                content = "".join(
                    str(block.text) for block in response.content if getattr(block, "type", None) == "text"
                )
                return _checked_content(content.strip(), getattr(response, "stop_reason", None))
            if config.provider == "bedrock":
                try:
                    import litellm

                    completion = litellm.completion
                except ImportError as exc:
                    raise LLMClientError(
                        "The 'litellm' package is required for Bedrock LLM operations. Install with: pip install 'skillevaluator[llm]'"
                    ) from exc
                # LiteLLM can load environment variables on its first import.
                has_bearer_token = has_bedrock_bearer_token()
                endpoint = None
                if has_bearer_token:
                    endpoint = _bedrock_bearer_runtime_override(
                        config.litellm_model,
                        aws_region_name=config.region,
                        aliases=litellm.model_alias_map or {},
                        sdk_api_base=litellm.api_base,
                        has_fallbacks=bool(litellm.model_fallbacks),
                    )
                # LiteLLM sends a whitespace-only AWS_BEARER_TOKEN_BEDROCK as a blank Bearer header.
                # An empty key makes it sign with the IAM credentials, as it does for an unset variable.
                # The Responses route also reads the variable itself, so hide it for the call.
                ignore_blank_token = _BEDROCK_BEARER_TOKEN_ENV in os.environ and not has_bearer_token
                with _bedrock_token_window.blank() if ignore_blank_token else nullcontext():
                    response = completion(
                        model=config.litellm_model,
                        messages=_chat_messages(system_prompt, turns),
                        aws_region_name=config.region,
                        **({"aws_bedrock_runtime_endpoint": endpoint} if endpoint else {}),
                        **({"api_key": ""} if ignore_blank_token else {}),
                        **_temperature_kwargs(config.model, self._temperature),
                        **_token_limit_kwargs(config, max_tokens),
                        **({"timeout": self._timeout} if self._timeout is not None else {}),
                    )
                return _extract_choice_content(response)

            def _openai_kwargs(include_schema: bool) -> dict[str, Any]:
                call_kwargs: dict[str, Any] = {
                    "model": config.model,
                    "stream": False,
                    "messages": _chat_messages(system_prompt, turns),
                    **_temperature_kwargs(capability_model(config), self._temperature),
                    **_token_limit_kwargs(config, max_tokens),
                    **({"reasoning_effort": reasoning_effort} if reasoning_effort is not None else {}),
                }
                if include_schema and response_schema is not None:
                    call_kwargs["response_format"] = _build_openai_response_format(response_schema, schema_name)
                return call_kwargs

            def _create_chat_completion() -> Any:
                return _call_with_schema_fallback(
                    client.chat.completions.create,
                    _openai_kwargs,
                    target_key=target_key,
                    use_schema=use_schema,
                )

            try:
                response = _create_chat_completion()
            except Exception as exc:
                from skillevaluator.provider_config import _get_google_access_token

                if config.credential_env == "ADC":
                    from openai import AuthenticationError

                    if isinstance(exc, AuthenticationError) or getattr(exc, "status_code", None) == 401:
                        new_token = _get_google_access_token()
                        if new_token:
                            import dataclasses

                            client.api_key = new_token
                            self._provider_config = dataclasses.replace(config, api_key=new_token)
                            if self._api_key is not None:
                                self._api_key = new_token
                            response = _create_chat_completion()
                        else:
                            raise
                    else:
                        raise
                else:
                    raise
            return _extract_choice_content(response)

        try:
            content = retry_call_with_backoff(_invoke_provider, config=self._retry_config)
        except LLMClientTruncatedError as exc:
            # The partial reply still came from a known model; a caller that
            # keeps its complete entries can name that model.
            exc.model_used = answered_by
            raise
        self._call_state.model_used = answered_by
        return content

    def extract_json_from_response(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        response_schema: dict[str, Any] | None = None,
        schema_name: str = "judge_response",
    ) -> dict:
        """Send a completion and parse one unambiguous JSON object from the response.

        The whole reply, optionally in a Markdown fence, is parsed first. Models
        without structured output (Bedrock, or after a schema downgrade) may
        still wrap the object in prose; exactly one embedded object is then
        accepted, while several objects remain an error rather than a guess.
        """
        raw = self.completions(system_prompt, user_prompt, response_schema=response_schema, schema_name=schema_name)

        cleaned = raw.strip()
        if cleaned.endswith("```") and re.match(r"^`{3,}[ \t]*[\w+.-]*[ \t]*\r?\n", cleaned):
            cleaned = cleaned.partition("\n")[2].rsplit("```", 1)[0].strip()

        try:
            if not json_nesting_within_limit(cleaned):
                raise ValueError(f"JSON nests deeper than {MAX_JSON_NESTING} levels")
            return json.loads(cleaned, **STRICT_JSON_DECODE_HOOKS)
        except (RecursionError, ValueError) as e:
            objects = _embedded_json_objects(raw)
            if len(objects) == 1:
                return objects[0]
            detail = f"found {len(objects)} JSON objects; expected exactly one" if objects else str(e)
            raise LLMClientError(f"LLM returned invalid JSON: {detail}\nRaw: {raw[:500]}") from e

    # -- template-method hooks (override in subclasses) -------------------

    def get_system_prompt(self) -> str:
        """Return the system-role prompt.  Override in subclasses."""
        raise NotImplementedError("Subclasses must implement get_system_prompt for template-method usage")

    def create_user_prompt(self, **kwargs: Any) -> str:
        """Build the user-role prompt.  Override in subclasses."""
        raise NotImplementedError("Subclasses must implement create_user_prompt for template-method usage")

    def parse_response(self, response_text: str, **kwargs: Any) -> Any:
        """Parse the raw LLM response text.  Override in subclasses."""
        raise NotImplementedError("Subclasses must implement parse_response for template-method usage")

    def _parse_truncated_response(self, response_text: str, **kwargs: Any) -> Any:
        """Parse kept partial evidence; subclasses can reject unusable salvage."""
        return self.parse_response(response_text, **kwargs)

    def get_fallback_response(self, **kwargs: Any) -> Any:
        """Return a safe fallback result.  Override in subclasses."""
        raise NotImplementedError("Subclasses must implement get_fallback_response for template-method usage")

    # -- template-method orchestrator -------------------------------------

    def process(self, **kwargs: Any) -> Any:
        """Orchestrate a full LLM interaction: prompt -> call -> parse.

        On failure the fallback response is returned so callers always
        receive a usable result, and ``last_failure`` records a bounded
        diagnostic of the cause. When ``salvage_truncated_response`` is set,
        a reply cut off at the token limit is parsed for its complete entries
        instead, ``last_failure`` still records the truncation, and
        :attr:`model_used` names the model that wrote the reply.
        """
        self.last_failure = None
        try:
            system_prompt = self.get_system_prompt()
            user_prompt = self.create_user_prompt(**kwargs)
            raw = self.completions(
                system_prompt,
                user_prompt,
                response_schema=self.response_schema,
                schema_name=self.schema_name,
            )
            return self.parse_response(raw, **kwargs)
        except NotImplementedError:
            raise
        except Exception as exc:
            self.last_failure = llm_failure_diagnostic(exc)
            if isinstance(exc, LLMClientTruncatedError) and exc.content and self.salvage_truncated_response:
                logger.warning("LLM reply was truncated (%s) - trying to keep its complete entries", self.last_failure)
                try:
                    salvaged = self._parse_truncated_response(exc.content, **kwargs)
                except Exception:
                    pass
                else:
                    # The kept entries came from this model, which can be a
                    # server-side fallback rather than the configured model.
                    self._call_state.model_used = exc.model_used
                    return salvaged
            logger.warning("LLM call failed (%s) - using fallback response", self.last_failure)
            return self.get_fallback_response(**kwargs)


def _litellm_model(provider: str, model: str) -> str:
    if provider == "bedrock":
        return f"bedrock/{model}"
    if provider == "anthropic":
        return f"anthropic/{model}"
    return f"openai/{model}"
