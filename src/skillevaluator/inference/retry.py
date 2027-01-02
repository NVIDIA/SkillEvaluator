# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provide zero-dependency exponential backoff with full jitter and header-aware retry logic."""

from __future__ import annotations

import logging
import math
import os
import random
import ssl
import time
import urllib.error
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES: int = 3
DEFAULT_BASE_DELAY: float = 1.0
DEFAULT_MAX_DELAY: float = 30.0
# 501 Not Implemented and 505 HTTP Version Not Supported do not change on a retry.
_NON_RETRIABLE_5XX_STATUS_CODES: frozenset[int] = frozenset({501, 505})
_MAX_RETRIES_ENV: str = "SKILL_EVAL_LLM_MAX_RETRIES"
_BASE_DELAY_ENV: str = "SKILL_EVAL_LLM_RETRY_BASE_DELAY"
_MAX_DELAY_ENV: str = "SKILL_EVAL_LLM_RETRY_MAX_DELAY"


@dataclass(frozen=True)
class RetryConfig:
    """Hold configuration parameters for retry and exponential backoff."""

    max_retries: int = DEFAULT_MAX_RETRIES
    base_delay: float = DEFAULT_BASE_DELAY
    max_delay: float = DEFAULT_MAX_DELAY


def is_retriable_status_code(status_code: int | None) -> bool:
    """Return True if the given HTTP status code represents a transient, retriable condition.

    408, 429, and every 5xx except 501 and 505. That covers Anthropic's 529
    "overloaded" and proxy 520-524 statuses. The Harbor verifier template keeps
    the same rule in ``_is_retriable_http_status``.
    """
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        return False
    return status_code in (408, 429) or (
        500 <= status_code <= 599 and status_code not in _NON_RETRIABLE_5XX_STATUS_CODES
    )


def parse_retry_after(header_value: str | None, fallback_delay: float) -> float:
    """Parse a Retry-After header as seconds or HTTP date, falling back to default."""
    if not header_value:
        return fallback_delay
    clean_val = str(header_value).strip()
    try:
        delay = float(clean_val)
    except ValueError:
        pass
    else:
        return max(0.0, delay) if math.isfinite(delay) else fallback_delay
    try:
        target = parsedate_to_datetime(clean_val)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        now = datetime.now(UTC)
        return max(0.0, (target - now).total_seconds())
    except Exception:
        return fallback_delay


def calculate_full_jitter_delay(
    attempt: int,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_delay: float = DEFAULT_MAX_DELAY,
    factor: float = 2.0,
) -> float:
    """Calculate delay using exponential backoff with full jitter (AWS standard)."""
    backoff = min(max_delay, base_delay * (factor**attempt))
    return random.uniform(0.0, backoff)


def _int_env(environ: Mapping[str, str], name: str, fallback: int) -> int:
    """Read a non-negative integer from the environment variable or return default."""
    raw = str(environ.get(name, "")).strip()
    if raw:
        try:
            val = int(raw)
            return val if val >= 0 else fallback
        except ValueError:
            return fallback
    return fallback


def _float_env(environ: Mapping[str, str], name: str, fallback: float) -> float:
    """Read a non-negative float from the environment variable or return default."""
    raw = str(environ.get(name, "")).strip()
    if raw:
        try:
            val = float(raw)
            return val if math.isfinite(val) and val >= 0.0 else fallback
        except ValueError:
            return fallback
    return fallback


def resolve_retry_config(environ: Mapping[str, str] | None = None) -> RetryConfig:
    """Resolve retry and backoff limits from environment variables with safe defaults."""
    env = os.environ if environ is None else environ
    max_retries = _int_env(env, _MAX_RETRIES_ENV, fallback=DEFAULT_MAX_RETRIES)
    base_delay = _float_env(env, _BASE_DELAY_ENV, fallback=DEFAULT_BASE_DELAY)
    raw_max_delay = _float_env(env, _MAX_DELAY_ENV, fallback=DEFAULT_MAX_DELAY)
    max_delay = max(base_delay, raw_max_delay)
    return RetryConfig(max_retries=max_retries, base_delay=base_delay, max_delay=max_delay)


def _exception_cause(exc: BaseException) -> BaseException | None:
    """Follow an explicit cause, otherwise the unsuppressed implicit context."""
    return exc.__cause__ if exc.__cause__ is not None else (None if exc.__suppress_context__ else exc.__context__)


def extract_http_status(exc: BaseException) -> int | None:
    """Use the innermost HTTP status along the exception's causal chain.

    Provider adapters can replace an HTTP status with a generic 500 or 503.
    Retain the underlying response's status instead, skipping links without
    one. Explicit causes take precedence over unrelated handling context;
    repeated exception objects terminate the walk.
    """
    status = None
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        candidates = (
            current.code if isinstance(current, urllib.error.HTTPError) else None,
            getattr(current, "status_code", None),
            getattr(current, "status", None),
            getattr(getattr(current, "response", None), "status_code", None),
        )
        for candidate in candidates:
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                status = candidate
                break
        current = _exception_cause(current)
    return status


def _valid_retry_after(value: str) -> bool:
    """Accept finite, non-negative delay seconds or a parseable HTTP date."""
    clean_value = str(value).strip()
    try:
        delay = float(clean_value)
    except ValueError:
        try:
            parsedate_to_datetime(clean_value)
        except (TypeError, ValueError, OverflowError):
            return False
        return True
    return math.isfinite(delay) and delay >= 0


def _lookup_retry_after_header(headers: object) -> object:
    """Read Retry-After case-insensitively from any header mapping."""
    if isinstance(headers, Mapping):
        direct = headers.get("retry-after") or headers.get("Retry-After")
        if direct:
            return direct
        for key, val in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after" and val:
                return val
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        return getter("retry-after") or getter("Retry-After")
    return None


def extract_retry_after(exc: BaseException) -> str | None:
    """Retain the innermost valid Retry-After along the HTTP status's causal chain."""
    retry_after = None
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "response", None)
        headers = current.headers if isinstance(current, urllib.error.HTTPError) else getattr(response, "headers", None)
        if headers:
            value = _lookup_retry_after_header(headers)
            if value and _valid_retry_after(value):
                retry_after = value
        current = _exception_cause(current)
    return retry_after


def _is_certificate_failure(exc: BaseException) -> bool:
    """Return whether ``exc`` is, or wraps, a failed TLS certificate check.

    The OpenAI and Anthropic SDKs raise ``APIConnectionError`` with the
    ``ssl.SSLCertVerificationError`` chained under httpx's ``ConnectError``;
    urllib keeps it in ``URLError.reason``; botocore keeps it in
    ``kwargs["error"]``. A retry cannot fix a bad CA bundle. Walk all causal
    links and nested errors, using object identity to terminate cycles.
    """
    pending: list[object] = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        seen.add(id(current))
        if isinstance(current, urllib.error.URLError):
            pending.append(current.reason)
        kwargs = getattr(current, "kwargs", None)
        if isinstance(kwargs, dict):
            pending.append(kwargs.get("error"))
        pending.extend(current.args)
        pending.append(_exception_cause(current))
    return False


def is_retriable_exception(exc: BaseException) -> bool:
    """Return True if an exception represents a transient failure eligible for retry."""
    # LiteLLM may attach 500/503 to a certificate failure, so inspect its cause
    # before treating the adapter's synthetic HTTP status as retryable.
    if _is_certificate_failure(exc):
        return False

    status = extract_http_status(exc)
    if status is not None:
        return is_retriable_status_code(status)

    if isinstance(exc, (TimeoutError, urllib.error.URLError, ConnectionError, OSError)):
        return True

    type_name = type(exc).__name__
    return any(keyword in type_name for keyword in ("RateLimit", "APIConnection", "Timeout", "InternalServer"))


def retry_call_with_backoff[T](
    operation: Callable[[], T],
    *,
    config: RetryConfig | None = None,
    max_retries: int | None = None,
    base_delay: float | None = None,
    max_delay: float | None = None,
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> T:
    """Execute operation, retrying on transient HTTP or network faults using full jitter."""
    cfg = config if config is not None else resolve_retry_config()
    retries_limit = cfg.max_retries if max_retries is None else max(0, max_retries)
    ceiling_delay = cfg.max_delay if max_delay is None else max(0.0, max_delay)
    initial_delay = min(ceiling_delay, cfg.base_delay if base_delay is None else max(0.0, base_delay))

    attempt = 0

    while True:
        try:
            return operation()
        except Exception as exc:
            if attempt >= retries_limit or not is_retriable_exception(exc):
                raise

            retry_after_str = extract_retry_after(exc)
            if retry_after_str is not None:
                parsed_delay = parse_retry_after(retry_after_str, fallback_delay=initial_delay)
                if parsed_delay > ceiling_delay:
                    raise
                delay = parsed_delay + random.uniform(0.1, 0.5)
            else:
                delay = calculate_full_jitter_delay(
                    attempt=attempt,
                    base_delay=initial_delay,
                    max_delay=ceiling_delay,
                )

            sleep_duration = min(delay, ceiling_delay)

            if on_retry is not None:
                on_retry(exc, attempt + 1, sleep_duration)
            else:
                status = extract_http_status(exc)
                status_label = f"HTTP {status}" if status is not None else type(exc).__name__
                logger.warning(
                    "LLM call encountered transient error (%s). Retrying in %.2fs (attempt %d/%d)...",
                    status_label,
                    sleep_duration,
                    attempt + 1,
                    retries_limit,
                )

            time.sleep(sleep_duration)
            attempt += 1
