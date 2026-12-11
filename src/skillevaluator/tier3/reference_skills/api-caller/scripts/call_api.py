#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Call a REST endpoint directly or through an OpenAPI operation. See SKILL.md for usage."""

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from url_safety import join_url_path, resolve_openapi_server_url, validate_http_url

_UNSET = object()


def _decode_body(raw: bytes, headers) -> str:
    """Decode a response body as UTF-8, or with its declared charset when it is not valid UTF-8."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        charset = headers.get_content_charset() if headers is not None else None
        if charset:
            try:
                return raw.decode(charset)
            except (LookupError, ValueError):  # ValueError covers UnicodeError and a NUL in the name
                pass
        raise


def make_request(
    url: str, method: str = "GET", data: object = _UNSET, headers: dict | None = None, timeout: int = 30
) -> dict:
    """Make an HTTP request and return the response."""
    result, _final_url = _request_with_final_url(url, method, data, headers, timeout)
    return result


def _request_with_final_url(
    url: str, method: str = "GET", data: object = _UNSET, headers: dict | None = None, timeout: int = 30
) -> tuple[dict, str | None]:
    """Make an HTTP request and return the result plus the final URL after redirects (None on failure)."""

    final_url = None
    result = {
        "success": False,
        "status_code": None,
        "headers": {},
        "data": None,
        "error": None,
        "url": url,
        "method": method,
    }

    try:
        url = validate_http_url(url)
        # Prepare headers
        req_headers = {
            "User-Agent": "skills-agent/1.0 (api-caller skill)",
            "Accept": "application/json, application/geo+json, */*",
        }
        if headers:
            req_headers.update(headers)

        # Prepare body
        body = None
        if data is not _UNSET:
            body = json.dumps(data).encode("utf-8")
            if not any(name.lower() == "content-type" for name in req_headers):
                req_headers["Content-Type"] = "application/json"

        # Create request
        req = Request(url, data=body, headers=req_headers, method=method)

        # Make request
        # validate_http_url() rejects non-HTTP schemes before this request.
        with urlopen(req, timeout=timeout) as response:  # nosec B310
            result["status_code"] = response.status
            final_url = getattr(response, "url", None) or url
            result["headers"] = dict(response.headers)

            # Read and parse response
            content = _decode_body(response.read(), response.headers)

            # Try to parse as JSON
            try:
                result["data"] = json.loads(content)
            except json.JSONDecodeError:
                # Return raw text if not JSON
                result["data"] = content

            result["success"] = True

    except HTTPError as e:
        result["status_code"] = e.code
        result["error"] = f"HTTP {e.code}: {e.reason}"
        try:
            error_content = _decode_body(e.read(), e.headers)
            try:
                result["data"] = json.loads(error_content)
            except json.JSONDecodeError:
                result["data"] = error_content
        except Exception:
            pass

    except URLError as e:
        result["error"] = f"URL Error: {e.reason!s}"

    except TimeoutError:
        result["error"] = f"Request timed out after {timeout} seconds"

    except Exception as e:
        result["error"] = f"Error: {e!s}"

    return result, final_url


def fetch_openapi_spec(spec_url: str) -> tuple[dict | None, str]:
    """Fetch and parse an OpenAPI spec. Returns the spec and its final URL after redirects."""
    result, final_url = _request_with_final_url(spec_url)
    if result["success"] and isinstance(result["data"], dict):
        return result["data"], final_url or spec_url
    return None, spec_url


_HTTP_METHODS = ("get", "post", "put", "delete", "patch")


def _encode_query(params: dict) -> str:
    """URL-encode query parameters, writing non-string values as JSON, lists as repeated keys and dropping nulls."""
    pairs = []
    for key, value in params.items():
        for item in value if isinstance(value, list) else [value]:
            if item is not None:
                pairs.append((key, item if isinstance(item, str) else json.dumps(item)))
    return urlencode(pairs)


def _spec_paths(spec: dict) -> dict:
    """Return the spec's ``paths`` object, or an empty one when it is missing or not an object."""
    paths = spec.get("paths")
    return paths if isinstance(paths, dict) else {}


def find_operation(spec: dict, operation_id: str) -> tuple:
    """Find an operation in the OpenAPI spec by operation ID."""
    for path, methods in _spec_paths(spec).items():
        if not isinstance(methods, dict):
            continue
        for method, details in methods.items():
            if method in _HTTP_METHODS and isinstance(details, dict) and details.get("operationId") == operation_id:
                return path, method.upper(), details

    return None, None, None


def _encode_path_value(key: str, value: object) -> str:
    """Percent-encode a path parameter in OpenAPI simple style: JSON scalars, lists joined with commas."""
    items = value if isinstance(value, list) else [value]
    if not items or any(item is None or isinstance(item, (list, dict)) for item in items):
        raise ValueError(f"Path parameter '{key}' must be a string, number, boolean or a non-empty list of them")
    return ",".join(quote(item if isinstance(item, str) else json.dumps(item), safe="") for item in items)


def build_url_from_spec(
    spec: dict,
    path: str,
    params: dict,
    spec_url: str | None = None,
    *,
    operation: dict | None = None,
    path_item: dict | None = None,
) -> str:
    """Build a URL from OpenAPI spec and parameters."""
    if path_item is None:
        paths = spec.get("paths")
        if isinstance(paths, dict) and isinstance(paths.get(path), dict):
            path_item = paths[path]
    if operation is None and isinstance(path_item, dict):
        candidates = [
            details
            for method, details in path_item.items()
            if method in (*_HTTP_METHODS, "head", "options", "trace") and isinstance(details, dict)
        ]
        if len(candidates) == 1:
            operation = candidates[0]

    base_url = resolve_openapi_server_url(spec, spec_url, path_item=path_item, operation=operation)

    # Replace path parameters
    url_path = path
    query_params = {}

    for key, value in params.items():
        placeholder = "{" + key + "}"
        if placeholder in url_path:
            path_value = _encode_path_value(key, value)
            if not path_value:
                raise ValueError(f"Path parameter '{key}' must not be empty")
            if path_value in {".", ".."}:
                raise ValueError(f"Path parameter '{key}' must not be '.' or '..'")
            url_path = url_path.replace(placeholder, path_value)
        else:
            query_params[key] = value

    leftover = url_path.find("{")
    if leftover != -1:
        closing = url_path.find("}", leftover)
        name = url_path[leftover + 1 : closing] if closing != -1 else url_path[leftover + 1 :]
        raise ValueError(f"missing path parameter '{name}'")

    return join_url_path(base_url, url_path, query=_encode_query(query_params))


def _parse_json_argument(value: str | None, label: str, expected_type: type | None = None) -> object | None:
    """Parse and type-check a JSON command-line argument."""
    if value is None:
        return None

    parsed = json.loads(value)
    if expected_type is not None and not isinstance(parsed, expected_type):
        raise ValueError(f"{label} must be a JSON {expected_type.__name__}")
    return parsed


def _print_json(value: dict, *, file=None) -> None:
    """Print a stable, human-readable JSON object."""
    print(json.dumps(value, indent=2, default=str), file=file)


def main():
    parser = argparse.ArgumentParser(description="Generic API Caller")
    parser.add_argument("--url", help="Direct API endpoint URL")
    parser.add_argument(
        "--method", default="GET", choices=["GET", "POST", "PUT", "DELETE", "PATCH"], help="HTTP method (default: GET)"
    )
    parser.add_argument("--data", help="Request body as JSON string")
    parser.add_argument("--headers", help="Custom headers as JSON string")
    parser.add_argument("--spec", help="OpenAPI spec URL")
    parser.add_argument("--operation", help="Operation ID from OpenAPI spec")
    parser.add_argument("--params", help="Path/query parameters as JSON")
    parser.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds")

    args = parser.parse_args()

    # Parse JSON arguments
    try:
        data = _UNSET if args.data is None else _parse_json_argument(args.data, "--data")
        headers = _parse_json_argument(args.headers, "--headers", dict)
        params = _parse_json_argument(args.params, "--params", dict) or {}
        if headers and not all(isinstance(value, str) for value in headers.values()):
            raise ValueError("--headers must map header names to string values")
    except (json.JSONDecodeError, ValueError) as exc:
        _print_json({"success": False, "error": f"Invalid input: {exc}"}, file=sys.stderr)
        sys.exit(1)

    # Determine URL and method
    url = args.url
    method = args.method

    # If using direct URL with params, add them to the query, before any #fragment
    if url and params and not args.spec:
        try:
            url = join_url_path(url, "", query=_encode_query(params))
        except ValueError as exc:
            _print_json({"success": False, "error": f"Invalid input: {exc}"}, file=sys.stderr)
            sys.exit(1)

    # If using OpenAPI spec
    if args.spec and args.operation:
        spec, spec_final_url = fetch_openapi_spec(args.spec)
        if not spec:
            _print_json({"success": False, "error": f"Failed to fetch OpenAPI spec from {args.spec}"}, file=sys.stderr)
            sys.exit(1)

        path, spec_method, operation = find_operation(spec, args.operation)
        if not path:
            # List available operations
            available = []
            for p, methods in _spec_paths(spec).items():
                if not isinstance(methods, dict):
                    continue
                for m, details in methods.items():
                    if m in _HTTP_METHODS and isinstance(details, dict) and "operationId" in details:
                        available.append(f"{m.upper()} {p} ({details['operationId']})")

            _print_json(
                {
                    "success": False,
                    "error": f"Operation '{args.operation}' not found in spec",
                    "available_operations": available[:20],  # Show first 20
                },
                file=sys.stderr,
            )
            sys.exit(1)

        try:
            url = build_url_from_spec(spec, path, params, spec_url=spec_final_url, operation=operation)
        except ValueError as exc:
            _print_json({"success": False, "error": f"Invalid input: {exc}"}, file=sys.stderr)
            sys.exit(1)
        method = spec_method

        print(f"Resolved OpenAPI operation: {method} {url}", file=sys.stderr)

    if not url:
        _print_json(
            {"success": False, "error": "No URL provided. Use --url or --spec with --operation"}, file=sys.stderr
        )
        sys.exit(1)

    # Make the request
    result = make_request(url, method, data, headers, args.timeout)

    # Pretty print successful results to stdout and handled failures to stderr.
    _print_json(result, file=None if result["success"] else sys.stderr)

    # Exit with appropriate code
    sys.exit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
