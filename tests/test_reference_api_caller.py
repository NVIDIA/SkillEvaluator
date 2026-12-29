# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Security checks for packaged API-caller reference scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "skillevaluator"
    / "tier3"
    / "reference_skills"
    / "api-caller"
    / "scripts"
)


def _load_script(module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / f"{module_name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPTS_DIR))
    return module


@pytest.mark.parametrize(
    ("value", "encoded"),
    [
        ("plain-id", "plain-id"),
        ("file.txt", "file.txt"),
        ("...", "..."),
        (7, "7"),
        ("red blue", "red%20blue"),
        ("café", "caf%C3%A9"),
        ("a/b?#c%", "a%2Fb%3F%23c%25"),
        ("a%2Fb", "a%252Fb"),
        (True, "true"),
        (False, "false"),
        (1.5, "1.5"),
        (["a", "b"], "a,b"),
        ([1, True, "x/y z"], "1,true,x%2Fy%20z"),
    ],
)
def test_openapi_path_values_are_encoded_as_segments(value: object, encoded: str) -> None:
    caller = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}]}

    result = caller.build_url_from_spec(spec, "/items/{id}", {"id": value, "limit": 2})

    assert result == f"https://example.invalid/v1/items/{encoded}?limit=2"


@pytest.mark.parametrize("value", [".", ".."])
def test_openapi_path_dot_segments_are_rejected(value: str) -> None:
    caller = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}]}

    with pytest.raises(ValueError, match=r"Path parameter 'id' must not be '\.' or '\.\.'"):
        caller.build_url_from_spec(spec, "/items/{id}", {"id": value})


@pytest.mark.parametrize("value", ["", [""]])
def test_openapi_path_values_that_encode_to_nothing_are_rejected(value: object) -> None:
    caller = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}]}

    with pytest.raises(ValueError, match="Path parameter 'id' must not be empty"):
        caller.build_url_from_spec(spec, "/items/{id}/x", {"id": value})


@pytest.mark.parametrize("value", [None, [], [None], [["a"]], {"a": 1}])
def test_openapi_path_values_without_a_segment_form_are_rejected(value: object) -> None:
    caller = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}]}

    with pytest.raises(ValueError, match="Path parameter 'id' must be a string, number, boolean or a non-empty list"):
        caller.build_url_from_spec(spec, "/items/{id}", {"id": value})


@pytest.mark.parametrize("value", [".", ".."])
def test_openapi_path_dot_segments_report_json_errors(
    value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    caller = _load_script("call_api")
    spec = {
        "servers": [{"url": "https://example.invalid/v1"}],
        "paths": {"/items/{id}": {"get": {"operationId": "getItem"}}},
    }
    monkeypatch.setattr(caller, "fetch_openapi_spec", lambda url: (spec, url))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "call_api.py",
            "--spec",
            "https://example.invalid/spec",
            "--operation",
            "getItem",
            "--params",
            json.dumps({"id": value}),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        caller.main()

    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert captured.out == ""
    assert json.loads(captured.err) == {
        "success": False,
        "error": "Invalid input: Path parameter 'id' must not be '.' or '..'",
    }


@pytest.mark.parametrize(
    "paths", [None, ["/items"], 0, False, ""], ids=["null", "list", "zero", "false", "empty-string"]
)
def test_operations_in_specs_with_non_object_paths_report_json_errors(
    paths: object, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    caller = _load_script("call_api")
    spec = {"servers": [{"url": "https://example.invalid/v1"}], "paths": paths}
    monkeypatch.setattr(caller, "fetch_openapi_spec", lambda url: (spec, url))
    monkeypatch.setattr(
        sys, "argv", ["call_api.py", "--spec", "https://example.invalid/spec", "--operation", "getItem"]
    )

    with pytest.raises(SystemExit) as exc:
        caller.main()

    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert captured.out == ""
    assert json.loads(captured.err) == {
        "success": False,
        "error": "Operation 'getItem' not found in spec",
        "available_operations": [],
    }


def test_api_caller_rejects_non_http_urls_without_opening_them() -> None:
    api_caller = _load_script("call_api")

    result = api_caller.make_request("file:///etc/passwd")

    assert result["success"] is False
    assert result["error"] == "Error: Only absolute HTTP or HTTPS URLs are supported"


def test_openapi_parser_rejects_non_http_urls_without_opening_them() -> None:
    parser = _load_script("parse_openapi")

    result, _final_url = parser.fetch_spec("file:///etc/passwd")

    assert result == {"error": "Failed to fetch spec: Only absolute HTTP or HTTPS URLs are supported"}


@pytest.mark.parametrize("extra_entries", [[], ["limit"]], ids=["all-inline", "non-object-operation-parameter"])
def test_inline_path_parameters_are_inherited_and_overridden(extra_entries: list[str]) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "Inline parameters", "version": "1"},
        "paths": {
            "/items/{id}": {
                "parameters": [
                    {
                        "name": "id",
                        "in": "path",
                        "required": True,
                        "description": "Item ID",
                        "schema": {"type": "string"},
                    },
                    {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}},
                    {"name": "id", "in": "header", "schema": {"type": "string"}},
                    {"name": "locale", "in": "query"},
                ],
                "get": {
                    "operationId": "getItem",
                    "parameters": [
                        *extra_entries,
                        {
                            "name": "limit",
                            "in": "query",
                            "required": False,
                            "description": "Operation limit",
                            "schema": {"type": "number"},
                        },
                        {"name": "filter", "in": "query", "schema": {"type": "string"}},
                    ],
                    "responses": {"200": {"description": "OK"}},
                },
                "post": {"operationId": "postItem", "responses": {"200": {"description": "OK"}}},
            },
        },
    }
    original_spec = deepcopy(spec)

    get, post = parser.parse_spec(spec)["operations"]

    assert [(p["name"], p["in"]) for p in get["parameters"]] == [
        ("id", "path"),
        ("limit", "query"),
        ("id", "header"),
        ("locale", "query"),
        ("filter", "query"),
    ]
    assert get["parameters"][0] == {
        "name": "id",
        "in": "path",
        "required": True,
        "type": "string",
        "description": "Item ID",
    }
    assert get["parameters"][1] == {
        "name": "limit",
        "in": "query",
        "required": False,
        "type": "number",
        "description": "Operation limit",
    }
    assert [(p["name"], p["in"]) for p in post["parameters"]] == [
        ("id", "path"),
        ("limit", "query"),
        ("id", "header"),
        ("locale", "query"),
    ]
    assert post["parameters"][1]["type"] == "integer"
    assert post["parameters"][1]["required"] is True
    assert spec == original_spec


@pytest.mark.parametrize("schema", [True, False])
def test_inline_boolean_schemas_preserve_operations(schema: bool) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "parameters": [{"name": "filter", "in": "query", "schema": schema}],
                "get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}},
                "post": {"operationId": "createItem", "responses": {"200": {"description": "OK"}}},
            },
        },
    }

    operations = parser.parse_spec(spec)["operations"]

    assert [operation["operation_id"] for operation in operations] == ["listItems", "createItem"]
    for operation in operations:
        assert operation["parameters"] == [
            {"name": "filter", "in": "query", "required": False, "description": "", "schema": schema}
        ]


@pytest.mark.parametrize(
    ("parameter", "expected"),
    [
        (
            {"name": "filter", "in": "query", "description": None, "schema": {"type": "string"}},
            {"name": "filter", "in": "query", "required": False, "type": "string", "description": ""},
        ),
        (
            {"name": "filter", "in": "query", "description": "Filter items", "schema": None},
            {
                "name": "filter",
                "in": "query",
                "required": False,
                "type": "string",
                "description": "Filter items",
            },
        ),
    ],
    ids=["null-description", "null-schema"],
)
def test_inline_parameters_with_null_optional_fields_preserve_operations(
    parameter: dict, expected: dict
) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "parameters": [parameter],
                "get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}},
                "post": {"operationId": "createItem", "responses": {"200": {"description": "OK"}}},
            },
        },
    }

    operations = parser.parse_spec(spec)["operations"]

    assert [operation["operation_id"] for operation in operations] == ["listItems", "createItem"]
    for operation in operations:
        assert operation["parameters"] == [expected]


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"info": None}, {"api_name": "Unknown API", "version": "", "total_operations": 1}),
        ({"info": "Items"}, {"api_name": "Unknown API", "version": "", "total_operations": 1}),
        ({"paths": None}, {"api_name": "Items", "version": "1.0", "total_operations": 0}),
        ({"paths": ["/items"]}, {"api_name": "Items", "version": "1.0", "total_operations": 0}),
    ],
    ids=["null-info", "non-dict-info", "null-paths", "non-dict-paths"],
)
def test_specs_with_null_info_or_paths_are_parsed(fields: dict, expected: dict) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "info": {"title": "Items", "version": "1.0"},
        "paths": {"/items": {"get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}}}},
        **fields,
    }

    result = parser.parse_spec(spec)

    assert {key: result[key] for key in expected} == expected


@pytest.mark.parametrize(
    "spec", [None, "openapi", 1, True, [{"paths": {}}]], ids=["null", "string", "number", "boolean", "list"]
)
def test_non_object_specs_report_json_errors(
    spec: object, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = _load_script("parse_openapi")
    monkeypatch.setattr(parser, "fetch_spec", lambda url: (spec, url))
    monkeypatch.setattr(sys, "argv", ["parse_openapi.py", "https://example.invalid/openapi.json"])

    with pytest.raises(SystemExit) as exc:
        parser.main()

    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert captured.out == ""
    assert json.loads(captured.err) == {"error": "Invalid input: OpenAPI spec must be a JSON object"}


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ({"parameters": None}, None),
        ({"parameters": "filter"}, None),
        ({"requestBody": "Item"}, None),
        ({"requestBody": [{"content": {}}]}, None),
        (
            {"requestBody": {"content": {"application/json": {"schema": {"properties": "name"}}}}},
            {"type": "object"},
        ),
        (
            {"requestBody": {"content": {"application/json": {"schema": {"properties": ["name"]}}}}},
            {"type": "object"},
        ),
        ({"parameters": ["limit", {"name": "filter", "in": "query", "schema": {"type": "string"}}]}, None),
    ],
    ids=[
        "null-parameters",
        "non-list-parameters",
        "string-request-body",
        "list-request-body",
        "string-properties",
        "list-properties",
        "non-object-parameter-item",
    ],
)
def test_operations_with_non_dict_parameters_body_or_properties_are_listed(
    operation: dict, expected: dict | None
) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "parameters": [{"name": "filter", "in": "query", "schema": {"type": "string"}}],
                "get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}},
                "post": {"operationId": "createItem", **operation, "responses": {"200": {"description": "OK"}}},
            },
        },
    }

    operations = parser.parse_spec(spec)["operations"]

    assert [op["operation_id"] for op in operations] == ["listItems", "createItem"]
    for op in operations:
        assert op["parameters"] == [
            {"name": "filter", "in": "query", "required": False, "type": "string", "description": ""}
        ]
    assert operations[1].get("request_body") == expected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"properties": {"name": {"type": "string", "description": None}, "extra": True}, "required": ["name"]},
            {
                "fields": [
                    {"name": "name", "type": "string", "required": True, "description": ""},
                    {"name": "extra", "schema": True, "required": False, "description": ""},
                ],
            },
        ),
        (
            {"properties": {"name": {"type": "string", "description": 42}, "extra": False}},
            {
                "fields": [
                    {"name": "name", "type": "string", "required": False, "description": ""},
                    {"name": "extra", "schema": False, "required": False, "description": ""},
                ],
            },
        ),
        (
            {
                "properties": {
                    "name": {"type": "string", "description": None},
                    "note": {"type": "string", "description": "A note"},
                },
                "required": ["name"],
            },
            {
                "fields": [
                    {"name": "name", "type": "string", "required": True, "description": ""},
                    {"name": "note", "type": "string", "required": False, "description": "A note"},
                ],
            },
        ),
        (
            {"properties": {"name": None}},
            {"fields": [{"name": "name", "type": "string", "required": False, "description": ""}]},
        ),
        (True, {"schema": True}),
        (False, {"schema": False}),
        (None, {"type": "object"}),
    ],
    ids=[
        "true-property-null-description",
        "false-property-non-string-description",
        "mixed-property-descriptions",
        "null-property",
        "true-schema",
        "false-schema",
        "null-schema",
    ],
)
def test_request_bodies_with_boolean_schemas_or_null_descriptions_preserve_operations(
    schema: dict | bool | None, expected: dict
) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}},
                "post": {
                    "operationId": "createItem",
                    "requestBody": {"content": {"application/json": {"schema": schema}}},
                    "responses": {"200": {"description": "OK"}},
                },
            },
        },
    }

    operations = parser.parse_spec(spec)["operations"]

    assert [operation["operation_id"] for operation in operations] == ["listItems", "createItem"]
    assert operations[1]["request_body"] == expected


@pytest.mark.parametrize(
    ("path_parameters", "operation_parameters"),
    [
        (
            [{"name": "id", "in": "path"}],
            [{"$ref": "#/components/parameters/Limit"}, {"$ref": "#/components/parameters/Filter"}],
        ),
        ([{"$ref": "#/components/parameters/ItemId"}], [{"name": "limit", "in": "query"}]),
        ([{"in": "path"}], [{"name": "limit", "in": "query"}]),
        (True, [{"name": "limit", "in": "query"}]),
        ([], [{"name": "limit", "in": "query"}]),
        ([], []),
    ],
    ids=["operation-references", "path-reference", "missing-identity", "non-list-path-container", "operation-only", "empty"],
)
def test_non_inline_parameter_lists_keep_operation_output(
    path_parameters: list[dict] | bool, operation_parameters: list[dict]
) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "paths": {
            "/items/{id}": {
                "parameters": path_parameters,
                "get": {"parameters": operation_parameters, "responses": {"200": {"description": "OK"}}},
            },
        },
    }

    parameters = parser.parse_spec(spec)["operations"][0]["parameters"]

    assert parameters == parser.parse_parameters(operation_parameters)
    assert len(parameters) == len(operation_parameters)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ({"summary": None}, {"summary": "", "request_body": None}),
        ({"summary": 42}, {"summary": "", "request_body": None}),
        ({"requestBody": {"content": None}}, {"summary": "", "request_body": {"type": "object"}}),
        (
            {"requestBody": {"content": {"application/json": None}}},
            {"summary": "", "request_body": {"type": "object"}},
        ),
        (
            {
                "summary": "Create",
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"properties": {"name": {"type": "string"}}, "required": None},
                        },
                    },
                },
            },
            {
                "summary": "Create",
                "request_body": {"fields": [{"name": "name", "type": "string", "required": False, "description": ""}]},
            },
        ),
        (
            {
                "requestBody": {
                    "content": {
                        "application/json": {
                            "schema": {"properties": {"name": {"type": "string"}}, "required": True},
                        },
                    },
                },
            },
            {
                "summary": "",
                "request_body": {"fields": [{"name": "name", "type": "string", "required": False, "description": ""}]},
            },
        ),
    ],
    ids=["null-summary", "non-string-summary", "null-content", "null-media-type", "null-required", "non-list-required"],
)
def test_operations_with_null_summary_content_or_required_are_listed(operation: dict, expected: dict) -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "openapi": "3.1.0",
        "paths": {
            "/items": {
                "get": {"operationId": "listItems", "responses": {"200": {"description": "OK"}}},
                "post": {"operationId": "createItem", **operation, "responses": {"200": {"description": "OK"}}},
            },
        },
    }

    operations = parser.parse_spec(spec)["operations"]

    assert [op["operation_id"] for op in operations] == ["listItems", "createItem"]
    assert {key: operations[1].get(key) for key in expected} == expected


def test_swagger2_parameter_types_come_from_the_parameter() -> None:
    parser = _load_script("parse_openapi")
    spec = {
        "swagger": "2.0",
        "info": {"title": "Pets", "version": "1"},
        "paths": {
            "/pet/{petId}": {
                "get": {
                    "operationId": "getPetById",
                    "parameters": [
                        {
                            "name": "petId",
                            "in": "path",
                            "required": True,
                            "type": "integer",
                            "description": "ID of pet",
                        },
                        {"name": "verbose", "in": "query", "type": "boolean"},
                        {"name": "tags", "in": "query", "type": "array", "items": {"type": "string"}},
                        {"name": "limit", "in": "query", "type": None},
                    ],
                    "responses": {"200": {"description": "OK"}},
                },
            },
        },
    }

    parameters = parser.parse_spec(spec)["operations"][0]["parameters"]

    assert parameters == [
        {"name": "petId", "in": "path", "required": True, "type": "integer", "description": "ID of pet"},
        {"name": "verbose", "in": "query", "required": False, "type": "boolean", "description": ""},
        {"name": "tags", "in": "query", "required": False, "type": "array", "description": ""},
        {"name": "limit", "in": "query", "required": False, "type": "string", "description": ""},
    ]


@pytest.mark.parametrize("script", ["call_api", "parse_openapi"])
def test_scripts_share_one_url_scheme_check(script: str) -> None:
    module = _load_script(script)

    assert module.validate_http_url.__module__ == "url_safety"
    assert "def validate_http_url" not in (SCRIPTS_DIR / f"{script}.py").read_text(encoding="utf-8")
