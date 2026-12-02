from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from vibe.app_server._structured_result import (
    MAX_OUTPUT_RESPONSE_BYTES,
    MAX_OUTPUT_SCHEMA_BYTES,
    validate_run_output,
)

if TYPE_CHECKING:
    from pydantic import JsonValue


@pytest.mark.parametrize("schema", [True, False, {}, {"type": "null"}])
def test_preflight_accepts_draft_2020_12_schemas(schema: JsonValue) -> None:
    assert validate_run_output(schema, None) == {"status": "ready"}


@pytest.mark.parametrize(
    "schema",
    [
        None,
        [],
        {"type": "unrecognized"},
        {"pattern": "("},
        {"$schema": "http://json-schema.org/draft-07/schema#"},
        {"properties": {"nested": {"$schema": "https://example.invalid/meta"}}},
        {
            "properties": {
                "nested": {
                    "$schema": "http://json-schema.org/draft-04/schema#",
                    "id": 1,
                }
            }
        },
        {"$ref": "#/$defs/missing"},
        {"$ref": "#/type", "type": "object"},
        {"$ref": "#/const", "const": {"type": "object"}},
    ],
)
def test_preflight_rejects_invalid_or_unsupported_schema(schema: JsonValue) -> None:
    assert validate_run_output(schema, None) == {"status": "invalid_schema"}


def test_local_references_work_across_embedded_resources() -> None:
    schema: JsonValue = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://example.invalid/root",
        "$defs": {
            "record": {
                "$id": "record",
                "$defs": {"value": {"$anchor": "answer", "type": "integer"}},
                "$ref": "#answer",
            }
        },
        "$ref": "record",
    }

    assert validate_run_output(schema, None) == {"status": "ready"}
    assert validate_run_output(schema, "42") == {"status": "valid", "value": 42}
    assert validate_run_output(schema, "false") == {"status": "schema_mismatch"}


def test_preflight_denies_unvisited_external_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_fetch(*_args: object, **_kwargs: object) -> None:
        pytest.fail("schema resolution attempted external retrieval")

    monkeypatch.setattr("urllib.request.urlopen", unexpected_fetch)
    for reference in ("https://example.invalid/private", "file:///private.json"):
        schema: JsonValue = {"anyOf": [True, {"$ref": reference}]}
        assert validate_run_output(schema, None) == {"status": "invalid_schema"}
        assert validate_run_output(schema, "42") == {"status": "invalid_schema"}


def test_reference_keywords_in_literal_values_are_data() -> None:
    value: JsonValue = {"$ref": "https://example.invalid/private"}
    assert validate_run_output({"const": value}, None) == {"status": "ready"}


def test_dynamic_reference_accepts_finite_recursive_instance() -> None:
    schema: JsonValue = {
        "$dynamicAnchor": "node",
        "type": "object",
        "properties": {"child": {"$dynamicRef": "#node"}},
    }

    assert validate_run_output(schema, None) == {"status": "ready"}
    assert validate_run_output(schema, '{"child": {}}') == {
        "status": "valid",
        "value": {"child": {}},
    }
    assert validate_run_output(schema, '{"child": 0}') == {"status": "schema_mismatch"}
    assert validate_run_output({"$ref": "#"}, "0") == {"status": "invalid_schema"}


@pytest.mark.parametrize(
    "response",
    [
        "",
        "```json\n{}\n```",
        "null null",
        '{"private": 1, "private": 2}',
        r'{"a": 1, "\u0061": 2}',
        "NaN",
        "-Infinity",
        "[1e9999]",
        "18446744073709551616",
        "-9223372036854775809",
        r'"\ud800"',
        r'{"\ud800": 1}',
    ],
)
def test_response_requires_one_transport_safe_json_value(response: str) -> None:
    assert validate_run_output(True, response) == {"status": "invalid_json"}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("null", None),
        ("false", False),
        ("[-9223372036854775808,18446744073709551615,1.5]", [-(2**63), 2**64 - 1, 1.5]),
        (r'"\ud83d\ude42"', "🙂"),
    ],
)
def test_valid_results_keep_the_json_value(response: str, expected: JsonValue) -> None:
    assert validate_run_output(True, response) == {"status": "valid", "value": expected}


def test_schema_mismatch_omits_instance_and_schema_details() -> None:
    schema: JsonValue = {
        "type": "object",
        "properties": {"private_name": {"const": "private_expected"}},
    }

    assert validate_run_output(schema, '{"private_name":"private_actual"}') == {
        "status": "schema_mismatch"
    }
    assert validate_run_output(False, "null") == {"status": "schema_mismatch"}


def test_input_limits_use_utf8_bytes() -> None:
    response = '"' + "é" * ((MAX_OUTPUT_RESPONSE_BYTES - 2) // 2) + '"'
    assert validate_run_output(True, response)["status"] == "valid"
    assert validate_run_output(True, response + " ") == {"status": "invalid_json"}
    schema: JsonValue = {"description": "é" * (MAX_OUTPUT_SCHEMA_BYTES // 2)}
    assert validate_run_output(schema, None) == {"status": "invalid_schema"}


def test_excessively_nested_inputs_fail_closed() -> None:
    assert validate_run_output(True, "[" * 128 + "0" + "]" * 128) == {
        "status": "invalid_json"
    }
    schema: JsonValue = True
    for _ in range(128):
        schema = {"items": schema}
    assert validate_run_output(schema, None) == {"status": "invalid_schema"}
