from __future__ import annotations

import asyncio
import json
import math
import re
from typing import TYPE_CHECKING, Literal, TypedDict, cast
from urllib.parse import urljoin

from pydantic import JsonValue

from vibe.app_server._dispatch import DispatchResult
from vibe.app_server._model import validate_wire
from vibe.app_server.protocol import (
    RunOutputValidationParams,
    RunOutputValidationResponse,
)

if TYPE_CHECKING:
    from referencing.jsonschema import SchemaRegistry

MAX_OUTPUT_SCHEMA_BYTES = 64 * 1024
MAX_OUTPUT_RESPONSE_BYTES = 256 * 1024
_MAX_JSON_DEPTH = 100
_MIN_JSON_INTEGER = -(2**63)
_MAX_JSON_INTEGER = 2**64 - 1
_DRAFT_2020_12 = "https://json-schema.org/draft/2020-12/schema"


class _OutputStatus(TypedDict):
    status: Literal["ready", "invalid_schema", "invalid_json", "schema_mismatch"]


class _ValidOutput(TypedDict):
    status: Literal["valid"]
    value: JsonValue


async def dispatch_run_output_validation(raw_params: object) -> DispatchResult:
    params = validate_wire(RunOutputValidationParams, raw_params)
    verdict = await asyncio.to_thread(
        validate_run_output, params.output_schema, params.response
    )
    return DispatchResult(RunOutputValidationResponse.model_validate(verdict))


def validate_run_output(
    schema: JsonValue, response: str | None
) -> _OutputStatus | _ValidOutput:
    from jsonschema import Draft202012Validator, SchemaError
    from referencing.exceptions import Unresolvable

    try:
        if not isinstance(schema, (bool, dict)):
            raise TypeError("expected a JSON Schema object or boolean")
        _check_json_value(schema)
        document = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        if len(document.encode()) > MAX_OUTPUT_SCHEMA_BYTES:
            raise ValueError("schema exceeds the byte limit")
        Draft202012Validator.check_schema(schema)
        registry = _offline_registry(schema)
    except (SchemaError, Unresolvable, RecursionError, TypeError, ValueError, re.error):
        return {"status": "invalid_schema"}

    if response is None:
        return {"status": "ready"}
    try:
        if (
            len(response) > MAX_OUTPUT_RESPONSE_BYTES
            or len(response.encode()) > MAX_OUTPUT_RESPONSE_BYTES
        ):
            raise ValueError("response exceeds the byte limit")
        value = cast(JsonValue, json.loads(response, object_pairs_hook=_unique_object))
        _check_json_value(value)
    except (RecursionError, ValueError):
        return {"status": "invalid_json"}

    try:
        if not Draft202012Validator(schema, registry=registry).is_valid(value):
            return {"status": "schema_mismatch"}
    except (
        Unresolvable,
        RecursionError,
        OverflowError,
        TypeError,
        ValueError,
        re.error,
    ):
        return {"status": "invalid_schema"}
    return {"status": "valid", "value": value}


def _offline_registry(schema: bool | dict[str, JsonValue]) -> SchemaRegistry:
    from referencing import Registry
    from referencing.jsonschema import DRAFT202012

    root = DRAFT202012.create_resource(schema)
    pending = [(root, "")]
    schemas: set[int] = set()
    references: list[tuple[str, str]] = []
    while pending:
        resource, parent_uri = pending.pop()
        contents = resource.contents
        if isinstance(contents, bool):
            continue
        schemas.add(id(contents))
        dialect = contents.get("$schema", _DRAFT_2020_12)
        if dialect not in {_DRAFT_2020_12, f"{_DRAFT_2020_12}#"}:
            raise ValueError("unsupported schema dialect")
        uri = urljoin(parent_uri, resource.id() or "")
        for keyword in ("$ref", "$dynamicRef"):
            if keyword in contents:
                references.append((uri, contents[keyword]))
        pending.extend((child, uri) for child in resource.subresources())

    registry = Registry().with_resource("", root).crawl()
    for uri, reference in references:
        target = registry.resolver(uri).lookup(reference).contents
        if not isinstance(target, bool) and id(target) not in schemas:
            raise ValueError("object reference target is outside schema positions")
    return registry


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _check_json_value(value: JsonValue, depth: int = 0) -> None:
    match value:
        case str():
            value.encode()
        case float():
            if not math.isfinite(value):
                raise ValueError("nonfinite JSON number")
        case int():
            # Larger integer tokens lose precision in the Rust protocol client.
            if not _MIN_JSON_INTEGER <= value <= _MAX_JSON_INTEGER:
                raise ValueError("JSON integer outside the transport range")
        case list() | dict():
            if depth >= _MAX_JSON_DEPTH:
                raise ValueError("JSON nesting too deep")
            if isinstance(value, dict):
                for key in value:
                    if not isinstance(key, str):
                        raise TypeError("expected a JSON object member name")
                    key.encode()
                children = value.values()
            else:
                children = value
            for child in children:
                _check_json_value(child, depth + 1)
        case None:
            pass
        case _:
            raise TypeError("expected a JSON value")
