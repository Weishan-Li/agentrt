"""Argument schemas: Pydantic models for our own tools, JSON Schema for external ones."""

from __future__ import annotations

from typing import Any

from jsonschema import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import Draft202012Validator, validator_for
from pydantic import BaseModel, ValidationError
from referencing import Registry

ArgsSchema = type[BaseModel] | dict[str, Any]

MAX_ERROR_CHARS = 300


class InvalidArguments(ValueError):
    """The arguments do not match the schema; the message names each bad field."""


def to_json_schema(schema: ArgsSchema) -> dict[str, Any]:
    return schema if isinstance(schema, dict) else schema.model_json_schema()


def check_schema(schema: Any) -> str | None:
    """Return why this cannot be used as an args schema, or None if it can."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return None
    if not isinstance(schema, dict):
        return "args schema must be a Pydantic model class or a JSON Schema object"
    if schema.get("type") != "object":
        return "args schema must have type 'object'"
    try:
        validator_for(schema, default=Draft202012Validator).check_schema(schema)
    except SchemaError as exc:
        return f"args schema is not valid JSON Schema: {exc.message}"
    return None


def parse_args(schema: ArgsSchema, args: dict[str, Any]) -> dict[str, Any]:
    """Validate arguments and return the keyword arguments for the tool function."""
    if isinstance(schema, dict):
        return _parse_json_schema(schema, args)
    try:
        parsed = schema.model_validate(args)
    except ValidationError as exc:
        raise InvalidArguments(
            _format((".".join(map(str, e["loc"])), e["msg"]) for e in exc.errors(include_url=False))
        ) from exc
    return {field: getattr(parsed, field) for field in schema.model_fields}


def _parse_json_schema(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    # Many servers do not forbid unknown fields and then silently ignore a misspelt one.
    # Reject those here, unless the schema says otherwise or composes other schemas.
    if not schema.keys() & {"additionalProperties", "patternProperties", "allOf", "anyOf", "oneOf", "$ref"}:
        schema = {**schema, "additionalProperties": False}
    # The empty registry keeps a server's schema from making us fetch remote $refs.
    validator: Validator = validator_for(schema, default=Draft202012Validator)(schema, registry=Registry())
    try:
        errors = sorted(validator.iter_errors(args), key=lambda e: list(map(str, e.absolute_path)))
    except Exception as exc:  # e.g. an unresolvable $ref
        raise InvalidArguments(f"the tool's schema could not be applied: {exc}") from exc
    if errors:
        raise InvalidArguments(_format((".".join(map(str, e.absolute_path)), e.message) for e in errors))
    return args


def _format(errors) -> str:
    lines = []
    for location, message in errors:
        if len(message) > MAX_ERROR_CHARS:
            message = message[:MAX_ERROR_CHARS] + "..."
        lines.append(f"- {location or '(arguments)'}: {message}")
    return "\n".join(lines)
