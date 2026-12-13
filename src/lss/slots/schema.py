"""Checks a parsed reply against the JSON-schema subset used in this project (stdlib only)."""

from __future__ import annotations

from typing import Any

_TYPES: dict[str, tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def validate(instance: Any, schema: dict, path: str = "$") -> list[str]:
    """Check `instance` against the JSON-schema subset we use (type, properties, required,
    additionalProperties: false, items, minItems, maxItems, enum). Returns error messages; empty means valid."""
    errors: list[str] = []
    t = schema.get("type")
    if t:
        ok_types = _TYPES[t]
        is_bool = isinstance(instance, bool)
        if not isinstance(instance, ok_types) or (is_bool and t in ("integer", "number")):
            return [f"{path}: expected {t}, got {type(instance).__name__}"]
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} not in {schema['enum']}")
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in instance:
                errors.append(f"{path}.{key}: missing")
        for key, value in instance.items():
            if key in props:
                errors.extend(validate(value, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: not allowed")
    if isinstance(instance, list):
        if len(instance) < schema.get("minItems", 0):
            errors.append(f"{path}: {len(instance)} items, needs at least {schema['minItems']}")
        if len(instance) > schema.get("maxItems", len(instance)):
            errors.append(f"{path}: {len(instance)} items, at most {schema['maxItems']} allowed")
    if isinstance(instance, list) and "items" in schema:
        for i, item in enumerate(instance):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors
