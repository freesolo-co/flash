"""Exact JSON Schema type matching for tool declarations and arguments."""

import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any


def _matches_type(value: Any, schema_type: str | list[str]) -> bool:
    if type(schema_type) is list:
        return any(_matches_type(value, member) for member in schema_type)
    if schema_type == "null":
        return value is None
    if schema_type == "boolean":
        return type(value) is bool
    if schema_type == "integer":
        return (
            type(value) is int
            or (type(value) is Decimal and _decimal_is_integral(value))
            or (type(value) is float and math.isfinite(value) and value.is_integer())
        )
    if schema_type == "number":
        if type(value) is Decimal:
            return value.is_finite()
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if schema_type == "string":
        return type(value) is str
    if schema_type == "array":
        return type(value) is list
    return type(value) is dict


def _decimal_is_integral(value: Decimal) -> bool:
    if not value.is_finite():
        return False
    digits, exponent = value.as_tuple().digits, value.as_tuple().exponent
    return exponent >= 0 or all(digit == 0 for digit in digits[exponent:])


def _merge_all_of(raw: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any] | None:
    """fold an ``allOf`` of object branches into one node, or None when there is nothing to fold.

    properties are merged and required names unioned; any other keyword keeps the node's own
    value first. a branch that is not a local object schema leaves the composition as declared.
    """

    branches = raw.get("allOf")
    if type(branches) is not list or not branches:
        return None
    if type(raw.get("properties", {})) is not dict or type(raw.get("required", [])) is not list:
        return None
    resolved = []
    for branch in branches:
        if type(branch) is dict and type(branch.get("$ref")) is str:
            branch = defs.get(branch["$ref"])
        if type(branch) is not dict or "allOf" in branch:
            return None
        resolved.append(branch)
    merged: dict[str, Any] = {key: value for key, value in raw.items() if key != "allOf"}
    properties: dict[str, Any] = dict(merged.get("properties") or {})
    required: list[Any] = list(merged.get("required") or [])
    for branch in resolved:
        branch_properties = branch.get("properties")
        if type(branch_properties) is dict:
            for name, schema in branch_properties.items():
                properties.setdefault(name, schema)
        branch_required = branch.get("required")
        if type(branch_required) is list:
            required.extend(name for name in branch_required if name not in required)
        for key, value in branch.items():
            if key not in {"properties", "required"}:
                merged.setdefault(key, value)
    if properties or "properties" in merged:
        merged["properties"] = properties
    if required or "required" in merged:
        merged["required"] = required
    return merged
