"""exact json values for tool declarations and calls: parsing, copying, comparing, and the complexity bounds that keep untrusted values proportional."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal, DecimalException
from typing import Any

from flash.serve.request.schema_types import _decimal_is_integral

# declaration bounds shared with schema normalization in `tool_calls`.
_MAX_SCHEMA_DEPTH, _MAX_SCHEMA_NODES = 8, 512


# built from chr() because a lone surrogate cannot be written as a source literal.
_SURROGATE_RANGE = re.compile(f"[{chr(0xD800)}-{chr(0xDFFF)}]")


_MAX_FIXED_DECIMAL_DIGITS = _MAX_NUMERIC_LITERAL_DIGITS = 1024


_MAX_NUMERIC_LITERAL_EXPONENT = 1_000_000


_MAX_ENUM_INTEGER_MAGNITUDE = 10**_MAX_NUMERIC_LITERAL_DIGITS


def _load_exact_json(value: str) -> Any:
    try:
        decoded = json.loads(
            value,
            parse_float=_parse_decimal_literal,
            parse_int=_parse_integer_literal,
            parse_constant=_raise_nonfinite,
            object_pairs_hook=_unique_json_object,
        )
    except DecimalException as exc:
        raise ValueError("invalid decimal number") from exc
    if _contains_unpaired_surrogate(decoded):
        raise ValueError("json contains an unpaired surrogate")
    return decoded


def _decode_json_object(value: str) -> dict[str, Any]:
    if type(decoded := _load_exact_json(value)) is not dict:
        raise ValueError("arguments are not an object")
    return decoded


def _template_json_object(value: str) -> dict[str, Any]:
    decoded = _decode_json_object(value)
    return {name: _template_argument_value(item) for name, item in decoded.items()}


def _render_template_argument(value: Any) -> str:
    return _dump_template_json(value) if type(value) in {list, dict} else str(value)


def _template_argument_value(value: Any) -> Any:
    """render one tool argument the way the grammar template will consume it.

    the template sends a mapping or sequence through ``tojson`` and every other value
    through ``string``. a number that no native python value can carry faithfully is
    therefore pre-rendered here as its exact compact text, which ``string`` passes
    through unchanged and ``tojson`` never sees. the whole container has to be
    pre-rendered together, because ``tojson`` cannot serialize a nested ``Decimal``.

    booleans and nulls need the same treatment for a different reason: ``string`` spells
    them ``True`` and ``None``, so replaying an emitted ``{"enabled": true}`` would show
    the model python syntax the grammar never produces. inside a container ``tojson``
    already spells them correctly, so only the scalar position is pre-rendered.
    """
    if value is None or type(value) is bool:
        return _dump_exact_json(value)
    try:
        return _native_json_value(value)
    except _InexactTemplateNumber:
        if type(value) in {list, dict}:
            return _dump_template_json(value)
        return _dump_exact_json(value)


def _dump_template_json(value: Any) -> str:
    """serialize a container exactly, matching what the template's ``tojson`` emits.

    transformers replaces jinja's ``tojson`` with plain ``json.dumps`` at default
    spacing and without html escaping, so the pre-rendered form has to use the same
    separators to stay byte-identical to a natively rendered container.
    """
    if type(value) is list:
        return "[" + ", ".join(_dump_template_json(item) for item in value) + "]"
    if type(value) is dict:
        members = (
            f"{json.dumps(key, ensure_ascii=False)}: {_dump_template_json(item)}"
            for key, item in value.items()
        )
        return "{" + ", ".join(members) + "}"
    try:
        # a leaf the template can carry natively must render exactly as it would have
        # without the inexact sibling that forced this container to be pre-rendered.
        # dumping every leaf exactly instead would make one argument's spelling depend
        # on another's magnitude, so ``1.2300`` would keep its trailing zeros and
        # ``-0.0`` its sign only when some unrelated value happened to be oversized.
        return json.dumps(_native_json_value(value), ensure_ascii=False)
    except _InexactTemplateNumber:
        return _dump_exact_json(value)


class _InexactTemplateNumber(ValueError):
    """raised when no native template value carries a decimal without changing it."""


def _native_json_value(value: Any) -> Any:
    if type(value) is Decimal:
        # signed decimal zero needs a native float to replay its decimal point, while signed
        # integer zero has no native carrier and stays exact text. both avoid ``int`` dropping
        # the sign, and integer schemas still canonicalize either form to a decimal integer.
        if value.is_zero() and value.is_signed() and value.as_tuple().exponent == 0:
            raise _InexactTemplateNumber("signed integer zero has no exact native template value")
        if _decimal_is_integral(value) and not (value.is_zero() and value.is_signed()):
            digits, exponent = value.as_tuple().digits, value.as_tuple().exponent
            expanded_digits = 1 if value.is_zero() else len(digits) + exponent
            if expanded_digits > _MAX_FIXED_DECIMAL_DIGITS:
                # expanding here would turn a compact literal into thousands of prompt
                # characters and eventually trip python's own integer-to-string limit.
                # the exact compact text renders identically, so hand it back instead.
                raise _InexactTemplateNumber(
                    f"expanded integer exceeds {_MAX_FIXED_DECIMAL_DIGITS}-digit template limit"
                )
            return int(value)
        try:
            converted = float(value)
        except (OverflowError, ValueError) as exc:
            raise _InexactTemplateNumber(
                "decimal number is not representable as a native template number"
            ) from exc
        if not math.isfinite(converted) or (converted == 0.0 and value != 0):
            raise _InexactTemplateNumber(
                "decimal number is not representable as a native template number"
            )
        # the template renders the float back as its shortest repr, so a value whose repr does not
        # decode to the emitted decimal would show the model a different prior call. this is the
        # rendered identity, not exact binary64 storage: 0.0125 is stored approximately but still
        # renders as itself, while 9007199254740993.1 renders as 9007199254740994.0. the integral
        # branch above already refuses what it cannot expand; refuse here rather than round silently.
        if Decimal(repr(converted)) != value:
            raise _InexactTemplateNumber(
                "decimal number is not representable as a native template number"
            )
        return converted
    if type(value) is list:
        return [_native_json_value(item) for item in value]
    if type(value) is dict:
        return {key: _native_json_value(item) for key, item in value.items()}
    return value


def _contains_unpaired_surrogate(value: Any) -> bool:
    stack = [value]
    while stack:
        nested = stack.pop()
        if type(nested) is str:
            # one native scan for the range utf-8 cannot encode. scanning `ord` per character
            # walks a multi-megabyte argument in the interpreter, and history validation reaches
            # the same string several times. encoding it would answer the same question natively
            # but allocates a whole second copy, which turns a near-cap argument into a possible
            # `MemoryError` on a path that must only ever return a verdict. every surrogate is
            # above the ascii range, so the cached ascii flag settles the common argument without
            # scanning it at all.
            if not nested.isascii() and _SURROGATE_RANGE.search(nested) is not None:
                return True
        elif type(nested) is list:
            stack.extend(nested)
        elif type(nested) is dict:
            stack.extend((*nested, *nested.values()))
    return False


def _parse_decimal_literal(value: str) -> Decimal:
    significand, separator, exponent = value.lower().lstrip("-").partition("e")
    digits = significand.replace(".", "")
    if len(digits) > _MAX_NUMERIC_LITERAL_DIGITS:
        raise ValueError(f"numeric literal exceeds {_MAX_NUMERIC_LITERAL_DIGITS}-digit limit")
    if separator:
        magnitude = exponent.lstrip("+-0")
        limit = str(_MAX_NUMERIC_LITERAL_EXPONENT)
        if len(magnitude) > len(limit) or (len(magnitude) == len(limit) and magnitude > limit):
            raise ValueError(
                f"numeric exponent exceeds {_MAX_NUMERIC_LITERAL_EXPONENT} magnitude limit"
            )
    return Decimal(value)


def _parse_integer_literal(value: str) -> int | Decimal:
    parsed = _parse_decimal_literal(value)
    return parsed if parsed.is_zero() and parsed.is_signed() else int(parsed)


def _raise_nonfinite(value: str) -> None:
    raise ValueError(f"non-finite json constant {value}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, nested in pairs:
        if key in value:
            raise ValueError(f"duplicate json object key {key!r}")
        value[key] = nested
    return value


def _json_values_equal(left: Any, right: Any) -> bool:
    if _is_json_number(left) and _is_json_number(right):
        return _as_decimal(left) == _as_decimal(right)
    if type(left) is not type(right):
        return False
    if type(left) is list:
        return len(left) == len(right) and all(
            _json_values_equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    if type(left) is dict:
        return set(left) == set(right) and all(
            _json_values_equal(left[key], right[key]) for key in left
        )
    return left == right


def _is_json_number(value: Any) -> bool:
    return type(value) in {Decimal, float, int}


def _as_decimal(value: Decimal | float) -> Decimal:
    if type(value) in {Decimal, int}:
        return Decimal(value)
    return Decimal(json.dumps(value, allow_nan=False))


def _dump_exact_json(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return str(value)
    if type(value) is Decimal:
        if not value.is_finite():
            raise ValueError("non-finite decimal")
        exponent = value.as_tuple().exponent
        if exponent >= 0 and len(value.as_tuple().digits) + exponent <= _MAX_FIXED_DECIMAL_DIGITS:
            return format(value, "f")
        return str(value).replace("E", "e")
    if type(value) is float:
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    if type(value) is str:
        return json.dumps(value, ensure_ascii=False)
    if type(value) is list:
        return "[" + ",".join(_dump_exact_json(item) for item in value) + "]"
    if type(value) is dict:
        members = (
            f"{json.dumps(key, ensure_ascii=False)}:{_dump_exact_json(item)}"
            for key, item in value.items()
        )
        return "{" + ",".join(members) + "}"
    raise TypeError(f"unsupported exact JSON value {type(value).__name__}")


def _validate_tool_argument_complexity(value: Any, path: str, error_type: type[Exception]) -> None:
    _validate_json_value_complexity(
        value, path, error_type, budget=[0], max_nodes=_MAX_SCHEMA_NODES, kind="tool argument"
    )


def _validate_json_value_complexity(
    value: Any,
    path: str,
    error_type: type[Exception],
    *,
    budget: list[int],
    max_nodes: int,
    kind: str,
) -> None:
    stack = [(value, 0)]
    while stack:
        nested, depth = stack.pop()
        budget[0] += 1
        if depth > _MAX_SCHEMA_DEPTH or budget[0] > max_nodes:
            raise error_type(f"{path} exceeds the supported {kind} complexity")
        if kind == "enum value" and type(nested) in {float, Decimal}:
            raise error_type(f"{path} numeric enum members must be JSON integers")
        if (
            kind == "enum value"
            and type(nested) is int
            and (nested <= -_MAX_ENUM_INTEGER_MAGNITUDE or nested >= _MAX_ENUM_INTEGER_MAGNITUDE)
        ):
            raise error_type(
                f"{path} numeric literal exceeds {_MAX_NUMERIC_LITERAL_DIGITS}-digit limit"
            )
        if type(nested) is list:
            stack.extend((item, depth + 1) for item in nested)
        elif type(nested) is dict:
            if kind == "enum value" and any(type(key) in {float, Decimal} for key in nested):
                raise error_type(f"{path} numeric enum members must be JSON integers")
            stack.extend((item, depth + 1) for item in nested.values())


# how deeply a declared tool schema may nest. the declaration is copied and rendered recursively,
# so an unbounded one would exhaust the interpreter stack (a server error) rather than be refused.
# openai's own strict mode allows 10 levels; this leaves generous room above that.
MAX_DECLARATION_DEPTH = 64


def _require_bounded_depth(value: Any, path: str, error_type: type[Exception]) -> None:
    """refuse a json value nested past ``MAX_DECLARATION_DEPTH``, checked without recursion."""

    stack = [(value, 0)]
    while stack:
        nested, depth = stack.pop()
        if depth > MAX_DECLARATION_DEPTH:
            raise error_type(f"{path} nests deeper than {MAX_DECLARATION_DEPTH} levels")
        if type(nested) is list:
            stack.extend((item, depth + 1) for item in nested)
        elif type(nested) is dict:
            stack.extend((item, depth + 1) for item in nested.values())


def _json_copy(value: Any, path: str, error_type: type[Exception]) -> Any:
    if type(value) is list:
        return [_json_copy(item, path, error_type) for item in value]
    if type(value) is dict:
        detached: dict[str, Any] = {}
        for key, nested in value.items():
            if type(key) is not str:
                raise error_type(f"{path} must contain only string-keyed JSON objects")
            detached[key] = _json_copy(nested, path, error_type)
        return detached
    if type(value) is float:
        if not math.isfinite(value):
            raise error_type(f"{path} must contain only finite JSON values")
        return value
    if type(value) in {bool, int, str, type(None)}:
        return value
    raise error_type(f"{path} must contain only exact JSON values")
