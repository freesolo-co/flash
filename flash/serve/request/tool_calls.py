"""request-owned tool declaration, schema, history, and capability validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from flash.core.catalog import TOOL_CALLING_MODELS
from flash.serve.contract.protocol import MAX_CHAT_REQUEST_BYTES, TEXT_TYPES
from flash.serve.request import text_scan
from flash.serve.request.custom_tools import (
    _CUSTOM_TOOL_PARAMETERS,
    _custom_format_note,
    _normalize_custom_format,
)
from flash.serve.request.custom_tools import (
    CUSTOM_TOOL_INPUT as CUSTOM_TOOL_INPUT,
)
from flash.serve.request.custom_tools import (
    TOOL_KIND_CUSTOM as TOOL_KIND_CUSTOM,
)
from flash.serve.request.custom_tools import (
    custom_tool_calls_as_functions as custom_tool_calls_as_functions,
)
from flash.serve.request.exact_json import (
    _MAX_SCHEMA_DEPTH,
    _as_decimal,
    _is_json_number,
    _json_copy,
    _require_bounded_depth,
    _validate_json_value_complexity,
)
from flash.serve.request.exact_json import (
    _MAX_SCHEMA_NODES as _MAX_SCHEMA_NODES,
)
from flash.serve.request.exact_json import (
    _SURROGATE_RANGE as _SURROGATE_RANGE,
)
from flash.serve.request.exact_json import (
    _contains_unpaired_surrogate as _contains_unpaired_surrogate,
)
from flash.serve.request.exact_json import (
    _decode_json_object as _decode_json_object,
)
from flash.serve.request.exact_json import (
    _dump_exact_json as _dump_exact_json,
)
from flash.serve.request.exact_json import (
    _json_values_equal as _json_values_equal,
)
from flash.serve.request.exact_json import (
    _load_exact_json as _load_exact_json,
)
from flash.serve.request.exact_json import (
    _render_template_argument as _render_template_argument,
)
from flash.serve.request.exact_json import (
    _template_json_object as _template_json_object,
)
from flash.serve.request.exact_json import (
    _validate_tool_argument_complexity as _validate_tool_argument_complexity,
)
from flash.serve.request.schema_types import _decimal_is_integral, _matches_type
from flash.serve.request.text_scan import TOOL_CALL_END, TOOL_CALL_START
from flash.serve.request.text_scan import skip_whitespace as _skip_whitespace
from flash.serve.request.tool_template import last_query_index, rendered_turn_prefix
from flash.serve.request.tool_validation import (
    _NAME_RE as _NAME_RE,
)
from flash.serve.request.tool_validation import _identifier_name
from flash.serve.request.tool_validation import (
    validate_tool_calls as validate_tool_calls,
)
from flash.serve.request.tool_validation import (
    validate_tool_history as validate_tool_history,
)

_FUNCTION_START, _FUNCTION_END = text_scan.FUNCTION_START, text_scan.FUNCTION_END
_PARAMETER_START, _PARAMETER_END = text_scan.PARAMETER_START, text_scan.PARAMETER_END
_VIABLE_PARAMETER_END_RE = text_scan.VIABLE_PARAMETER_END_RE

TOOL_PARSER_QWEN3_CODER = "qwen3_coder"
_REPLAY_CONTAINER_TYPE = "replay_container"
# the node ceiling is per declaration and the tool maximum bounds how many declarations there are,
# so together they already cap a request at 128 x 512 nodes. normalizing that maximum, wiring it,
# and normalizing it again through the serving envelope measures 0.22s, so a separate smaller
# aggregate ceiling would reject valid catalogs without protecting against a measured cost.
_MAX_TOOLS, _MAX_ENUM_VALUES = 128, 128
# the parser charges four work units per input character, so a request that stays under the
# transport cap can never buy more parser work here than the fixed generation budget allows.
_MAX_REPLAY_TEMPLATE_CHARS = MAX_CHAT_REQUEST_BYTES
_SCHEMA_TYPES = frozenset(["array", "boolean", "integer", "null", "number", "object", "string"])  # fmt: skip
# a parameter flash cannot type structurally (a composition, a missing type, a union with a
# container) is parsed as free text and decoded as json when it is json, the qwen3_coder default.
# the marker lives only in the parser's structural view; callers and the template see their own
# declaration unchanged.
ANY_SCHEMA_MARKER = "_flash_any"
_ANY_SCHEMA: dict[str, Any] = {"type": "string", ANY_SCHEMA_MARKER: True}
_EMPTY_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}


def is_any_schema(schema: Mapping[str, Any]) -> bool:
    return schema.get(ANY_SCHEMA_MARKER) is True


def _any_schema(types: Sequence[str] | None = None) -> dict[str, Any]:
    """a value written as free text. a union that admits strings keeps its member types, so the
    parser decodes text as json only into a type the declaration allows (`"123"` stays a string
    under `["string", "null"]`)."""

    schema = dict(_ANY_SCHEMA)
    if types is not None:
        schema["types"] = list(types)
    return schema


# a union that can never be a string (`Optional[int]`, `object | null`, ...) is written as one json
# value, so it is delimited like a json container rather than as free text. free text would make two
# optional neighbours ambiguous, and the parser rejects an ambiguous call outright.
JSON_VALUE_TYPE = "_flash_json"


def _json_value_schema(types: Sequence[str]) -> dict[str, Any]:
    return {"type": JSON_VALUE_TYPE, "types": list(types)}


def _union_schema(types: Sequence[str], *, direct: bool) -> dict[str, Any] | None:
    """the structural schema for a type union, or None when it is a plain nested scalar union."""

    containers = any(member in {"array", "object"} for member in types)
    if not containers and not direct:
        return None
    return _any_schema(types) if "string" in types else _json_value_schema(types)


@dataclass(frozen=True, slots=True)
class FunctionTool:
    """one declared function.

    ``parameters`` is the parser's structural view (types, properties, items, enum, required).
    ``declared`` is the caller's schema exactly as sent, every json schema keyword included, and is
    what the chat template renders, so constraints like ``maxItems`` reach the model.
    """

    name: str
    description: str | None
    parameters: dict[str, Any]
    declared: dict[str, Any] | None = None
    # openai `custom` tools take one free-text `input` instead of json arguments. flash shows them
    # to the model as a function with a single string parameter and returns custom-shaped calls.
    kind: str = "function"
    format: dict[str, Any] | None = None

    @property
    def custom(self) -> bool:
        return self.kind == TOOL_KIND_CUSTOM

    def wire(self) -> dict[str, Any]:
        """the openai declaration this tool was normalized from; normalizing it is idempotent."""

        if self.custom:
            custom: dict[str, Any] = {"name": self.name}
            if self.description is not None:
                custom["description"] = self.description
            if self.format is not None:
                custom["format"] = _json_copy(self.format, "format", ValueError)
            return {"type": TOOL_KIND_CUSTOM, "custom": custom}
        source = self.parameters if self.declared is None else self.declared
        parameters = _json_copy(source, "parameters", ValueError)
        function = {"name": self.name, "parameters": parameters}
        if self.description is not None:
            function["description"] = self.description
        return {"type": "function", "function": function}

    def template_wire(self) -> dict[str, Any]:
        """the function declaration the chat template renders for this tool."""

        if not self.custom:
            return self.wire()
        input_schema: dict[str, Any] = {"type": "string"}
        note = _custom_format_note(self.format)
        if note:
            input_schema["description"] = note
        function: dict[str, Any] = {
            "name": self.name,
            "parameters": {
                "type": "object",
                "properties": {CUSTOM_TOOL_INPUT: input_schema},
                "required": [CUSTOM_TOOL_INPUT],
            },
        }
        if self.description is not None:
            function["description"] = self.description
        return {"type": "function", "function": function}


def qualified_tool_parser(base_model: str) -> str | None:
    return TOOL_PARSER_QWEN3_CODER if base_model in TOOL_CALLING_MODELS else None


def normalize_tools(
    value: object, *, error_type: type[Exception] = ValueError
) -> tuple[FunctionTool, ...]:
    if type(value) is not list or not value:
        raise error_type("tools must be a nonempty array of function or custom declarations")
    if len(value) > _MAX_TOOLS:
        raise error_type(f"tools may contain at most {_MAX_TOOLS} declarations")
    normalized: list[FunctionTool] = []
    names: set[str] = set()
    # the enum budget spans the list because enum values are counted against one shared ceiling,
    # while the node budget is per declaration: see the ceiling comments above.
    enum_budget = [0]
    for index, raw in enumerate(value):
        kind = raw.get("type") if type(raw) is dict else None
        if type(kind) is not str or kind not in {"function", TOOL_KIND_CUSTOM}:
            raise error_type(f"tools[{index}].type must be function or custom")
        if raw["type"] == TOOL_KIND_CUSTOM:
            tool = _normalize_custom_tool(raw, index, error_type)
            if tool.name in names:
                raise error_type(f"duplicate tool function name {tool.name!r}")
            names.add(tool.name)
            normalized.append(tool)
            continue
        if set(raw) != {"type", "function"}:
            raise error_type(f"tools[{index}] must contain exactly type and function")
        function = raw["function"]
        if type(function) is not dict:
            raise error_type(f"tools[{index}].function must be an object")
        if "name" not in function:
            raise error_type(f"tools[{index}].function.name is required")
        # `strict` asks openai for grammar-constrained arguments. flash validates every parsed call
        # against the declaration instead, so the flag is accepted and the call shape is the same.
        strict = function.get("strict")
        if strict is not None and type(strict) is not bool:
            raise error_type(f"tools[{index}].function.strict must be a boolean")
        name = _identifier_name(function["name"], f"tools[{index}].function.name", error_type)
        if name in names:
            raise error_type(f"duplicate tool function name {name!r}")
        names.add(name)
        description = function.get("description")
        if description is not None and type(description) is not str:
            raise error_type(f"tools[{index}].function.description must be a string")
        raw_parameters = function.get("parameters")
        if raw_parameters is None:
            raw_parameters = _EMPTY_PARAMETERS
        path = f"tools[{index}].function.parameters"
        _require_bounded_depth(raw_parameters, path, error_type)
        declared = _json_copy(raw_parameters, path, error_type)
        if type(declared) is not dict:
            raise error_type(f"{path} must be a JSON Schema object")
        declared = _canonical_schema(declared)
        budget = [0]
        parameters = _normalize_schema(declared, path, error_type, depth=0, budget=budget, enum_budget=enum_budget, root=True, defs=_schema_definitions(declared))  # fmt: skip
        normalized.append(FunctionTool(name, description, parameters, declared))
    if any(
        _contains_unpaired_surrogate(tool.description)
        or _contains_unpaired_surrogate(tool.declared)
        for tool in normalized
    ):
        raise error_type("tools cannot contain an unpaired surrogate")
    return tuple(normalized)


def _normalize_custom_tool(
    raw: Mapping[str, Any], index: int, error_type: type[Exception]
) -> FunctionTool:
    if set(raw) != {"type", TOOL_KIND_CUSTOM}:
        raise error_type(f"tools[{index}] must contain exactly type and custom")
    custom = raw[TOOL_KIND_CUSTOM]
    if type(custom) is not dict or "name" not in custom:
        raise error_type(f"tools[{index}].custom must be an object with a name")
    name = _identifier_name(custom["name"], f"tools[{index}].custom.name", error_type)
    description = custom.get("description")
    if description is not None and type(description) is not str:
        raise error_type(f"tools[{index}].custom.description must be a string")
    format_ = _normalize_custom_format(
        custom.get("format"), f"tools[{index}].custom.format", error_type
    )
    return FunctionTool(
        name,
        description,
        _json_copy(_CUSTOM_TOOL_PARAMETERS, "parameters", error_type),
        kind=TOOL_KIND_CUSTOM,
        format=format_,
    )


def _canonical_schema(raw: Any) -> Any:
    """the declaration as the template renders it.

    the keywords flash has always understood keep their established order and defaults (an object
    always carries `properties`, `required` and a closed `additionalProperties`), so a schema that
    was already accepted renders byte-for-byte as before and adapters trained on that rendering see
    the same prompt. every other keyword follows verbatim, so the model also sees bounds, patterns,
    formats and compositions.
    """

    if type(raw) is not dict:
        return raw
    out: dict[str, Any] = {}
    for key in ("type", "description", "enum"):
        if key in raw:
            out[key] = raw[key]
    # a `$ref` brings its own fields; synthetic defaults here would override the referenced
    # `properties`/`required` when the reference is merged during normalization.
    is_object = raw.get("type") == "object" and not {"$ref", "allOf", "anyOf", "oneOf"} & set(raw)
    properties = raw.get("properties")
    if type(properties) is dict:
        out["properties"] = {name: _canonical_schema(child) for name, child in properties.items()}
    elif is_object:
        out["properties"] = {}
    if "items" in raw:
        out["items"] = _canonical_schema(raw["items"])
    if is_object:
        out["required"] = raw.get("required", [])
        out["additionalProperties"] = raw.get("additionalProperties", False)
    for key, value in raw.items():
        out.setdefault(key, value)
    return out


def tools_wire(tools: Sequence[FunctionTool] | None) -> list[dict[str, Any]] | None:
    return None if tools is None else [tool.wire() for tool in tools]


def tools_template_wire(tools: Sequence[FunctionTool] | None) -> list[dict[str, Any]] | None:
    """the declarations the chat template renders: custom tools appear as one-string functions."""

    return None if tools is None else [tool.template_wire() for tool in tools]


def tools_active(tools: object, tool_choice: object) -> bool:
    """declared tools reach the template and parser unless the caller chose `none`."""
    return tools is not None and tool_choice is not None and tool_choice != "none"


def validate_tool_control_presence(
    tools: object,
    tool_choice: object,
    parallel_tool_calls: bool | None,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    if tools is None and (tool_choice is not None or parallel_tool_calls is not None):
        raise error_type("tool controls require tools")


def validate_tool_request_contract(
    *,
    tools: Sequence[FunctionTool] | None,
    tool_choice: object,
    thinking: bool,
    tool_parser: str | None,
    error_type: type[Exception] = ValueError,
) -> None:
    """validate the active tool capability after authoritative thinking resolution."""

    if not tools_active(tools, tool_choice):
        return
    if tool_parser != TOOL_PARSER_QWEN3_CODER:
        raise error_type("this serving engine is not qualified for tool calling")


def validate_tool_stop_sequences(
    stop: Sequence[str],
    *,
    tools: Sequence[FunctionTool] | None,
    tool_choice: object,
    error_type: type[Exception] = ValueError,
) -> None:
    if not tools_active(tools, tool_choice):
        return
    markers = [TOOL_CALL_START, TOOL_CALL_END, _FUNCTION_START, _FUNCTION_END, _PARAMETER_START, _PARAMETER_END]  # fmt: skip
    for tool in tools:
        markers.append(f"{_FUNCTION_START}{tool.name}>")
        markers.extend(f"{_PARAMETER_START}{name}>" for name in tool.parameters["properties"])
    # both checks are predicates on one stop value, so a repeat can only repeat its own verdict,
    # and `merge_stop_sequences` drops it before generation. bounding the scan by the distinct
    # values keeps a caller from buying event-loop time by the copy.
    distinct_stop = dict.fromkeys(stop)
    marker_chars = sum(len(marker) for marker in markers)
    stop_chars = sum(len(stop_value) for stop_value in distinct_stop)
    if len(distinct_stop) * marker_chars + len(markers) * stop_chars > 16 * 1024 * 1024:
        raise error_type("active tool stop validation exceeds the supported complexity")
    if any(text_scan.overlaps_any(stop_value, markers) for stop_value in distinct_stop) or any(
        stop_value and _skip_whitespace(stop_value, 0) == len(stop_value)
        for stop_value in distinct_stop
    ):
        raise error_type(
            "stop sequences cannot overlap qwen tool-call grammar markers or whitespace separators "
            "while tools are active (tool_choice other than 'none')"
        )


def validate_tool_history_replay(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[FunctionTool] | None,
    *,
    error_type: type[Exception] = ValueError,
) -> None:
    """reject historical function arguments the qwen template cannot replay exactly."""
    tool_map = {} if tools is None else {tool.name: tool for tool in tools}
    last_query = last_query_index(messages)
    for message_index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        calls = tuple(message.get("tool_calls", ()))
        if not calls:
            continue
        probe: list[tuple[FunctionTool, dict[str, Any], dict[str, Any]]] = []
        for call_index, call in enumerate(calls):
            function = call["function"]
            try:
                arguments = _decode_json_object(function["arguments"])
                tool = tool_map.get(function["name"])
                if tool is None:
                    # without a declaration, this checks only whether the call is self-consistent
                    # under a schema derived from its own keys and values. a marker naming a key
                    # absent from this historical call is deliberately plain content, because no
                    # such parameter exists in the replay probe.
                    tool = _historical_replay_tool(function["name"], arguments)
                probe.append((tool, arguments, _template_json_object(function["arguments"])))
            except ValueError as exc:
                raise error_type(f"message {message_index} tool call {call_index} {exc}") from exc
        # the template renders the whole assistant turn as one block, and a competing assignment
        # in a later call can only be seen against that block. validating calls one at a time
        # would accept a turn the parser rejects as ambiguous.
        try:
            _validate_template_roundtrip(
                probe,
                rendered_turn_prefix(message, message_index > last_query),
                answer_prefix=rendered_turn_prefix(
                    message, message_index > last_query, answer_only=True
                ),
            )
        except ValueError as exc:
            raise error_type(f"message {message_index} {exc}") from exc


def detached_template_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    detached: list[dict[str, Any]] = []
    for message in messages:
        copied = dict(message)
        content = copied.get("content")
        if isinstance(content, list):
            detached_content = [
                dict(block) if isinstance(block, dict) else block for block in content
            ]
            copied["content"] = (
                "".join(block["text"] for block in detached_content)
                if copied.get("role") == "tool"
                and all(
                    isinstance(block, dict)
                    and block.get("type") in TEXT_TYPES
                    and isinstance(block.get("text"), str)
                    for block in detached_content
                )
                else detached_content
            )
        calls = copied.get("tool_calls")
        if isinstance(calls, list):
            converted = []
            for call in calls:
                cloned = dict(call)
                function = dict(cloned["function"])
                function["arguments"] = _template_json_object(function["arguments"])
                cloned["function"] = function
                converted.append(cloned)
            copied["tool_calls"] = converted
        detached.append(copied)
    return detached


def _schema_definitions(root: Mapping[str, Any]) -> dict[str, Any]:
    """local ``$ref`` targets: ``#/$defs/<name>`` and ``#/definitions/<name>``."""

    found: dict[str, Any] = {}
    for key in ("$defs", "definitions"):
        table = root.get(key)
        if type(table) is dict:
            for name, target in table.items():
                found[f"#/{key}/{name}"] = target
    return found


def _normalize_schema(
    raw: object,
    path: str,
    error_type: type[Exception],
    *,
    depth: int,
    budget: list[int],
    enum_budget: list[int],
    root: bool = False,
    direct: bool = False,
    defs: Mapping[str, Any] | None = None,
    refs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """reduce one json schema node to the structural view the tool parser reads.

    any json schema is accepted. keywords the parser has no use for (bounds, patterns, formats,
    defaults, titles, ...) are kept only in the declaration the template renders. what the parser
    cannot type exactly becomes the private ``any`` schema rather than an error, so the structural
    view always accepts at least every value the declaration does.
    """

    if not root and (raw is True or raw == {}):
        return dict(_ANY_SCHEMA)
    if type(raw) is not dict:
        raise error_type(f"{path} must be a JSON Schema object")
    budget[0] += 1
    if depth > _MAX_SCHEMA_DEPTH or budget[0] > _MAX_SCHEMA_NODES:
        raise error_type(f"{path} exceeds the supported schema complexity")
    defs = {} if defs is None else defs
    nested: dict[str, Any] = {
        "error_type": error_type,
        "budget": budget,
        "enum_budget": enum_budget,
        "defs": defs,
    }

    reference = raw.get("$ref")
    if type(reference) is str:
        target = defs.get(reference)
        if type(target) is not dict or reference in refs:
            # a remote or recursive reference cannot be inlined into a finite structural view.
            if root:
                raise error_type(f"{path} must be a root object schema")
            return dict(_ANY_SCHEMA)
        merged = {**target, **{key: value for key, value in raw.items() if key != "$ref"}}
        return _normalize_schema(merged, path, depth=depth, root=root, direct=direct, refs=(*refs, reference), **nested)  # fmt: skip

    merged_all_of = _merge_all_of(raw, defs)
    if merged_all_of is not None:
        return _normalize_schema(merged_all_of, path, depth=depth, root=root, direct=direct, refs=refs, **nested)  # fmt: skip

    if root and "type" not in raw and not {"anyOf", "oneOf", "allOf"} & set(raw):
        # openai treats a parameters object without a type as an object.
        raw = {**raw, "type": "object"}
    schema_type = _structural_type(raw, path, depth=depth, refs=refs, **nested)
    if type(schema_type) is dict:  # a composition that reduced to one structural schema
        if root and schema_type.get("type") != "object":
            raise error_type(f"{path} must be a root object schema")
        if type(schema_type["type"]) is list:
            union = _union_schema(schema_type["type"], direct=direct)
            if union is not None:
                return union
        return schema_type
    if root and schema_type != "object":
        raise error_type(f"{path} must be a root object schema")
    if schema_type is None:
        return dict(_ANY_SCHEMA)
    if type(schema_type) is list:
        union = _union_schema(schema_type, direct=direct)
        if union is not None:
            return union

    normalized: dict[str, Any] = {"type": schema_type}
    description = raw.get("description")
    if type(description) is str:
        normalized["description"] = description
    enum = _structural_enum(raw, schema_type, path, error_type, enum_budget=enum_budget, direct=direct)  # fmt: skip
    if enum is not None:
        normalized["enum"] = enum
    if schema_type == "object":
        properties = raw.get("properties")
        properties = properties if type(properties) is dict else {}
        if root:
            for name in properties:
                _identifier_name(name, f"{path}.properties key", error_type)
        elif any(not name for name in properties):
            raise error_type(f"{path}.properties keys must be nonempty strings")
        required = raw.get("required")
        required = required if type(required) is list else []
        normalized["properties"] = {
            name: _normalize_schema(
                child,
                f"{path}.properties.{name}",
                depth=depth + 1,
                # a property of the root object is written as its own parameter value, so a string
                # one is bounded by the grammar. anything deeper is inside rendered json.
                direct=root,
                refs=refs,
                **nested,
            )
            for name, child in properties.items()
        }
        # a required name with no declared property can never be written as a parameter, so
        # keeping it would make every call unparseable rather than enforce anything.
        normalized["required"] = list(
            dict.fromkeys(name for name in required if type(name) is str and name in properties)
        )
        # an omitted `additionalProperties` stays closed, as flash has always rendered and parsed
        # it; only an explicit `true` or schema opens the object to undeclared keys.
        normalized["additionalProperties"] = raw.get("additionalProperties", False) is not False
    elif schema_type == "array":
        items = raw.get("items")
        normalized["items"] = (
            _normalize_schema(items, f"{path}.items", depth=depth + 1, refs=refs, **nested)
            if type(items) is dict or items is True
            else dict(_ANY_SCHEMA)
        )
    return normalized


def _merge_all_of(raw: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any] | None:
    """fold an ``allOf`` of object branches into one node, or None when there is nothing to fold.

    properties are merged and required names unioned; any other keyword keeps the node's own
    value first. a branch that is not a local object schema leaves the composition as declared.
    """

    branches = raw.get("allOf")
    if type(branches) is not list or not branches:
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


def _structural_type(
    raw: Mapping[str, Any],
    path: str,
    *,
    error_type: type[Exception],
    depth: int,
    budget: list[int],
    enum_budget: list[int],
    defs: Mapping[str, Any],
    refs: tuple[str, ...],
) -> str | list[str] | dict[str, Any] | None:
    """the parser type of one node, or None when only ``any`` describes it.

    returns a fully normalized schema instead when a composition reduces to one structural schema.
    """

    declared = raw.get("type")
    types: list[str]
    if type(declared) is str:
        if declared not in _SCHEMA_TYPES:
            return None
        types = [declared]
    elif type(declared) is list and declared:
        if any(type(member) is not str or member not in _SCHEMA_TYPES for member in declared):
            return None
        types = list(dict.fromkeys(declared))
    elif declared is None:
        inferred = _inferred_type(raw)
        if inferred is None:
            return _composed_schema(raw, path, error_type=error_type, depth=depth, budget=budget, enum_budget=enum_budget, defs=defs, refs=refs)  # fmt: skip
        types = [inferred]
    else:
        return None
    if raw.get("nullable") is True and "null" not in types:
        types.append("null")
    return types[0] if len(types) == 1 else types


def _inferred_type(raw: Mapping[str, Any]) -> str | None:
    if "const" in raw:
        return _json_type_of(raw["const"])
    enum = raw.get("enum")
    if type(enum) is list and enum:
        kinds = {_json_type_of(item) for item in enum}
        if kinds <= {"integer", "number"}:
            return "number" if "number" in kinds else "integer"
        return kinds.pop() if len(kinds) == 1 else None
    if {"properties", "required", "additionalProperties"} & set(raw):
        return "object"
    if "items" in raw:
        return "array"
    return None


def _json_type_of(value: Any) -> str | None:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float:
        return "integer" if value.is_integer() else "number"
    if type(value) is str:
        return "string"
    if type(value) is list:
        return "array"
    if type(value) is dict:
        return "object"
    return None


def _composed_schema(
    raw: Mapping[str, Any],
    path: str,
    *,
    error_type: type[Exception],
    depth: int,
    budget: list[int],
    enum_budget: list[int],
    defs: Mapping[str, Any],
    refs: tuple[str, ...],
) -> list[str] | dict[str, Any] | None:
    """reduce ``anyOf``/``oneOf``/``allOf`` to one structural schema where that is exact."""

    nested: dict[str, Any] = {
        "error_type": error_type,
        "budget": budget,
        "enum_budget": enum_budget,
        "defs": defs,
    }
    for key in ("anyOf", "oneOf"):
        branches = raw.get(key)
        if type(branches) is not list or not branches:
            continue
        reduced = [
            _normalize_schema(branch, f"{path}.{key}[{index}]", depth=depth, refs=refs, **nested)
            for index, branch in enumerate(branches)
        ]
        if any(is_any_schema(branch) for branch in reduced):
            return None
        if len(reduced) == 1:
            return reduced[0]
        plain = [branch for branch in reduced if branch["type"] != "null"]
        # `Optional[X]` for a scalar X is a nullable X, keeping X's enum.
        if (
            len(plain) == 1
            and len(reduced) == 2
            and type(plain[0]["type"]) is str
            and plain[0]["type"] in _SCHEMA_TYPES - {"array", "object"}
        ):
            merged = {**plain[0], "type": [plain[0]["type"], "null"]}
            if "enum" in merged:
                merged["enum"] = [*merged["enum"], None]
            return merged
        types: list[str] = []
        for branch in reduced:
            branch_type = branch["type"]
            if branch_type == JSON_VALUE_TYPE:
                members = branch["types"]
            else:
                members = branch_type if type(branch_type) is list else [branch_type]
            types.extend(member for member in members if member not in types)
        containers = any(member in {"array", "object"} for member in types)
        if containers or any("enum" in branch for branch in reduced):
            # a member's own shape cannot be enforced across branches, only the union of types.
            return None if "string" in types else _json_value_schema(types)
        return types
    branches = raw.get("allOf")
    if type(branches) is list and len(branches) == 1 and type(branches[0]) is dict:
        merged = {**branches[0], **{k: v for k, v in raw.items() if k != "allOf"}}
        return _normalize_schema(merged, path, depth=depth, refs=refs, **nested)
    return None


def _structural_enum(
    raw: Mapping[str, Any],
    schema_type: str | list[str],
    path: str,
    error_type: type[Exception],
    *,
    enum_budget: list[int],
    direct: bool,
) -> list[Any] | None:
    """the enum the parser enforces, or None to accept every value of the type.

    an enum flash cannot enforce exactly is dropped rather than rejected: the structural view may
    accept more than the declaration, never less.
    """

    enum: object = [raw["const"]] if "const" in raw else raw.get("enum")
    if type(enum) is not list or not enum or len(enum) > _MAX_ENUM_VALUES:
        return None
    try:
        for enum_index, item in enumerate(enum):
            _validate_json_value_complexity(
                item,
                f"{path}.enum[{enum_index}]",
                error_type,
                budget=enum_budget,
                max_nodes=_MAX_ENUM_VALUES * _MAX_SCHEMA_NODES,
                kind="enum value",
            )
        detached = _json_copy(enum, path, error_type)
    except error_type:
        return None
    if any(not _matches_type(item, schema_type) for item in detached):
        return None
    # only a value the grammar writes directly between its own delimiters can be made
    # unreadable by carrying one. a string nested inside a container is written as part of that
    # container's json, which `_find_json_container_end` delimits by brace depth and quoting, so
    # the same characters round trip there. a direct one falls back to free text instead.
    if (
        direct
        and schema_type == "string"
        and any(_string_enum_conflicts_with_tool_grammar(item) for item in detached)
    ):
        return None
    unique: dict[tuple[Any, ...], Any] = {}
    for item in detached:
        unique.setdefault(_json_value_fingerprint(item), item)
    return list(unique.values())


def _canonicalize_integer_values(value: Any, schema: Mapping[str, Any]) -> Any:
    schema_type = schema["type"]
    types = schema_type if type(schema_type) is list else [schema_type]
    if "integer" in types and "number" not in types and type(value) is Decimal:
        return value.to_integral_value()
    if is_any_schema(schema):
        return value
    if schema_type == "object":
        properties = schema["properties"]
        return {
            name: _canonicalize_integer_values(nested, properties[name])
            if name in properties
            else nested
            for name, nested in value.items()
        }
    if schema_type == "array":
        return [_canonicalize_integer_values(nested, schema["items"]) for nested in value]
    return value


def _historical_replay_tool(name: str, arguments: Mapping[str, Any]) -> FunctionTool:
    # container values are already exact json text at the template boundary, so their nested
    # schema is unknowable and irrelevant here. the private parser-only type preserves the
    # container boundary while the probe checks parameter ownership and scalar coercion.
    return FunctionTool(
        name,
        None,
        {
            "type": "object",
            "properties": {
                field: {"type": _historical_replay_type(value)}
                for field, value in arguments.items()
            },
            "required": list(arguments),
            "additionalProperties": False,
        },
    )


def _historical_replay_type(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int or (type(value) is Decimal and _decimal_is_integral(value)):
        return "integer"
    if type(value) in {Decimal, float}:
        return "number"
    if type(value) is str:
        return "string"
    return _REPLAY_CONTAINER_TYPE


def _validate_template_roundtrip(
    probe: Sequence[tuple[FunctionTool, dict[str, Any], dict[str, Any]]],
    prefix: str = "",
    *,
    answer_prefix: str | None = None,
) -> None:
    from flash.serve.request.tool_call_text import tool_call_block
    from flash.serve.runtime.tool_calls import parse_qwen3_coder_output

    failure = "tool calls cannot be replayed exactly by the tool template"
    # a short numeric literal renders as up to 1024 digits, so the rendered turn can be orders
    # of magnitude larger than the request that carried it. accumulate under an explicit ceiling
    # rather than joining first, so an expanding history is rejected before it is materialized.
    blocks: list[str] = []
    size = 0
    if prefix:
        blocks.append(prefix)
        size += len(prefix)
        if size > _MAX_REPLAY_TEMPLATE_CHARS:
            raise ValueError(failure)
    for tool, decoded, rendered in probe:
        blocks.append(tool_call_block(tool.name, decoded, rendered))
        size += len(blocks[-1])
        if size > _MAX_REPLAY_TEMPLATE_CHARS:
            raise ValueError(failure)
    if prefix and answer_prefix is not None:
        blocks[0] = answer_prefix
    text = "".join(blocks)
    replay_tools = _merged_replay_tools(probe)
    # replay must grant exactly what a generation parse of this same text would grant. restating
    # the formula here only lets the two sides drift, and whichever side is narrower rejects a turn
    # the other is willing to emit. the ceiling above already bounds this text, so replay opts out
    # of the fixed cap and closure holds by construction rather than by keeping two formulas equal.
    result = parse_qwen3_coder_output(
        text,
        replay_tools,
        id_factory=lambda: "call_replay",
        _work_limit=None,
    )
    if len(result.calls) != len(probe):
        raise ValueError(failure)
    for call, (_, decoded, _) in zip(result.calls, probe, strict=True):
        if not _json_values_equal(call.argument_object, decoded):
            raise ValueError(failure)


def _merged_replay_tools(
    probe: Sequence[tuple[FunctionTool, dict[str, Any], dict[str, Any]]],
) -> tuple[FunctionTool, ...]:
    # one turn can call the same function with different optional arguments, so the parser
    # needs the union of observed keys, while only keys present in every call stay required.
    # a declared tool is one shared object for every call naming it, so only self-derived
    # probes can differ under the same name.
    merged: dict[str, FunctionTool] = {}
    for tool, _, _ in probe:
        existing = merged.get(tool.name)
        if existing is None or existing is tool:
            merged[tool.name] = tool
            continue
        properties = dict(existing.parameters["properties"])
        for name, schema in tool.parameters["properties"].items():
            prior = properties.get(name)
            if prior is None:
                properties[name] = schema
                continue
            merged_type = _merged_historical_replay_type(prior["type"], schema["type"])
            if merged_type is None:
                raise ValueError("tool calls cannot be replayed exactly by the tool template")
            properties[name] = {"type": merged_type}
        # a declared schema is normalized against the node budget, so one function can expose at
        # most this many root properties. the union of self-derived probes has no such gate, and a
        # turn repeating one name with disjoint keys could otherwise synthesize a declaration
        # orders of magnitude wider than anything generation can emit. holding the union to the
        # same budget costs no closure and keeps the parser's declaration scan proportional.
        if len(properties) > _MAX_SCHEMA_NODES - 1:
            raise ValueError("tool calls cannot be replayed exactly by the tool template")
        required = set(existing.parameters["required"]) & set(tool.parameters["required"])
        merged[tool.name] = FunctionTool(
            tool.name,
            None,
            {
                "type": "object",
                "properties": properties,
                "required": [name for name in properties if name in required],
                "additionalProperties": False,
            },
        )
    return tuple(merged.values())


def _merged_historical_replay_type(left: str, right: str) -> str | None:
    if left == right:
        return left
    if {left, right} == {"integer", "number"}:
        return "number"
    return None


def _json_value_fingerprint(value: Any) -> tuple[Any, ...]:
    if _is_json_number(value):
        return ("number", _as_decimal(value))
    if type(value) is list:
        return ("array", *(_json_value_fingerprint(item) for item in value))
    if type(value) is dict:
        return ("object", *((key, _json_value_fingerprint(value[key])) for key in sorted(value)))
    return (type(value).__name__, value)


def _string_enum_conflicts_with_tool_grammar(value: str) -> bool:
    """whether an enum value could close its own parameter and be read as grammar.

    an enum value reaches the megabytes and this runs synchronously on the request path, so
    stepping to every inert delimiter in python holds the event loop. only a delimiter followed,
    after whitespace, by the next parameter or the function end can close a value, so the engine
    finds one in a single native scan instead of one python iteration per occurrence.
    """
    return _VIABLE_PARAMETER_END_RE.search(value) is not None
