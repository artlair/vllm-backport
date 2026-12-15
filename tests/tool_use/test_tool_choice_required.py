# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import regex as re
from openai.types.responses import FunctionTool, WebSearchTool
from pydantic import TypeAdapter

from tests.parser.engine.replay_harness import MockTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.parser.abstract_parser import DelegatingParser
from vllm.tool_parsers.abstract_tool_parser import ToolParser
from vllm.tool_parsers.streaming import (
    RequiredToolCallScanner,
    extract_required_tool_call_streaming,
)
from vllm.tool_parsers.utils import (
    find_tool_properties,
    get_json_schema_from_tools,
)

pytestmark = pytest.mark.cpu_test

EXAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to find the weather for"
                        ", e.g. 'San Francisco'",
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
        "strict": True,
    },
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get the weather forecast for a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to get the forecast for, e.g. "
                        "'New York'",
                    },
                    "days": {
                        "type": "integer",
                        "description": "Number of days to get the forecast for (1-7)",
                    },
                },
                "required": ["city", "days"],
                "additionalProperties": False,
            },
        },
        "strict": True,
    },
]


def _compile_and_check(
    tools: list[ChatCompletionToolsParam], sample_output, should_match: bool
):
    # self = MagicMock(tool_choice="required", tools=tools)
    # schema = ChatCompletionRequest._get_json_schema_from_tool(self)
    schema = get_json_schema_from_tools(tools=tools, tool_choice="required")
    assert isinstance(schema, dict)

    # use build_regex_from_schema used in JSONLogitsProcessor to create Guide
    from outlines_core.json_schema import build_regex_from_schema

    regex = build_regex_from_schema(json.dumps(schema))
    compiled = re.compile(regex)
    matches = compiled.fullmatch(json.dumps(sample_output)) is not None

    assert matches == should_match


VALID_TOOL_OUTPUTS = [
    ([{"name": "get_current_weather", "parameters": {"city": "Vienna"}}], True),
    (
        [
            {"name": "get_current_weather", "parameters": {"city": "Vienna"}},
            {"name": "get_current_weather", "parameters": {"city": "Berlin"}},
        ],
        True,
    ),
    ([{"name": "get_forecast", "parameters": {"city": "Vienna", "days": 7}}], True),
    (
        [
            {"name": "get_forecast", "parameters": {"city": "Vienna", "days": 7}},
            {"name": "get_current_weather", "parameters": {"city": "Vienna"}},
        ],
        True,
    ),
    (
        [
            {"name": "get_forecast", "parameters": {"city": "Vienna", "days": 7}},
            {"name": "get_current_weather", "parameters": {"city": "Vienna"}},
            {"name": "get_forecast", "parameters": {"city": "Berlin", "days": 7}},
            {"name": "get_current_weather", "parameters": {"city": "Berlin"}},
        ],
        True,
    ),
]

VALID_TOOLS = [t[0] for t in VALID_TOOL_OUTPUTS]


@pytest.mark.parametrize(
    "sample_output, should_match",
    VALID_TOOL_OUTPUTS
    + [
        (None, False),
        ([], False),  # empty list cannot be generated
        ({}, False),  # empty object cannot be generated
        ([{}], False),  # list with empty object cannot be generated
        (
            [
                {  # function without required parameters cannot be generated
                    "name": "get_current_weather"
                }
            ],
            False,
        ),
        (
            [
                {  # function without required parameters cannot be generated
                    "name": "get_current_weather",
                    "parameters": {},
                }
            ],
            False,
        ),
        (
            [
                {  # function without required parameters cannot be generated
                    "name": "get_current_weather",
                    "parameters": None,
                }
            ],
            False,
        ),
        (
            {  # tool call without lists cannot be generated
                "name": "get_current_weather",
                "parameters": {"city": "Vienna"},
            },
            False,
        ),
        (
            [
                {  # tool call with extra parameters cannot be generated
                    "name": "get_current_weather",
                    "parameters": {"city": "Vienna", "extra": "value"},
                }
            ],
            False,
        ),
        (
            [
                {  # tool call where parameters are first cannot be generated
                    "parameters": {"city": "Vienna"},
                    "name": "get_current_weather",
                }
            ],
            False,
        ),
        (
            [
                {  # tool call without all required parameters cannot be generated
                    "name": "get_forecast",
                    "parameters": {"city": "Vienna"},
                }
            ],
            False,
        ),
        (  # tool call with incorrect name/parameters cannot be generated
            [{"name": "get_weather", "parameters": {"city": "Vienna", "days": 7}}],
            False,
        ),
        (  #  tool call with both valid and empty function cannot be generated
            [{"name": "get_current_weather", "parameters": {"city": "Vienna"}}, {}],
            False,
        ),
    ],
)
def test_structured_outputs_json(sample_output, should_match):
    _compile_and_check(
        tools=TypeAdapter(list[ChatCompletionToolsParam]).validate_python(
            EXAMPLE_TOOLS
        ),
        sample_output=sample_output,
        should_match=should_match,
    )


def update_parameters_none(tool: ChatCompletionToolsParam) -> ChatCompletionToolsParam:
    tool.function.parameters = None
    return tool


def update_parameters_empty_dict(
    tool: ChatCompletionToolsParam,
) -> ChatCompletionToolsParam:
    tool.function.parameters = {}
    return tool


@pytest.mark.parametrize(
    "sample_output, should_match",
    [
        (None, False),
        ([], False),  # empty list cannot be generated
        ({}, False),  # empty object cannot be generated
        ([{}], False),  # list with empty object cannot be generated
        (
            [
                {  # function without required parameters cannot be generated
                    "name": "get_current_weather"
                }
            ],
            False,
        ),
        (
            [
                {  # function without required parameters cannot be generated
                    "name": "get_current_weather",
                    "parameters": None,
                }
            ],
            False,
        ),
        (
            [
                {  # function with extra parameters cannot be generated
                    "name": "get_current_weather",
                    "parameters": {"extra": "value"},
                }
            ],
            False,
        ),
        (
            [
                {  # only function with empty parameters object is valid
                    "name": "get_current_weather",
                    "parameters": {},
                }
            ],
            True,
        ),
    ],
)
@pytest.mark.parametrize(
    "update_parameters", [update_parameters_none, update_parameters_empty_dict]
)
def test_structured_outputs_json_without_parameters(
    sample_output, should_match, update_parameters
):
    updated_tools = [deepcopy(EXAMPLE_TOOLS[0])]
    tools = TypeAdapter(list[ChatCompletionToolsParam]).validate_python(updated_tools)
    tools = list(map(update_parameters, tools))
    assert all(
        [
            tool.function.parameters is None or tool.function.parameters == {}
            for tool in tools
        ]
    )
    _compile_and_check(
        tools=tools, sample_output=sample_output, should_match=should_match
    )


def _stream_required_tool_calls(
    output_json: str,
    deltas: list[str],
    tool_call_id_type: str = "random",
    tool_call_idx: int | None = None,
) -> list[dict]:
    """Feed ``deltas`` (which concatenate to ``output_json``) through the
    required-tool streaming helper and rebuild the calls per array index,
    checking that every index gets exactly one id/name chunk first."""
    assert "".join(deltas) == output_json
    scanner = RequiredToolCallScanner()
    calls: dict[int, dict] = {}
    for delta_text in deltas:
        delta_message, _ = extract_required_tool_call_streaming(
            delta_text=delta_text,
            tool_call_idx=tool_call_idx,
            tool_call_id_type=tool_call_id_type,
            scanner=scanner,
        )
        if delta_message is None:
            continue
        assert delta_message.tool_calls
        for tc in delta_message.tool_calls:
            assert tc.function is not None
            if tc.id is not None:
                assert tc.index not in calls, "id/name sent twice for one index"
                assert tc.type == "function"
                assert tc.function.name
                calls[tc.index] = {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "",
                }
            else:
                assert tc.index in calls, "arguments before id/name"
                assert tc.function.name is None
                assert tc.function.arguments
                calls[tc.index]["arguments"] += tc.function.arguments
    assert list(calls) == list(range(len(calls)))
    return [calls[i] for i in range(len(calls))]


def _fixed_len_deltas(text: str, delta_len: int) -> list[str]:
    return [text[i : i + delta_len] for i in range(0, len(text), delta_len)]


@pytest.mark.parametrize("delta_len", [1, 13])
def test_streaming_parameters_before_name(delta_len):
    output = [
        {"parameters": call["parameters"], "name": call["name"]} for call in TWO_CALLS
    ]
    _assert_streams_to(output, _fixed_len_deltas(json.dumps(output), delta_len))


def _assert_streams_to(output: list[dict], deltas: list[str]) -> None:
    calls = _stream_required_tool_calls(json.dumps(output), deltas)
    assert [
        {"name": c["name"], "parameters": json.loads(c["arguments"])} for c in calls
    ] == output
    for call, expected in zip(calls, output):
        assert call["arguments"] == json.dumps(expected["parameters"])


@pytest.mark.parametrize("output", VALID_TOOLS)
@pytest.mark.parametrize("empty_params", [False, True])
@pytest.mark.parametrize("delta_len", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_streaming_output_valid(output, empty_params, delta_len):
    output = deepcopy(output)
    if empty_params:
        output = [{"name": o["name"], "parameters": {}} for o in output]
    _assert_streams_to(output, _fixed_len_deltas(json.dumps(output), delta_len))


@pytest.mark.parametrize(
    "city",
    [
        "a { b",
        "a } b",
        "a }} b",
        'a " } b',
        r"a \ } b",
        # Text that looks like the end of one call and the start of another.
        '"}}, {"name": "get_forecast", "parameters": {"city": "x',
    ],
)
@pytest.mark.parametrize("delta_len", [1, 2, 3, 8, 9999])
def test_streaming_output_valid_with_braces_in_string(city, delta_len):
    output = [
        {"name": "get_current_weather", "parameters": {"city": city}},
        {"name": "get_forecast", "parameters": {"city": city, "days": 1}},
    ]
    _assert_streams_to(output, _fixed_len_deltas(json.dumps(output), delta_len))


def test_streaming_output_valid_with_trailing_extra_data():
    output = [{"name": "get_current_weather", "parameters": {"city": "Vienna"}}]
    output_json = json.dumps(output) + "\nDONE"
    calls = _stream_required_tool_calls(output_json, _fixed_len_deltas(output_json, 3))
    assert [
        {"name": c["name"], "parameters": json.loads(c["arguments"])} for c in calls
    ] == output


TWO_CALLS = [
    {"name": "get_current_weather", "parameters": {"city": "Dallas"}},
    {"name": "get_forecast", "parameters": {"city": "Dallas", "days": 3}},
]


def _split_at(text: str, cuts: list[int]) -> list[str]:
    bounds = [0, *cuts, len(text)]
    return [text[a:b] for a, b in zip(bounds, bounds[1:])]


def test_streaming_multiple_calls_completed_in_one_delta():
    """Regression test for #60351: a delta that completes more than one
    call must stream every call, not only the last one."""
    text = json.dumps(TWO_CALLS)
    _assert_streams_to(TWO_CALLS, [text[:1], text[1:]])
    _assert_streams_to(TWO_CALLS, [text])


def test_streaming_delta_crossing_call_boundary():
    """A delta that closes one call and opens the next must attribute the
    closing argument text to the first call and still announce the next."""
    text = json.dumps(TWO_CALLS)
    boundary = text.index("}, {") + 1
    name_end = text.index('"get_forecast"') + 6
    for cuts in (
        [boundary - 1, name_end],  # '}, {"name": "get_f' in one delta
        [boundary - 2, boundary + 2],  # '"}}, {' then the rest
        [boundary + 2],  # opening brace of the next call ends a delta
    ):
        _assert_streams_to(TWO_CALLS, _split_at(text, cuts))


def test_streaming_invalid_name_string_is_never_announced():
    """A closed name that is not a valid JSON string must not be streamed
    (the non-streaming path rejects such an array as well)."""
    text = '[{"name": "bad\\x", "parameters": {"city": "x"}}]'
    assert _stream_required_tool_calls(text, _fixed_len_deltas(text, 4)) == []


def test_streaming_tool_call_idx_increments_per_started_call():
    """kimi_k2 ids number the calls started in one delta consecutively."""
    text = json.dumps(TWO_CALLS)
    calls = _stream_required_tool_calls(
        text, [text], tool_call_id_type="kimi_k2", tool_call_idx=5
    )
    assert [c["id"] for c in calls] == [
        "functions.get_current_weather:5",
        "functions.get_forecast:6",
    ]


FUNCTION_TOOL = FunctionTool(
    type="function",
    name="get_weather",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
)
WEB_SEARCH_TOOL = WebSearchTool(type="web_search")


class TestNonFunctionToolsSkipped:
    """Non-function tools (web_search, etc.) must be silently skipped
    by the tool-schema utilities instead of raising TypeError."""

    def test_find_tool_properties_skips_web_search(self):
        tools = [WEB_SEARCH_TOOL, FUNCTION_TOOL]
        props = find_tool_properties(tools, "get_weather")
        assert props == {"city": {"type": "string"}}

    def test_find_tool_properties_only_non_function_tools(self):
        props = find_tool_properties([WEB_SEARCH_TOOL], "get_weather")
        assert props == {}

    def test_get_json_schema_with_mixed_tools(self):
        tools = [WEB_SEARCH_TOOL, FUNCTION_TOOL]
        schema = get_json_schema_from_tools(tools=tools, tool_choice="required")
        assert isinstance(schema, dict)
        any_of = schema["items"]["anyOf"]
        assert len(any_of) == 1
        assert any_of[0]["properties"]["name"]["enum"] == ["get_weather"]


class _RequiredParser(DelegatingParser):
    tool_parser_cls = ToolParser


@pytest.mark.parametrize("cross_boundary", [False, True])
def test_required_tool_ids_across_deltas(cross_boundary):
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="kimi_k2"), hf_overrides=None
    )
    parser = _RequiredParser(MockTokenizer({}, []), model_config=model)
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    text = json.dumps(TWO_CALLS + TWO_CALLS[:1])
    cuts = [text.rindex("}, {") + 1]
    if cross_boundary:
        cuts.insert(0, text.index("Dallas") + 2)
    ids: list[str] = []
    for part in _split_at(text, cuts):
        delta = parser.parse_delta(
            part, [], request, prompt_token_ids=[], finished=False
        )
        if delta:
            ids.extend(tc.id for tc in delta.tool_calls if tc.id is not None)
    assert ids == [
        "functions.get_current_weather:0",
        "functions.get_forecast:1",
        "functions.get_current_weather:2",
    ]


@pytest.mark.parametrize("chunk", [1, 1024])
def test_required_tool_first_fields_are_stable(chunk):
    text = (
        r'[{"na\u006de":"stub","para\u006deters":{"x":[null,true,1]},'
        '"name":"other","parameters":{}}]'
    )
    calls = _stream_required_tool_calls(text, _fixed_len_deltas(text, chunk))
    assert [(c["name"], c["arguments"]) for c in calls] == [
        ("stub", '{"x":[null,true,1]}')
    ]


@pytest.mark.parametrize("chunk", [1, 1024])
@pytest.mark.parametrize(
    "text",
    [
        'junk [{"name":"stub","parameters":{}}]',
        '[{"name":"stub","parameters":{bad}}]',
        r'[{"na\xme":"stub","parameters":{}}]',
        '[{"name":"stub" "parameters":{}}]',
    ],
)
def test_required_tool_invalid_prefix_is_not_announced(text, chunk):
    assert _stream_required_tool_calls(text, _fixed_len_deltas(text, chunk)) == []


@pytest.mark.parametrize(
    "invalid",
    [
        "trX",
        "true0",
        "01",
        "1foo",
        "1.e",
        "-Infinity",
        "1e++",
        "NaN",
        r'"\q',
        r'"\u0z',
        '"a\n',
    ],
)
def test_required_invalid_prefix_does_not_announce(invalid):
    prefix = '[{"name":"stub","parameters":{"a":' + invalid
    assert not _stream_required_tool_calls(prefix, [prefix])
    # An error is terminal, even if subsequent chunks contain a valid call.
    rest = '}},{"name":"other","parameters":{}}]'
    assert not _stream_required_tool_calls(prefix + rest, [prefix, rest])


@pytest.mark.parametrize(
    "tail,expected",
    [
        ("X}}]", '{"a":tr'),
        ("true"[2:] + "} bad]", '{"a":true}'),
    ],
)
def test_required_error_preserves_announced_prefix(tail, expected):
    scanner = RequiredToolCallScanner()
    chunks = ['[{"name":"stub","parameters":{"a":tr', tail, "ignored"]
    emitted = []
    for part in chunks:
        delta, announced = extract_required_tool_call_streaming(
            scanner=scanner,
            delta_text=part,
            tool_call_idx=0,
            tool_call_id_type="kimi_k2",
        )
        assert announced
        if delta:
            emitted.extend(delta.tool_calls)
    assert [c.id for c in emitted if c.id] == ["functions.stub:0"]
    assert "".join(c.function.arguments for c in emitted) == expected


@pytest.mark.parametrize("chunk", [1, 4, 1024])
@pytest.mark.parametrize(
    "value",
    [
        "null",
        "true",
        "false",
        "-1.25e-2",
        "0",
        '[1,"x",{}]',
        r'"{\"a\":1}"',
        r'{"days":12,"n":0.0,"s":"\u0041","more":[null,true,false]}',
    ],
)
def test_required_all_json_values_preserve_next_call(chunk, value):
    text = '[{"name":"a","parameters":' + value + '},{"name":"b","parameters":{}}]'
    calls = _stream_required_tool_calls(text, _fixed_len_deltas(text, chunk))
    assert [c["arguments"] for c in calls] == [value, "{}"]
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    _, _, batch = parser.parse(text, req)
    assert [(c.name, json.loads(c.arguments)) for c in batch] == [
        (c["name"], json.loads(c["arguments"])) for c in calls
    ]
    assert type(json.loads(batch[0].arguments)) is type(json.loads(value))


@pytest.mark.parametrize("chunk", [1, 7, 1024])
def test_required_batch_stream_agree_on_duplicate_call_fields(chunk):
    text = (
        r'[{"na\u006de":"stub","parameters":{"name":"first","name":"last",'
        r'"parameters":1,"parameters":2},"name":"other","para\u006deters":{}}]'
    )
    stream = _stream_required_tool_calls(text, _fixed_len_deltas(text, chunk))
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    _, _, calls = parser.parse(text, req)
    assert (
        [(c.name, json.loads(c.arguments)) for c in calls]
        == [(c["name"], json.loads(c["arguments"])) for c in stream]
        == [("stub", {"name": "last", "parameters": 2})]
    )


def test_reused_required_parser_announces_new_calls():
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    for call in TWO_CALLS:
        delta = parser.parse_delta(
            json.dumps([call]), [], req, prompt_token_ids=[], finished=True
        )
        assert delta.tool_calls[0].index == 0
        assert delta.tool_calls[0].function.name == call["name"]


@pytest.mark.parametrize(
    "text",
    [
        r'[{"name":"\ud800","parameters":{}}]',
        r'[{"name":"f","parameters":{"k":"\udc00"}}]',
        r'[{"name":"f","parameters":{"\ud800":1}}]',
    ],
)
def test_required_unpaired_surrogates_do_not_reach_response(text):
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    assert not parser.parse(text, req)[2]
    assert not _stream_required_tool_calls(text, [text])


def test_required_surrogate_pair_is_valid():
    text = r'[{"name":"\ud83d\ude00","parameters":{"k":"\ud83d\ude00"}}]'
    (call,) = _stream_required_tool_calls(text, list(text))
    assert call["name"] == "😀"
    assert json.loads(call["arguments"]) == {"k": "😀"}


@pytest.mark.parametrize(
    "text",
    [
        '[{"name":"stub"}]',
        '[{"name":"stub"},{"name":"other","parameters":{}}]',
        r'[{"name":"stub","parameters":{},"name":"\ud800"}]',
        r'[{"name":"stub","parameters":{"s":"\ud800","s":"ok"}}]',
        r'[{"name":"stub","parameters":{},"parameters":"\ud800"}]',
        '[{"name":"stub","parameters":NaN}]',
        '[{"name":"stub","parameters":Infinity}]',
        '[{"name":"stub","parameters":{}}] x',
        "[] []",
        '[{"name":"stub","parameters":{}',
    ],
)
def test_invalid_required_call_fails_before_any_announcement(text):
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    assert not parser.parse(text, req)[2]
    if text.endswith("]"):
        assert not _stream_required_tool_calls(text, [text])


@pytest.mark.parametrize("value", ["1e400", "1e-400", "[" * 300 + "0" + "]" * 300])
def test_required_batch_preserves_number_lexemes_and_deep_arguments(value):
    text = (
        '[{"name":"stub","parameters":{"x":'
        + value
        + '}},{"name":"other","parameters":null}]'
    )
    parser = _RequiredParser(MockTokenizer({}, []))
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    _, _, batch = parser.parse(text, req)
    streamed = _stream_required_tool_calls(text, list(text))
    assert (
        [c.arguments for c in batch]
        == [c["arguments"] for c in streamed]
        == ['{"x":' + value + "}", "null"]
    )


def test_required_tool_ids_restart_across_batch_and_stream_without_prompt():
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type="kimi_k2"), hf_overrides=None
    )
    parser = _RequiredParser(MockTokenizer({}, []), model_config=model)
    req = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "hi"}],
        tools=EXAMPLE_TOOLS,
        tool_choice="required",
    )
    text = json.dumps(TWO_CALLS)
    for _ in range(2):
        _, _, calls = parser.parse(text, req)
        delta = parser.parse_delta(text, [], req, finished=True)
        assert (
            [c.id for c in calls]
            == [c.id for c in delta.tool_calls]
            == ["functions.get_current_weather:0", "functions.get_forecast:1"]
        )
