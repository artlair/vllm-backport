# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.parser.engine.replay_harness import (
    DUMMY_TOOLS,
    MockTokenizer,
    _test_request,
    collect_output,
    replay_streaming,
)
from vllm.parser.deepseek_v41 import DeepSeekV41Parser, deepseek_v41_config
from vllm.parser.parser_manager import ParserManager

CALLS = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="get_weather">\n'
    '<｜DSML｜ parameter name="city" string="true">杭州</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="count" string="false">42</｜DSML｜ parameter>\n'
    '</｜DSML｜ invoke>\n<｜DSML｜ invoke name="add">\n'
    '<｜DSML｜ parameter name="x" string="false">1.5</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="y" string="false">2.25</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)

# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
V4_NAMED_CALLS = CALLS.replace("｜DSML｜ calls>", "｜DSML｜ tool_calls>")


def tokenizer_for(text, special_calls):
    vocab = {"<think>": 50, "</think>": 51, "<｜User｜>": 54, "<｜Assistant｜>": 55}
    if special_calls:
        vocab |= {"<｜DSML｜ calls>": 52, "</｜DSML｜ calls>": 53}
    tokens: list[tuple[int, str]] = []
    while text:
        special = next((marker for marker in vocab if text.startswith(marker)), None)
        piece = special or text[0]
        tokens.append((vocab[piece] if special else 100 + len(tokens), piece))
        text = text[len(piece) :]
    return MockTokenizer(vocab, tokens), tokens


def parser_for(tokenizer, controls):
    return parser_for_name("deepseek_v41", tokenizer, controls)


def parser_for_name(parser_name, tokenizer, controls):
    cls = ParserManager.get_parser(
        tool_parser_name=parser_name,
        reasoning_parser_name=parser_name,
        enable_auto_tools=True,
    )
    assert cls is not None
    return cls(tokenizer, chat_template_kwargs=controls)


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("special_calls", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_registered_adapters_parse_parallel_calls_across_chunks(
    thinking,
    special_calls,
    chunk_size,
):
    text = ("Plan.</think>" if thinking else "") + "Checking." + CALLS
    tokenizer, tokens = tokenizer_for(text, special_calls)
    parser = parser_for(tokenizer, {"thinking": thinking})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    assert output.reasoning == ("Plan." if thinking else "")
    assert output.content.strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [json.loads(call["arguments"]) for call in output.tool_calls] == [
        {"city": "杭州", "count": 42},
        {"x": 1.5, "y": 2.25},
    ]


@pytest.mark.parametrize("thinking", [False, True])
def test_registered_adapters_parse_complete_output(thinking):
    text = ("Plan.</think>" if thinking else "") + CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": thinking})
    reasoning, content, calls = parser.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert (reasoning or "") == ("Plan." if thinking else "")
    assert not (content or "").strip()
    assert [call.name for call in calls] == ["get_weather", "add"]
    assert json.loads(calls[0].arguments) == {"city": "杭州", "count": 42}


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_v4_wrapper_name_opens_tool_block(thinking, chunk_size):
    text = ("Plan.</think>" if thinking else "") + "Checking." + V4_NAMED_CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": thinking}),
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50 if thinking else 51],
        )
    )
    reasoning, content, calls = parser_for(tokenizer, {"thinking": thinking}).parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert output.reasoning == (reasoning or "") == ("Plan." if thinking else "")
    assert output.content.strip() == (content or "").strip() == "Checking."
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert [call.name for call in calls] == ["get_weather", "add"]
    assert (
        [json.loads(call["arguments"]) for call in output.tool_calls]
        == [json.loads(call.arguments) for call in calls]
        == [{"city": "杭州", "count": 42}, {"x": 1.5, "y": 2.25}]
    )


def test_v4_wrapper_name_ends_reasoning():
    text = "Plan." + V4_NAMED_CALLS
    tokenizer, tokens = tokenizer_for(text, False)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": True}),
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[50],
        )
    )
    assert output.reasoning == "Plan."
    assert not output.content.strip()
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]


@pytest.mark.parametrize(
    ("controls", "text", "expected_reasoning", "reasoning_tokens"),
    [
        ({"thinking": False}, "12", "", 0),
        ({"enable_thinking": False}, "12", "", 0),
        ({"thinking": True, "reasoning_effort": "none"}, "12", "", 0),
        ({}, "</think>12", "", 0),
        ({}, "Plan.</think>12", "Plan.", 5),
    ],
)
def test_reasoning_adapter_controls_and_usage(
    controls,
    text,
    expected_reasoning,
    reasoning_tokens,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, controls)
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
        )
    )
    assert output.reasoning == expected_reasoning
    assert output.content == "12"
    assert (
        parser.reasoning_parser.count_reasoning_tokens([tid for tid, _ in tokens])
        == reasoning_tokens
    )
    assert parser.is_reasoning_end([50, 100, 51])
    assert not parser.is_reasoning_end([51, 100, 50])


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("prompt_token_ids", "text", "expected_reasoning", "expected_content"),
    [
        # continue_final_message: the current turn already closed reasoning.
        ([54, 100, 55, 50, 101, 51, 102], "12", "", "12"),
        # A closed block in an earlier turn does not end this turn's reasoning.
        (
            [54, 100, 55, 50, 101, 51, 102, 54, 103, 55, 50],
            "Plan.</think>12",
            "Plan.",
            "12",
        ),
    ],
)
def test_prompt_closed_reasoning_is_scoped_to_current_turn(
    streaming,
    prompt_token_ids,
    text,
    expected_reasoning,
    expected_content,
):
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": True})
    output_ids = [tid for tid, _ in tokens]
    if streaming:
        output = collect_output(
            replay_streaming(
                parser,
                tokens,
                chunk_size=1,
                finished_on_last=True,
                prompt_token_ids=prompt_token_ids,
            )
        )
        reasoning, content = output.reasoning, output.content
    else:
        parser.set_prompt_token_ids(prompt_token_ids)
        reasoning, content, _ = parser.parse(
            text, _test_request(), model_output_token_ids=output_ids
        )
    assert (reasoning or "") == expected_reasoning
    assert content == expected_content
    assert (parser.reasoning_parser.count_reasoning_tokens(output_ids) == 0) == (
        not expected_reasoning
    )


def test_python_argument_conversion_and_partial_values():
    converter = deepseek_v41_config().arg_converter
    assert converter is not None
    raw = (
        '<｜DSML｜ parameter name="object" string="false">'
        '{"a": [true, null]}</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bad" string="false">[broken</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="bare">7</｜DSML｜ parameter>'
        '<｜DSML｜ parameter name="text" string="true">  a<b'
    )
    assert json.loads(converter(raw, True)) == {
        "object": {"a": [True, None]},
        "bad": "[broken",
        "bare": 7,
        "text": "  a<b",
    }


# The checkpoint drops the space that separates V4.1 tags from the V4 ones, and
# at long context emits the unspaced V4 wrapper outright. deepseek_v41_config
# rebuilds ``terminals`` wholesale, so it has to restate the variant tuples that
# deepseek_v4_config declares; otherwise a non-canonical spelling has no
# transition at all and the whole block leaks into content with no tool call.
def _spaced_block(wrapper):
    return (
        f"\n\n{wrapper}\n"
        '<｜DSML｜ invoke name="get_weather">\n'
        '<｜DSML｜ parameter name="city" string="true">杭州'
        "</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )


# A block that fell back to the V4 family is unspaced throughout: tolerating
# only its opener would strand the parser in TOOL_PREAMBLE.
V4_FAMILY_CALLS = (
    '\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n'
    '<｜DSML｜parameter name="city" string="true">杭州</｜DSML｜parameter>\n'
    "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
)

TOLERATED_BLOCKS = [
    pytest.param(_spaced_block("<｜DSML｜ calls>"), id="canonical-spaced"),
    pytest.param(_spaced_block("<｜DSML｜calls>"), id="wrapper-space-dropped"),
    pytest.param(_spaced_block("<｜DSML｜ call>"), id="wrapper-truncated"),
    pytest.param(V4_FAMILY_CALLS, id="unspaced-v4-family"),
]


@pytest.mark.parametrize("block", TOLERATED_BLOCKS)
@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
def test_streaming_recovers_every_tolerated_wrapper_spelling(block, chunk_size):
    text = "Checking." + block
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    output = collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=chunk_size,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[51],
        )
    )
    assert [call["name"] for call in output.tool_calls] == ["get_weather"]
    assert json.loads(output.tool_calls[0]["arguments"]) == {"city": "杭州"}
    assert output.content.strip() == "Checking."
    assert "DSML" not in output.content


@pytest.mark.parametrize("block", TOLERATED_BLOCKS)
def test_non_streaming_recovers_every_tolerated_wrapper_spelling(block):
    text = "Checking." + block
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    reasoning, content, calls = parser.parse(
        text,
        _test_request(tools=DUMMY_TOOLS),
        enable_auto_tools=True,
        model_output_token_ids=[tid for tid, _ in tokens],
    )
    assert [call.name for call in calls] == ["get_weather"]
    assert json.loads(calls[0].arguments) == {"city": "杭州"}
    assert (content or "").strip() == "Checking."
    assert "DSML" not in (content or "")


def test_variants_never_displace_the_canonical_spelling():
    """The first declared spelling is the one the format reports.

    ``terminal_literal`` backs the renderer, structural-tag grammars and any
    stop string handed to the sampler, so a tolerated misspelling must never
    become the spelling vLLM itself emits.
    """
    config = deepseek_v41_config()
    assert config.terminal_literal("TOOL_START") == "<｜DSML｜ calls>"
    assert config.terminal_literal("TOOL_END") == "</｜DSML｜ calls>"
    assert config.terminal_literal("INVOKE_PREFIX") == '<｜DSML｜ invoke name="'


def test_token_id_terminals_stay_single_canonical_strings():
    """Token-id matching has no variant form.

    ``token_id_terminals`` is typed ``dict[str, str]``: a special token is
    either in the vocab or it is not, so widening the text terminals must not
    leak tuples into it.
    """
    config = deepseek_v41_config()
    assert all(isinstance(v, str) for v in config.token_id_terminals.values())
    assert config.token_id_terminals["TOOL_START"] == "<｜DSML｜ calls>"
    assert config.token_id_terminals["TOOL_END"] == "</｜DSML｜ calls>"


def test_v4_misspelling_tolerance_is_not_regressed_by_v41_overrides():
    """The V4 parser keeps its own #56141 variants independently."""
    from vllm.parser.deepseek_v4 import deepseek_v4_config

    v4 = deepseek_v4_config().terminals["TOOL_START"]
    assert isinstance(v4, tuple)
    assert "<｜DSML｜tool_calls>" in v4
    assert "<｜DSML｜toolcalls>" in v4
    assert "<｜DSML｜tool>" in v4


# Prose that merely talks about the markup. The tolerated spellings enter the
# ordinary TOOL_START transition rather than the validated orphan-recovery
# path, so quoting one must never be enough to synthesise a tool call.
PROSE_FIXTURES = [
    pytest.param(
        "Wrap the call in <｜DSML｜tool_calls> and close it again.",
        id="mentions-v4-wrapper",
    ),
    pytest.param(
        "The V4.1 spelling is <｜DSML｜ calls>, not <｜DSML｜tool_calls>.",
        id="mentions-both-spellings",
    ),
    pytest.param(
        "Never emit <｜DSML｜tool> or <｜DSML｜toolcalls> as literal text.",
        id="mentions-misspellings",
    ),
    pytest.param(
        'An example is <｜DSML｜ invoke name="get_weather"> in prose.',
        id="mentions-orphan-invoke",
    ),
]


def _stream_prose(parser_name, prose):
    tokenizer, tokens = tokenizer_for(prose, False)
    parser = parser_for_name(parser_name, tokenizer, {"thinking": False})
    return collect_output(
        replay_streaming(
            parser,
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
            prompt_token_ids=[51],
        )
    )


@pytest.mark.parametrize("prose", PROSE_FIXTURES)
def test_tolerated_variants_do_not_fabricate_calls_from_prose(prose):
    """Widening TOOL_START must not turn quoted markup into a tool call.

    An opener with no matching close is swallowed rather than emitted, which is
    long-standing V4 behaviour and the reason the strict-admission gate exists;
    it is not what this asserts. What must hold is that an unclosed mention
    never yields a call, and that V4.1 does not diverge from the parser whose
    variants it now shares.
    """
    outputs = {
        name: _stream_prose(name, prose) for name in ("deepseek_v41", "deepseek_v4")
    }
    for name, output in outputs.items():
        assert output.tool_calls == [], f"{name}: fabricated {output.tool_calls}"
    v41, v4 = outputs["deepseek_v41"], outputs["deepseek_v4"]
    assert bool(v41.content.strip()) == bool(v4.content.strip()), (
        "V4.1 and V4 disagree on whether the mention survives: "
        f"{v41.content!r} vs {v4.content!r}"
    )


# A closed block naming a tool the request never declared is committed by both
# parsers: only the orphan-invoke recovery carries ``validate_tool_name``, so a
# properly wrapped block is trusted. That is pre-existing upstream behaviour and
# not this change's to fix -- but widening the wrapper spellings must not make
# V4.1 answer differently from V4 on the same shape.
UNDECLARED_BLOCK = {
    "deepseek_v4": (
        "Example:\n<｜DSML｜tool_calls>\n"
        '<｜DSML｜invoke name="delete_everything">\n'
        '<｜DSML｜parameter name="path" string="true">/</｜DSML｜parameter>\n'
        "</｜DSML｜invoke>\n</｜DSML｜tool_calls>"
    ),
    "deepseek_v41": (
        "Example:\n<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="delete_everything">\n'
        '<｜DSML｜ parameter name="path" string="true">/</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    ),
}


def test_wrapped_block_handling_matches_v4():
    results = {
        name: [c["name"] for c in _stream_prose(name, block).tool_calls]
        for name, block in UNDECLARED_BLOCK.items()
    }
    assert results["deepseek_v41"] == results["deepseek_v4"], results


@pytest.mark.parametrize(
    "partial_tag", ['<｜DSML｜ parameter name="j', "<｜DSML｜ parameter na"]
)
def test_partial_tag_after_gt_is_held_back(partial_tag):
    config = deepseek_v41_config()
    assert config.arg_converter is not None
    assert config.arg_value_extender is not None
    raw = '<｜DSML｜ parameter name="k" string="true">a > b' + partial_tag
    assert json.loads(config.arg_converter(raw, True)) == {"k": "a > b"}
    assert config.arg_value_extender(raw) is None


def test_long_string_argument_streams_before_close():
    # Regression for #52846: a string body has no ">" so it used to be
    # buffered until the closing parameter tag arrived.
    body = "A" * 4096
    text = (
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="emit">\n'
        f'<｜DSML｜ parameter name="text" string="true">{body}'
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "emit",
                "parameters": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                },
            },
        }
    ]
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    results = replay_streaming(
        parser, tokens, chunk_size=32, finished_on_last=True, tools=tools
    )
    arg_chunks = [
        tool_call.function.arguments
        for result in results
        if result
        for tool_call in result.tool_calls or []
        if tool_call.function and tool_call.function.arguments
    ]
    assert len(arg_chunks) > len(body) // 64
    assert json.loads("".join(arg_chunks)) == {"text": body}


@pytest.mark.parametrize("pre_set", [True, False])
def test_direct_delta_respects_closed_prompt_and_reuse(pre_set):
    tokenizer, _ = tokenizer_for("12", False)
    parser = DeepSeekV41Parser(tokenizer, chat_template_kwargs={"thinking": None})
    ids = [55, 50, 51]
    if pre_set:
        parser.set_prompt_token_ids(ids)
    delta = parser.parse_delta(
        "12", [100, 101], _test_request(), None if pre_set else ids, finished=True
    )
    assert delta.content == "12" and not delta.reasoning
    parser.set_prompt_token_ids(None)
    reasoning, content, _ = parser.parse("12", _test_request())
    assert reasoning == "12" and not content


@pytest.mark.parametrize("split", ["</｜DSML", "</｜DSML｜ par", "<"])
def test_delimiter_split_by_dropped_special_token(split):
    text = CALLS.replace("杭州", "hello")
    if split == "<":
        text = text.replace("</｜DSML｜ parameter>\n", "", 1)
    boundary = text.index(split, text.index("hello")) + len(split)
    _, tokens = tokenizer_for(text, False)
    tokens.insert(boundary, (99, "<｜pad｜>"))
    tokenizer = MockTokenizer({"<think>": 50, "</think>": 51, "<｜pad｜>": 99}, tokens)
    output = collect_output(
        replay_streaming(
            parser_for(tokenizer, {"thinking": False}),
            tokens,
            chunk_size=1,
            finished_on_last=True,
            tools=DUMMY_TOOLS,
        )
    )
    assert json.loads(output.tool_calls[0]["arguments"]) == {
        "city": "hello",
        "count": 42,
    }


@pytest.mark.parametrize("context_kind", ["simple", "parsable"])
@pytest.mark.parametrize("thinking", [False, True])
def test_responses_context_honors_prompt(context_kind, thinking):
    from vllm.entrypoints.openai.responses.context import ParsableContext, SimpleContext
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.outputs import CompletionOutput, RequestOutput

    tokenizer, tokens = tokenizer_for("12", False)
    controls = {"thinking": thinking}
    request = ResponsesRequest(
        model="test", input="test", chat_template_kwargs=controls
    )
    cls = type(parser_for(tokenizer, controls))
    output = RequestOutput(
        request_id="test",
        prompt=None,
        prompt_token_ids=[55, 50, 51] if thinking else [55],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="12",
                token_ids=[tid for tid, _ in tokens],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            )
        ],
        finished=True,
    )
    if context_kind == "simple":
        simple = SimpleContext(
            parser_cls=cls,
            tokenizer=tokenizer,
            request=request,
            chat_template_kwargs=controls,
        )
        simple.append_output(output)
        reasoning, content, _ = simple.response_parser.parse("12", request)
        assert content == "12" and not reasoning
    else:
        context = ParsableContext(
            tokenizer=tokenizer,
            parser_cls=cls,
            request=request,
            response_messages=[],
            available_tools=None,
            chat_template=None,
            chat_template_content_format="auto",
        )
        context.append_output(output)
        assert [m.type for m in context.response_messages] == ["message"]
        assert context.response_messages[0].content[0].text == "12"


@pytest.mark.parametrize("first_stream", [False, True])
@pytest.mark.parametrize("prompt", [None, [55, 50]])
def test_reused_direct_parser_starts_new_reasoning_and_tool_indices(
    first_stream, prompt
):
    tokenizer, _ = tokenizer_for("12", False)
    parser = DeepSeekV41Parser(tokenizer)
    req = _test_request(tools=DUMMY_TOOLS)
    parser.set_prompt_token_ids([55, 50, 51])
    if first_stream:
        first = parser.parse_delta(CALLS, [], req, finished=True)
        assert first.tool_calls[0].index == 0
    else:
        _, _, calls = parser.parse(CALLS, req, enable_auto_tools=True)
        assert len(calls) == 2
    delta = parser.parse_delta(
        "12", [100, 101], req, prompt_token_ids=prompt, finished=False
    )
    assert delta.reasoning == "12" and not delta.content
    following = parser.parse_delta("</think>" + CALLS, [], req, finished=True)
    assert following.tool_calls[0].index == 0
    parser.set_prompt_token_ids(None)
    final = parser.parse_delta("12", [100, 101], req, finished=True)
    assert final.reasoning == "12" and not final.content


def test_reused_delegating_parser_starts_tools_at_zero():
    tokenizer, _ = tokenizer_for("Plan.</think>" + CALLS, False)
    parser = parser_for(tokenizer, {"thinking": True})
    req = _test_request(tools=DUMMY_TOOLS)
    for _ in range(2):
        delta = parser.parse_delta(
            "Plan.</think>" + CALLS, [], req, [55, 50], finished=True
        )
        assert [tc.index for tc in delta.tool_calls] == [0, 1]
        assert delta.reasoning == "Plan."


@pytest.mark.parametrize("thinking", [True, False])
def test_explicit_stream_state_survives_first_delta(thinking):
    from vllm.parser.engine.parser_engine_config import ParserState

    tokenizer, _ = tokenizer_for("12", False)
    parser = DeepSeekV41Parser(tokenizer, chat_template_kwargs={"thinking": thinking})
    parser.initialize_streaming(
        ParserState.CONTENT if thinking else ParserState.REASONING
    )
    delta = parser.parse_delta("12", [100, 101], _test_request(), finished=True)
    assert (delta.content if thinking else delta.reasoning) == "12"


def test_reused_reasoning_adapter_invalidates_streaming_count_on_new_prompt():
    tokenizer, _ = tokenizer_for("Plan.</think>12", False)
    adapter = parser_for(tokenizer, {"thinking": True}).reasoning_parser
    adapter.extract_reasoning_streaming("", "Plan.", "Plan.", [], [100], [100])
    assert adapter.count_reasoning_tokens([100]) == 1
    adapter.set_prompt_token_ids([55, 50, 51])
    assert adapter.count_reasoning_tokens([100, 101]) == 0
    adapter.set_prompt_token_ids([55, 50])
    assert adapter.count_reasoning_tokens([100, 101]) == 2


@pytest.mark.parametrize("chunk_size", [1, 7, 10000])
@pytest.mark.parametrize("dialect", ["deepseek_v32", "deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize(
    ("params", "expected", "string_attr"),
    [
        ([("x", "first"), ("x", "second")], {"x": "first"}, "true"),
        ([("input", '{"x":"abc"}')], {"x": "abc"}, "true"),
        ([("arguments", '{"x":"abc"}')], {"x": "abc"}, "true"),
        ([("arguments", '{"x":"abc"}')], {"x": "abc"}, "false"),
        (
            [("arguments", '{"x":"abc"}'), ("x", "next")],
            {"arguments": '{"x":"abc"}', "x": "next"},
            "true",
        ),
    ],
)
def test_dsml_irreversible_prefixes_match_batch(
    chunk_size, dialect, params, expected, string_attr
):
    from vllm.parser.deepseek_v4 import DeepSeekV4Parser
    from vllm.parser.deepseek_v32 import DeepSeekV32Parser

    parser_cls, wrapper = {
        "deepseek_v32": (DeepSeekV32Parser, "function_calls"),
        "deepseek_v4": (DeepSeekV4Parser, "tool_calls"),
        "deepseek_v41": (DeepSeekV41Parser, "calls"),
    }[dialect]
    marker = "｜DSML｜ " if dialect == "deepseek_v41" else "｜DSML｜"
    body = "".join(
        f'<{marker}parameter name="{k}" string="{string_attr}">{v}</{marker}parameter>'
        for k, v in params
    )
    text = (
        f'<{marker}{wrapper}>\n<{marker}invoke name="stub">\n'
        f"{body}\n</{marker}invoke>\n</{marker}{wrapper}>"
    )
    tokenizer, tokens = tokenizer_for(text, False)
    tools = [_string_tool("stub", "x")]
    parser = parser_cls(tokenizer, chat_template_kwargs={"thinking": False})
    stream = collect_output(
        replay_streaming(
            parser, tokens, chunk_size=chunk_size, tools=tools, finished_on_last=True
        )
    )
    _, _, batch = parser.parse(text, _test_request(tools=tools), enable_auto_tools=True)
    assert (
        json.loads(stream.tool_calls[0]["arguments"])
        == json.loads(batch[0].arguments)
        == expected
    )


def test_delegating_prompt_setter_survives_reuse_and_expires():
    tokenizer, _ = tokenizer_for("12", False)
    parser = parser_for(tokenizer, {"thinking": True})
    for _ in range(2):
        parser.set_prompt_token_ids([55, 50, 51])
        delta = parser.parse_delta("12", [100, 101], _test_request(), finished=True)
        assert delta.content == "12" and not delta.reasoning
    reasoning, content, _ = parser.parse("Plan.</think>12", _test_request())
    assert reasoning == "Plan." and content == "12"


@pytest.mark.parametrize("batch", [False, True])
def test_tool_choice_none_expires_after_stream(batch):
    tokenizer, _ = tokenizer_for(CALLS, False)
    parser = parser_for(tokenizer, {"thinking": False})
    req = _test_request(tools=DUMMY_TOOLS)
    disabled = req.model_copy(update={"tool_choice": "none"})
    parser.parse_delta("OK", [], disabled, [55, 51], finished=True)
    if batch:
        _, _, calls = parser.parse(CALLS, req, enable_auto_tools=True)
        assert [call.name for call in calls] == ["get_weather", "add"]
    else:
        delta = parser.parse_delta(CALLS, [], req, [55, 51], finished=True)
        assert [call.function.name for call in delta.tool_calls] == [
            "get_weather",
            "add",
        ]


@pytest.mark.parametrize("split", [0, 14, 30, 60, 120])
def test_delegating_late_prompt_keeps_partial_dsml(split):
    tokenizer, _ = tokenizer_for("OK" + CALLS, False)
    parser = parser_for(tokenizer, {"thinking": False})
    request = _test_request(tools=DUMMY_TOOLS)
    output = collect_output(
        [
            parser.parse_delta("OK" + CALLS[:split], [], request, None, finished=False),
            parser.parse_delta(CALLS[split:], [], request, [55, 51], finished=True),
        ]
    )
    assert output.content.strip() == "OK"
    assert [tc["name"] for tc in output.tool_calls] == ["get_weather", "add"]
    assert json.loads(output.tool_calls[0]["arguments"]) == {
        "city": "杭州",
        "count": 42,
    }


@pytest.mark.parametrize("late_prompt", [[55, 50], [55, 51]])
def test_delegating_late_prompt_keeps_split_reasoning(late_prompt):
    tokenizer, _ = tokenizer_for("Plan.</think>Hello", False)
    parser = parser_for(tokenizer, {"thinking": True})
    request = _test_request()
    output = collect_output(
        [
            parser.parse_delta("Plan.</th", [], request, None, finished=False),
            parser.parse_delta("ink>Hello", [], request, late_prompt, finished=True),
        ]
    )
    assert output.reasoning == "Plan."
    assert output.content == "Hello"


def test_late_prompt_keeps_reasoning_token_count():
    tokenizer, _ = tokenizer_for("12", False)
    parser = parser_for(tokenizer, {"thinking": True})
    request = _test_request()
    parser.parse_delta("1", [100], request, None, finished=False)
    parser.parse_delta("2", [101], request, [55, 51], finished=True)
    assert parser.count_reasoning_tokens([100, 101]) == 2


def test_late_prompt_after_held_back_text_keeps_initial_phase():
    tokenizer, _ = tokenizer_for("12", False)
    parser = parser_for(tokenizer, {"thinking": True})
    request = _test_request()
    parser.parse_delta("", [100], request, None, finished=False)
    delta = parser.parse_delta("12", [101], request, [55, 51], finished=True)
    assert delta.reasoning == "12" and not delta.content


def test_delegating_prompt_during_empty_prefill_changes_initial_phase():
    tokenizer, _ = tokenizer_for("Hello", False)
    parser = parser_for(tokenizer, {"thinking": True})
    request = _test_request()
    assert parser.parse_delta("", [], request, None, finished=False) is None
    assert parser.parse_delta("", [], request, [55, 51], finished=False) is None
    delta = parser.parse_delta("Hello", [100], request, None, finished=True)
    assert delta.content == "Hello" and not delta.reasoning


def _string_tool(name, key):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": {key: {"type": "string"}}},
        },
    }


def _check_dsml_chunks(chunks, tools, expected):
    text = "".join(chunks)
    tokenizer, _ = tokenizer_for(text, False)
    parser = DeepSeekV41Parser(tokenizer, chat_template_kwargs={"thinking": False})
    tokens = list(enumerate(chunks, start=100))
    stream = collect_output(
        replay_streaming(
            parser, tokens, chunk_size=1, tools=tools, finished_on_last=True
        )
    )
    _, _, batch = parser.parse(text, _test_request(tools=tools), enable_auto_tools=True)
    assert [json.loads(call["arguments"]) for call in stream.tool_calls] == expected
    assert [json.loads(call.arguments) for call in batch] == expected


@pytest.mark.parametrize("key", ["arguments", "input"])
@pytest.mark.parametrize(
    "value", ["1" * 4400, "[" * 10000 + "0" + "]" * 10000], ids=["integer", "depth"]
)
def test_unparsable_wrapper_retains_original_string(key, value):
    wrapper = '{"x":' + value + "}"
    chunks = [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="stub">\n',
        (
            f'<｜DSML｜ parameter name="{key}" string="true">'
            f"{wrapper}</｜DSML｜ parameter>"
        ),
        "\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ]
    _check_dsml_chunks(chunks, [_string_tool("stub", "x")], [{key: wrapper}])


def test_json_string_prefix_can_become_literal_before_parameter_closes():
    chunks = [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="stub">\n',
        '<｜DSML｜ parameter name="x" string="false">"hel>lo" ',
        "world</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ]
    _check_dsml_chunks(chunks, [_string_tool("stub", "x")], [{"x": '"hel>lo" world'}])


def test_parallel_identical_dsml_arguments_use_each_slots_schema():
    tools = [_string_tool("no_wrapper", "x"), _string_tool("has_wrapper", "arguments")]
    value = '{"x":"a"}'
    body = (
        '<｜DSML｜ parameter name="arguments" string="true">'
        f"{value}</｜DSML｜ parameter>"
    )
    chunks = ["<｜DSML｜ calls>\n"]
    for name in ("no_wrapper", "has_wrapper"):
        chunks.extend(
            [f'<｜DSML｜ invoke name="{name}">\n', body, "\n</｜DSML｜ invoke>\n"]
        )
    chunks.append("</｜DSML｜ calls>")
    _check_dsml_chunks(chunks, tools, [{"x": "a"}, {"arguments": value}])


@pytest.mark.parametrize("attr", [' string="false"', "", ' string="unknown"'])
@pytest.mark.parametrize(
    "prefix,suffix,expected",
    [
        (" 1", " + 2", " 1 + 2"),
        ("1", "e-2", "0.01"),
        ("1e2", "0", "1e+20"),
        ("-0", "abc", "-0abc"),
    ],
)
def test_nonliteral_dsml_waits_for_complete_value(attr, prefix, suffix, expected):
    chunks = [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="stub">\n',
        f'<｜DSML｜ parameter name="x"{attr}>{prefix}',
        f"{suffix}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ]
    _check_dsml_chunks(chunks, [_string_tool("stub", "x")], [{"x": expected}])


@pytest.mark.parametrize(
    "key,attr,value",
    [
        pytest.param(
            "x", ' string="false"', "[" * 10000 + "0" + "]" * 10000, id="deep"
        ),
        pytest.param("x", "", r'"\ud800"', id="surrogate"),
        pytest.param("arguments", ' string="true"', r'{"x":"\ud800"}', id="wrapper"),
    ],
)
def test_unsupported_dsml_json_stays_literal(key, attr, value):
    chunks = [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="stub">\n',
        f'<｜DSML｜ parameter name="{key}"{attr}>{value}',
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ]
    _check_dsml_chunks(chunks, [_string_tool("stub", "x")], [{key: value}])


@pytest.mark.parametrize("schema", ["array", "object", ["array", "object", "string"]])
@pytest.mark.parametrize("attr", ["", ' string="true"', ' string="false"'])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param("[" * 10000 + "0" + "]" * 10000, id="recursion"),
        pytest.param("[" * 129 + "0" + "]" * 129, id="depth"),
        r'["\ud800"]',
        r'{"\udc00":1}',
        r'{"key":"\ud800"}',
    ],
)
def test_dsml_schema_coercion_keeps_unsupported_json_literal(schema, attr, value):
    tool = _string_tool("stub", "x")
    tool["function"]["parameters"]["properties"]["x"]["type"] = schema
    chunks = [
        '<｜DSML｜ calls>\n<｜DSML｜ invoke name="stub">\n',
        f'<｜DSML｜ parameter name="x"{attr}>{value}',
        "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    ]
    _check_dsml_chunks(chunks, [tool], [{"x": value}])


@pytest.mark.parametrize(
    "name,controls,start,body,end,prompt",
    [
        ("deepseek_v41", {"thinking": False}, "<think>", "plan", "</think>", [50]),
        ("mistral", {}, "[THINK]", "plan", "[/THINK]", [55]),
        (
            "gemma4",
            {"enable_thinking": True},
            "<|channel>",
            "thought\nplan",
            "<channel|>",
            [55],
        ),
    ],
)
@pytest.mark.parametrize("supply_prompt", [True, False])
@pytest.mark.parametrize("include_reasoning", [True, False])
def test_reasoning_only_from_content(
    name, controls, start, body, end, prompt, supply_prompt, include_reasoning
):
    vocab = {start: 50, end: 51, "[TOOL_CALLS]": 54, "<|turn>": 55}
    tokens = [(50, start), (100, body), (51, end), (101, "Hello")]
    tokenizer = MockTokenizer(vocab, tokens)
    parser_cls = ParserManager.get_parser(reasoning_parser_name=name)
    parser = parser_cls(tokenizer, chat_template_kwargs=controls)
    request = _test_request().model_copy(
        update={"include_reasoning": include_reasoning}
    )
    output = collect_output(
        [
            parser.parse_delta(
                text,
                [tid],
                request,
                prompt if supply_prompt else None,
                finished=tid == 101,
            )
            for tid, text in tokens
        ]
    )
    assert output.content == "Hello"
    assert output.reasoning == ("plan" if include_reasoning else "")


@pytest.mark.parametrize("prompt", [None, [], [55, 51]])
@pytest.mark.parametrize(
    "controls", [{"thinking": False}, {"reasoning_effort": "none"}]
)
def test_disabled_thinking_treats_plain_text_as_content(prompt, controls):
    tokenizer, _ = tokenizer_for("Hello", False)
    parser = ParserManager.get_parser(reasoning_parser_name="deepseek_v41")(
        tokenizer, chat_template_kwargs=controls
    )
    delta = parser.parse_delta("Hello", [100], _test_request(), prompt, finished=True)
    assert delta.content == "Hello" and not delta.reasoning


@pytest.mark.parametrize("wrapped", [True, False])
def test_no_prompt_hands_dsml_from_content_to_tools(wrapped):
    text = (
        CALLS
        if wrapped
        else CALLS.split("<｜DSML｜ calls>\n")[1].split("\n</｜DSML｜ calls>")[0]
    )
    tokenizer, tokens = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    request = _test_request(
        tools=[_string_tool("get_weather", "city"), _string_tool("add", "unused")]
    )
    output = collect_output(
        [
            parser.parse_delta(
                piece, [tid], request, None, finished=i + 1 == len(tokens)
            )
            for i, (tid, piece) in enumerate(tokens)
        ]
    )
    assert not output.content.strip()
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]


def _unprompted_stream(parser, request, chunks):
    return collect_output(
        [
            parser.parse_delta(
                chunk, [], request, None, finished=index == len(chunks) - 1
            )
            for index, chunk in enumerate(chunks)
        ]
    )


@pytest.mark.parametrize("choice", ["required", "named"])
@pytest.mark.parametrize("reasoning", ["", "<think>plan</think>"])
@pytest.mark.parametrize("size", [1, 2, 7, 1024])
def test_missing_prompt_json_tool_choice(choice, reasoning, size):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    named = choice == "named"
    raw = '{"x":"ok"}'
    text = reasoning + (raw if named else '[{"name":"stub","parameters":' + raw + "}]")
    tokenizer, _ = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    parser.tool_parser.supports_required_and_named = True
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": "Call stub"}],
        tools=[_string_tool("stub", "x")],
        tool_choice={"type": "function", "function": {"name": "stub"}}
        if named
        else choice,
    )
    output = _unprompted_stream(
        parser, request, [text[i : i + size] for i in range(0, len(text), size)]
    )
    assert output.reasoning == ("plan" if reasoning else "")
    assert not output.content
    assert [call["name"] for call in output.tool_calls] == ["stub"]
    assert output.tool_calls[0]["arguments"] == raw


@pytest.mark.parametrize("size", [1, 4, 1024])
@pytest.mark.parametrize("reasoning", ["", "[THINK]plan[/THINK]"])
def test_missing_prompt_mixed_reasoning_and_tool_grammar(size, reasoning):
    text = (
        reasoning + 'Hi <tool_call>{"name":"stub","arguments":{"x":"ok"}}</tool_call>'
    )
    tok = MockTokenizer({"[THINK]": 50, "[/THINK]": 51, "[TOOL_CALLS]": 52}, [])
    parser_cls = ParserManager.get_parser(
        tool_parser_name="hermes",
        reasoning_parser_name="mistral",
        enable_auto_tools=True,
    )
    parser = parser_cls(tok)
    output = _unprompted_stream(
        parser,
        _test_request(tools=DUMMY_TOOLS),
        [text[i : i + size] for i in range(0, len(text), size)],
    )
    assert output.reasoning == ("plan" if reasoning else "")
    assert output.content == "Hi "
    assert [call["name"] for call in output.tool_calls] == ["stub"]
    assert json.loads(output.tool_calls[0]["arguments"]) == {"x": "ok"}


@pytest.mark.parametrize("foreign", [False, True])
@pytest.mark.parametrize("size", [1, 7, 1024])
def test_missing_prompt_keeps_literal_dsml_arguments(foreign, size):
    value = "a<think>hello</think>b"
    text = ("<｜DSML｜function_calls>foo" if foreign else "") + CALLS.replace(
        "杭州", value
    )
    tokenizer, _ = tokenizer_for(text, False)
    parser = parser_for(tokenizer, {"thinking": False})
    request = _test_request(tools=DUMMY_TOOLS)
    output = _unprompted_stream(
        parser, request, [text[i : i + size] for i in range(0, len(text), size)]
    )
    assert not output.reasoning
    assert [call["name"] for call in output.tool_calls] == ["get_weather", "add"]
    assert json.loads(output.tool_calls[0]["arguments"])["city"] == value
    reasoning, _, calls = parser.parse(text, request, enable_auto_tools=True)
    assert not reasoning
    assert json.loads(calls[0].arguments)["city"] == value


@pytest.mark.parametrize("prompt", [None, [55, 51]])
@pytest.mark.parametrize(
    "chunks,expected",
    [
        (["<think>plan", "</think>\n\n", "Hi"], "\n\nHi"),
        (["<think>plan</think><", "b>hi</b>"], "<b>hi</b>"),
        (["<think>plan</think>Hi"], "Hi"),
        (
            [
                'Note: <｜DSML｜ invoke name="foo"> is syntax.\n',
                "<think>secret</think>Answer",
            ],
            'Note: <｜DSML｜ invoke name="foo"> is syntax.\nAnswer',
        ),
    ],
)
def test_reasoning_only_stream_keeps_parsing_through_final_flush(
    prompt, chunks, expected
):
    tok, _ = tokenizer_for("".join(chunks), False)
    parser_cls = ParserManager.get_parser(reasoning_parser_name="deepseek_v41")
    parser = parser_cls(tok, chat_template_kwargs={"thinking": prompt is not None})
    parser.set_prompt_token_ids(prompt)
    req = _test_request().model_copy(update={"include_reasoning": False})
    output = _unprompted_stream(parser, req, chunks)
    assert not output.reasoning
    assert output.content == expected


def test_missing_prompt_qwen_orphan_function():
    tok, _ = tokenizer_for("Hi", False)
    parser_cls = ParserManager.get_parser(
        tool_parser_name="qwen3_coder",
        reasoning_parser_name="qwen3",
        enable_auto_tools=True,
    )
    parser = parser_cls(tok, chat_template_kwargs={"enable_thinking": False})
    output = _unprompted_stream(
        parser,
        _test_request(tools=DUMMY_TOOLS),
        ["Hi <func", "tion=stub>\n<parameter=x>\n1\n</parameter>\n</function>"],
    )
    assert output.content == "Hi "
    assert [call["name"] for call in output.tool_calls] == ["stub"]
    assert json.loads(output.tool_calls[0]["arguments"]) == {"x": "1"}
