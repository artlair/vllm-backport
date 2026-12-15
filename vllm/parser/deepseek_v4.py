# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 parser: `<think>`/`</think>`
reasoning plus DSML tool calls in a single state machine.

DeepSeek V4 output format::

    <think>
    ...reasoning...
    </think>
    <｜DSML｜tool_calls>
    <｜DSML｜invoke name="func_name">
    <｜DSML｜parameter name="location" string="true">杭州</｜DSML｜parameter>
    <｜DSML｜parameter name="count" string="false">5</｜DSML｜parameter>
    </｜DSML｜invoke>
    </｜DSML｜tool_calls>
"""

from __future__ import annotations

import contextlib
import functools
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import regex as re

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ArgValueExtender,
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.tool_parsers.utils import find_tool_properties

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool

_DSML = "｜DSML｜"

DSML_THINK_START = "<think>"
DSML_THINK_END = "</think>"
DSML_TOOL_START = f"<{_DSML}tool_calls>"
DSML_TOOL_END = f"</{_DSML}tool_calls>"
DSML_INVOKE_PREFIX = f'<{_DSML}invoke name="'
DSML_INVOKE_NAME_END = '">'
DSML_INVOKE_END = f"</{_DSML}invoke>"
DSML_PARAM_START = f"<{_DSML}parameter"
DSML_PARAM_CLOSE = f"</{_DSML}parameter>"
# DeepSeek V3.2-style wrapper, recognized only to reject it as foreign
DSML_FOREIGN_TOOL_START = f"<{_DSML}function_calls>"
DSML_FOREIGN_TOOL_END = f"</{_DSML}function_calls>"

# Spellings variants of ``DSML_TOOL_START`` observed in production.
DSML_TOOL_START_VARIANTS: tuple[str, ...] = (
    f"<{_DSML}toolcalls>",
    f"<{_DSML}tool>",
)


def _param_patterns(
    param_start_re: str, param_close_re: str
) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Complete and trailing-partial parameter regexes for one DSML dialect.

    The `string` attribute is optional: the model sometimes omits it, and
    dropping such a parameter hands the client a tool call with no arguments.
    The trailing-partial regex captures the open value up to the end of the
    text; `_match_open_param` holds back an unfinished next parameter tag
    so a streamed string value never includes it.
    """
    head = rf'{param_start_re}\s+name="([^"]+)"(?:\s+string="([^"]*)")?\s*>'
    return (
        re.compile(
            rf"{head}(.*?)(?:{param_close_re}|(?={param_start_re}\s+name=))",
            re.DOTALL,
        ),
        re.compile(rf"{head}(.*)\Z", re.DOTALL),
    )


@dataclass(frozen=True, slots=True)
class _DsmlParamDialect:
    """Parameter regexes and tag prefixes for one DSML dialect."""

    param_re: re.Pattern[str]
    partial_param_re: re.Pattern[str]
    param_start: str
    param_close: str

    @classmethod
    def from_tags(cls, param_start: str, param_close: str) -> _DsmlParamDialect:
        param_re, partial_param_re = _param_patterns(
            re.escape(param_start), re.escape(param_close)
        )
        return cls(
            param_re=param_re,
            partial_param_re=partial_param_re,
            param_start=param_start,
            param_close=param_close,
        )

    @classmethod
    def from_patterns(
        cls,
        param_start_re: str,
        param_close_re: str,
        *,
        param_start: str,
        param_close: str,
    ) -> _DsmlParamDialect:
        param_re, partial_param_re = _param_patterns(param_start_re, param_close_re)
        return cls(
            param_re=param_re,
            partial_param_re=partial_param_re,
            param_start=param_start,
            param_close=param_close,
        )


_V4_PARAM_DIALECT = _DsmlParamDialect.from_tags(DSML_PARAM_START, DSML_PARAM_CLOSE)


@dataclass(frozen=True, slots=True)
class _OpenParam:
    """Trailing open DSML parameter captured during streaming."""

    name: str
    is_str: str | None
    value: str
    held_back: bool


def _pending_tag(text: str, dialect: _DsmlParamDialect) -> str:
    """Keep a partial delimiter flushed by the lexer across a token-id match."""
    start = text.rfind("<", text.rfind(">") + 1)
    if start >= 0:
        fragment = text[start:]
        for tag in (dialect.param_start, dialect.param_close):
            if tag.startswith(fragment) or fragment.startswith(tag):
                return fragment
    return ""


def _match_open_param(
    raw_args: str, pos: int, dialect: _DsmlParamDialect
) -> _OpenParam | None:
    """Return the trailing open param, cutting any unfinished next parameter tag."""
    pm = dialect.partial_param_re.search(raw_args, pos)
    if pm is None:
        return None
    value = pm.group(3)
    pending = _pending_tag(value, dialect)
    if pending:
        return _OpenParam(
            pm.group(1), pm.group(2), value[: -len(pending)], held_back=True
        )
    return _OpenParam(pm.group(1), pm.group(2), value, held_back=False)


def _dsml_arg_converter(
    raw_args: str,
    partial: bool,
    *,
    dialect: _DsmlParamDialect = _V4_PARAM_DIALECT,
) -> str:
    params: dict[str, object] = {}

    last_end = 0
    # A missing ``string`` attribute is treated like ``string="false"``: try
    # JSON, fall back to the literal text.
    for m in dialect.param_re.finditer(raw_args):
        name, is_str, value = m.group(1), m.group(2), m.group(3)
        last_end = m.end()
        # Earlier values may already have reached the stream.
        if name in params:
            continue
        if is_str == "true":
            params[name] = value
        else:
            try:
                params[name] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                params[name] = value

    if partial:
        open_param = _match_open_param(raw_args, last_end, dialect)
        if open_param is not None and open_param.name not in params:
            if open_param.is_str == "true":
                params[open_param.name] = open_param.value
            else:
                with contextlib.suppress(ValueError, RecursionError):
                    decoded = json.loads(open_param.value)
                    # A later suffix can turn a quoted JSON string back into
                    # literal text, including its quotes. Wait for the tag.
                    if not isinstance(decoded, str):
                        params[open_param.name] = decoded

    return json.dumps(params, ensure_ascii=False)


_JSON_VALUE_START = frozenset('{["-0123456789tfnNI')


def _cannot_start_json(value: str) -> bool:
    stripped = value.lstrip(" \t\r\n")
    return bool(stripped) and stripped[0] not in _JSON_VALUE_START


@dataclass(slots=True)
class _DsmlValueExtender:
    """Incremental extender for a trailing open DSML parameter value."""

    dialect: _DsmlParamDialect
    streams: bool
    tail: str = ""

    def __call__(self, delta: str) -> str | None:
        text = self.tail + delta
        if self.dialect.param_start in text or self.dialect.param_close in text:
            return None
        self.tail = _pending_tag(text, self.dialect)
        if not self.streams:
            return ""
        confirmed = text[: -len(self.tail)] if self.tail else text
        return json.dumps(confirmed, ensure_ascii=False)[1:-1]


def _dsml_arg_value_extender(
    raw_args: str,
    *,
    dialect: _DsmlParamDialect = _V4_PARAM_DIALECT,
) -> ArgValueExtender | None:
    # ``arg_structural_chars`` skips every delta without ``>``, so a long
    # string value would wait for its closing tag. Extend the open trailing
    # value instead. A non-string value that cannot start JSON never parses,
    # so the converter already drops it until its tag closes: extend it with
    # no output rather than reconverting on every ``>``. The lexer can flush
    # a held partial tag as text, so keep a tail to catch a tag split across
    # deltas.
    names = set()
    last_end = 0
    for m in dialect.param_re.finditer(raw_args):
        names.add(m.group(1))
        last_end = m.end()
    open_param = _match_open_param(raw_args, last_end, dialect)
    if open_param is None:
        return None
    if open_param.name in names or open_param.held_back:
        return None
    streams = open_param.is_str == "true"
    if not streams and not _cannot_start_json(open_param.value):
        return None

    return _DsmlValueExtender(dialect=dialect, streams=streams)


def _unwrap_wrapper_args(
    args_json: str,
    tools: list[Tool] | None,
    func_name: str | None,
    *,
    partial: bool = False,
) -> str:
    if not tools or not func_name:
        return args_json
    try:
        args = json.loads(args_json)
    except (json.JSONDecodeError, ValueError):
        return args_json
    if not isinstance(args, dict):
        return args_json
    properties = find_tool_properties(tools, func_name)
    if not properties:
        return args_json
    allowed = set(properties.keys())
    for wrapper in ("arguments", "input"):
        if set(args.keys()) != {wrapper} or wrapper in allowed:
            continue
        # A lone wrapper can still become a JSON object or acquire a
        # sibling parameter. Neither representation is safe to emit yet.
        if partial:
            return ""
        inner = args[wrapper]
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except (ValueError, RecursionError):
                return args_json
        if isinstance(inner, dict) and set(inner.keys()).issubset(allowed):
            return json.dumps(inner, ensure_ascii=False)
    return args_json


@functools.cache
def deepseek_v4_config(thinking: bool = False) -> ParserEngineConfig:
    return ParserEngineConfig(
        name="deepseek_v4",
        initial_state=ParserState.REASONING if thinking else ParserState.CONTENT,
        terminals={
            "THINK_START": DSML_THINK_START,
            "THINK_END": DSML_THINK_END,
            "TOOL_START": (DSML_TOOL_START, *DSML_TOOL_START_VARIANTS),
            "TOOL_END": DSML_TOOL_END,
            "INVOKE_PREFIX": DSML_INVOKE_PREFIX,
            "INVOKE_NAME_END": DSML_INVOKE_NAME_END,
            "INVOKE_END": DSML_INVOKE_END,
            "PARAM_START": DSML_PARAM_START,
            "PARAM_CLOSE": DSML_PARAM_CLOSE,
            "FOREIGN_START": DSML_FOREIGN_TOOL_START,
            "FOREIGN_END": DSML_FOREIGN_TOOL_END,
        },
        token_id_terminals={
            "THINK_START": DSML_THINK_START,
            "THINK_END": DSML_THINK_END,
            "TOOL_START": DSML_TOOL_START,
            "TOOL_END": DSML_TOOL_END,
        },
        transitions={
            (ParserState.CONTENT, "THINK_START"): Transition(
                ParserState.REASONING,
                (EventType.REASONING_START,),
            ),
            # Absorb a bare </think> with no prior <think>
            (ParserState.CONTENT, "THINK_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
            # Absorb a duplicate <think> while already reasoning
            (ParserState.REASONING, "THINK_START"): Transition(
                ParserState.REASONING,
                (),
            ),
            (ParserState.REASONING, "THINK_END"): Transition(
                ParserState.CONTENT,
                (EventType.REASONING_END,),
            ),
            # Tool call beginning while still inside <think>
            (ParserState.REASONING, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (EventType.REASONING_END,),
            ),
            (ParserState.CONTENT, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
            # Orphan invoke: at long context the model may omit the
            # <｜DSML｜tool_calls> wrapper and emit the invoke directly.
            # The invoke marker has no dedicated special token, so hold
            # events and validate the parsed name before committing.
            # Only names the request declared are accepted.
            (ParserState.CONTENT, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
                validate_tool_name=True,
            ),
            # V3.2-style function_calls wrapper is foreign to V4: pass
            # it and its contents through as plain content
            (ParserState.CONTENT, "FOREIGN_START"): Transition(
                ParserState.FOREIGN_BLOCK,
                (EventType.TEXT_CHUNK,),
            ),
            (ParserState.FOREIGN_BLOCK, "FOREIGN_END"): Transition(
                ParserState.CONTENT,
                (EventType.TEXT_CHUNK,),
            ),
            # The native wrapper always wins over an unclosed foreign
            # block, so a stray foreign start cannot disable tool
            # parsing for the rest of the response.
            (ParserState.FOREIGN_BLOCK, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
            (ParserState.TOOL_PREAMBLE, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            (ParserState.TOOL_NAME, "INVOKE_NAME_END"): Transition(
                ParserState.TOOL_ARGS,
                (),
            ),
            (ParserState.TOOL_ARGS, "INVOKE_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
            # Parallel tool calls
            (ParserState.TOOL_BETWEEN, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            # A tool call ends the turn: stay in TOOL_BETWEEN so any text
            # after the block is dropped.
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
        },
        content_events={
            ParserState.CONTENT: EventType.TEXT_CHUNK,
            ParserState.REASONING: EventType.REASONING_CHUNK,
            ParserState.TOOL_NAME: EventType.TOOL_NAME,
            ParserState.TOOL_ARGS: EventType.ARG_VALUE_CHUNK,
            ParserState.FOREIGN_BLOCK: EventType.TEXT_CHUNK,
        },
        arg_converter=_dsml_arg_converter,
        arg_structural_chars=frozenset(">"),
        arg_value_extender=_dsml_arg_value_extender,
        strip_content_whitespace_with_tools=False,
        tool_args_json=False,
    )


class _DsmlParser(ParserEngine):
    def _fix_arg_types(
        self, args_json: str, func_name: str, *, partial: bool = False
    ) -> str:
        # Use the slot's function name even when parallel calls have identical
        # arguments and their schemas disagree about wrapper keys.
        unwrapped = _unwrap_wrapper_args(
            args_json, self._tools, func_name, partial=partial
        )
        return super()._fix_arg_types(unwrapped, func_name) if unwrapped else ""


class DeepSeekV4Parser(_DsmlParser):
    parser_config = staticmethod(deepseek_v4_config)

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.pop("chat_template_kwargs", None) or {}
        # Mirror the tokenizer's apply_chat_template default exactly: omitted
        # thinking/enable_thinking means thinking mode (the 0731 contract).
        # A parser default that disagrees with the template leaves the state
        # machine in CONTENT while the model is inside an open <think> block,
        # so reasoning streams out as content.
        if (
            chat_kwargs.get("thinking") is not None
            or chat_kwargs.get("enable_thinking") is not None
        ):
            thinking = bool(
                chat_kwargs.get("thinking") or chat_kwargs.get("enable_thinking")
            )
        else:
            thinking = True
        thinking = thinking and chat_kwargs.get("reasoning_effort") != "none"
        super().__init__(
            tokenizer,
            tools,
            parser_engine_config=self.parser_config(thinking=thinking),
            **kwargs,
        )
