# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.utils.mistral import is_mistral_tokenizer

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
else:
    TokenizerLike = object


def extract_named_tool_call_streaming(
    *,
    delta_text: str,
    function_name: str,
    function_name_returned: bool,
    tool_call_idx: int | None,
    tool_call_id_type: str,
    tokenizer: "TokenizerLike",
    tool_call_array_index: int = 0,
) -> tuple[DeltaMessage | None, bool]:
    """Build a streaming tool-call delta for forced named tool choice."""
    if function_name_returned:
        delta_tool_call = DeltaToolCall(
            function=DeltaFunctionCall(arguments=delta_text),
            index=tool_call_array_index,
        )
    else:
        if is_mistral_tokenizer(tokenizer):
            # Import mistral_common only if we need it.
            from vllm.parser.mistral import MistralToolCall

            tool_call_id = MistralToolCall.generate_random_id()
        else:
            tool_call_id = make_tool_call_id(
                id_type=tool_call_id_type,
                func_name=function_name,
                idx=tool_call_idx,
            )
        delta_tool_call = DeltaToolCall(
            id=tool_call_id,
            type="function",
            function=DeltaFunctionCall(
                name=function_name,
                arguments=delta_text,
            ),
            index=tool_call_array_index,
        )
        function_name_returned = True
    return (
        DeltaMessage(tool_calls=[delta_tool_call]),
        function_name_returned,
    )


@dataclass(slots=True)
class _RequiredToolCallSpan:
    """Where one element of a `tool_choice="required"` array sits in the text.

    The model output for `tool_choice="required"` is a JSON array of
    `{"name": ..., "parameters": ...}` objects. `name` is only set once
    its string value is closed and decodes as JSON. `args_start`/`args_end` are the
    character offsets of the `parameters` value (`args_end` is `None`
    while the value is still being generated).

    Offsets are prefix-stable. args_started enables streaming once an
    object begins its first key or closes, or a non-object value completes.
    announced records that the name and id have been sent and cannot change.
    """

    name: str | None = None
    args_start: int | None = None
    args_end: int | None = None
    args_started: bool = False
    announced: bool = False


class _ScanExpect(Enum):
    KEY_OR_END = auto()
    KEY = auto()
    COLON = auto()
    VALUE_OR_END = auto()
    VALUE = auto()
    COMMA_OR_END = auto()


@dataclass(slots=True)
class _Container:
    close: str
    expect: _ScanExpect


class _Number(Enum):
    SIGN = auto()
    ZERO = auto()
    INTEGER = auto()
    POINT = auto()
    FRACTION = auto()
    EXPONENT = auto()
    EXPONENT_SIGN = auto()
    EXPONENT_DIGITS = auto()

    def advance(self, ch: str) -> "_Number":
        if "0" <= ch <= "9":
            if self is _Number.SIGN:
                return _Number.ZERO if ch == "0" else _Number.INTEGER
            if self is _Number.INTEGER:
                return self
            if self in (_Number.POINT, _Number.FRACTION):
                return _Number.FRACTION
            if self in (
                _Number.EXPONENT,
                _Number.EXPONENT_SIGN,
                _Number.EXPONENT_DIGITS,
            ):
                return _Number.EXPONENT_DIGITS
        if ch == "." and self in (_Number.ZERO, _Number.INTEGER):
            return _Number.POINT
        if ch in "eE" and self in (_Number.ZERO, _Number.INTEGER, _Number.FRACTION):
            return _Number.EXPONENT
        if ch in "+-" and self is _Number.EXPONENT:
            return _Number.EXPONENT_SIGN
        raise ValueError("Invalid JSON number")


_LITERAL_SUFFIXES = {word[0]: word[1:] for word in ("true", "false", "null")}


@dataclass(slots=True)
class RequiredToolCallScanner:
    """Read a required-tool array once, stopping at its end or invalid syntax.

    An emitted field cannot be retracted. The first name and parameters win
    even if the model repeats them in a later chunk. An unconstrained
    generation can become invalid after a valid prefix was emitted. Stop
    at the first error. The client may then have incomplete JSON arguments.
    """

    spans: list[_RequiredToolCallSpan] = field(default_factory=list)
    text: str = ""
    stack: list[_Container] = field(default_factory=list)
    key: str | None = None
    string_start: int | None = None
    number: _Number | None = None
    literal_suffix: str | None = None
    escaped: bool = False
    unicode_remaining: int = 0
    done: bool = False
    array_end: int | None = None

    def _finish_parameters(self, end: int) -> None:
        if len(self.stack) == 2 and self.key == "parameters":
            span = self.spans[-1]
            if span.args_end is None:
                span.args_end = end
                span.args_started = True

    def _finish_string(self, end: int) -> None:
        assert self.string_start is not None
        value = json.loads(self.text[self.string_start : end])
        # A decoded lone surrogate cannot be serialized in an API response.
        value.encode("utf-8")
        self.string_start = None
        frame = self.stack[-1]
        if frame.expect in (_ScanExpect.KEY, _ScanExpect.KEY_OR_END):
            frame.expect = _ScanExpect.COLON
            if len(self.stack) == 2:
                self.key = value
        elif len(self.stack) == 2 and self.key == "name":
            span = self.spans[-1]
            if span.name is None:
                if not value:
                    raise ValueError("Empty function name")
                span.name = value
        else:
            self._finish_parameters(end)

    def _consume(self, pos: int, ch: str) -> None:
        if self.string_start is not None:
            if self.unicode_remaining:
                if ch not in "0123456789abcdefABCDEF":
                    raise ValueError("Invalid JSON Unicode escape")
                self.unicode_remaining -= 1
            elif self.escaped:
                self.escaped = False
                if ch == "u":
                    self.unicode_remaining = 4
                elif ch not in '"\\/bfnrt':
                    raise ValueError("Invalid JSON escape")
            elif ch == "\\":
                self.escaped = True
            elif ch == '"':
                self._finish_string(pos + 1)
            elif ord(ch) < 32:
                raise ValueError("Unescaped JSON control character")
            return

        if self.number is not None or self.literal_suffix is not None:
            if ch not in ",]} \n\t\r":
                if self.number is not None:
                    self.number = self.number.advance(ch)
                elif self.literal_suffix and self.literal_suffix[0] == ch:
                    self.literal_suffix = self.literal_suffix[1:]
                else:
                    raise ValueError("Invalid JSON literal")
                return
            if self.literal_suffix or self.number in (
                _Number.SIGN,
                _Number.POINT,
                _Number.EXPONENT,
                _Number.EXPONENT_SIGN,
            ):
                raise ValueError("Incomplete JSON scalar")
            self.literal_suffix = None
            self.number = None
            self._finish_parameters(pos)

        if ch in " \n\t\r":
            return
        depth = len(self.stack)
        if not depth:
            if ch != "[":
                raise ValueError("Expected tool call array")
            self.stack.append(_Container("]", _ScanExpect.VALUE_OR_END))
            return

        frame = self.stack[-1]
        if (
            depth == 3
            and frame.close == "}"
            and self.key == "parameters"
            and ch in ('"', "}")
        ):
            self.spans[-1].args_started = True
        if ch == frame.close and frame.expect in (
            _ScanExpect.COMMA_OR_END,
            _ScanExpect.KEY_OR_END,
            _ScanExpect.VALUE_OR_END,
        ):
            self.stack.pop()
            if depth == 1:
                self.array_end = pos + 1
                self.done = True
            elif depth == 3:
                self._finish_parameters(pos + 1)
            return

        if frame.expect is _ScanExpect.COMMA_OR_END:
            if ch != ",":
                raise ValueError("Expected comma or closing delimiter")
            frame.expect = _ScanExpect.KEY if frame.close == "}" else _ScanExpect.VALUE
            return
        if frame.expect in (_ScanExpect.KEY_OR_END, _ScanExpect.KEY):
            if ch != '"':
                raise ValueError("Expected JSON key")
            self.string_start = pos
            return
        if frame.expect is _ScanExpect.COLON:
            if ch != ":":
                raise ValueError("Expected colon")
            frame.expect = _ScanExpect.VALUE
            return

        if depth == 1:
            if ch != "{":
                raise ValueError("Expected tool call object")
            self.spans.append(_RequiredToolCallSpan())
        elif depth == 2:
            span = self.spans[-1]
            if self.key == "parameters" and span.args_start is None:
                span.args_start = pos
            if self.key == "name" and span.name is None and ch != '"':
                raise ValueError("Expected string function name")
        frame.expect = _ScanExpect.COMMA_OR_END
        if ch == "{":
            self.stack.append(_Container("}", _ScanExpect.KEY_OR_END))
        elif ch == "[":
            self.stack.append(_Container("]", _ScanExpect.VALUE_OR_END))
        elif ch == '"':
            self.string_start = pos
        elif ch in _LITERAL_SUFFIXES:
            self.literal_suffix = _LITERAL_SUFFIXES[ch]
        elif ch == "-":
            self.number = _Number.SIGN
        elif "0" <= ch <= "9":
            self.number = _Number.SIGN.advance(ch)
        else:
            raise ValueError("Expected JSON value")

    def scan(self, delta_text: str) -> list[_RequiredToolCallSpan]:
        """Append and scan new text, retaining lexical state across deltas."""
        if self.done:
            return self.spans
        start = len(self.text)
        self.text += delta_text
        try:
            for pos in range(start, len(self.text)):
                self._consume(pos, self.text[pos])
                if self.done:
                    break
        except ValueError:
            self.done = True
            if self.spans and len(self.stack) >= 2:
                span = self.spans[-1]
                if not span.announced:
                    self.spans.pop()
                elif span.args_end is None:
                    # Keep the previous prefix. A value that closed before
                    # the error already has a safe end and can be flushed.
                    span.args_end = start
        return self.spans


def extract_required_tool_call_streaming(
    *,
    delta_text: str,
    scanner: RequiredToolCallScanner,
    tool_call_idx: int | None,
    tool_call_id_type: str,
) -> tuple[DeltaMessage | None, bool]:
    """Stream required tool calls from new text using a per-stream scanner.

    The first chunk of each call carries its id, name and available arguments;
    subsequent chunks carry only new argument text. A delta may start several
    calls. The scanner owns accumulated text and lexical state.
    """
    sent_len = len(scanner.text)
    spans = scanner.scan(delta_text)
    current_text = scanner.text

    tool_calls: list[DeltaToolCall] = []
    started = 0
    for index, span in enumerate(spans):
        if span.name is None or span.args_start is None:
            # Elements are generated in order: nothing later can be ready.
            break
        end = span.args_end if span.args_end is not None else len(current_text)
        # Wait past the opening brace so an invalid first key cannot
        # announce a tool merely because the brace arrived on its own.
        if not span.args_started:
            break
        if span.announced:
            # Already announced: send only the new argument text.
            sent_end = min(end, sent_len)
            new_arguments = current_text[sent_end:end]
            if new_arguments:
                tool_calls.append(
                    DeltaToolCall(
                        index=index,
                        function=DeltaFunctionCall(
                            # OpenAI API returns None instead of name every time
                            name=None,
                            arguments=new_arguments,
                        ),
                    )
                )
            continue

        idx = None if tool_call_idx is None else tool_call_idx + started
        span.announced = True
        started += 1
        tool_calls.append(
            DeltaToolCall(
                id=make_tool_call_id(
                    id_type=tool_call_id_type, func_name=span.name, idx=idx
                ),
                type="function",
                index=index,
                function=DeltaFunctionCall(
                    name=span.name,
                    arguments=current_text[span.args_start : end],
                ),
            )
        )

    function_name_returned = any(span.announced for span in spans)
    if not tool_calls:
        return None, function_name_returned
    return DeltaMessage(tool_calls=tool_calls), function_name_returned
