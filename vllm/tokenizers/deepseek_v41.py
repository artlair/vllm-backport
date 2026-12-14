# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import copy
import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend
from transformers.tokenization_utils_base import TruncationStrategy

from vllm.entrypoints.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
    parse_tool_call_arguments,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# As in deepseek-recipe, every added token in client text is plain text; images
# come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Message keys the encoder reads that no client may set.
_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")

# As in deepseek-recipe, the only special tokens that assistant content and
# reasoning content can contain are the grounding tokens; every other added
# token there is plain text.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    }
)


@dataclass(frozen=True, slots=True)
class _TextEscaper:
    """Wrap added-token spellings in per-call sentinels so they stay plain text."""

    pattern: re.Pattern[str] | None
    prefix: str

    @classmethod
    def for_nonce(cls, pattern: re.Pattern[str] | None, nonce: str) -> _TextEscaper:
        return cls(pattern=pattern, prefix=f"{_ESCAPE_OPEN}{nonce}:")

    def _wrap_match(self, match: re.Match[str]) -> str:
        return f"{self.prefix}{match.group(0)}{_ESCAPE_CLOSE}"

    def escape(self, text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"DeepSeek V4.1 expects text, got {type(text).__name__}")
        if self.pattern is None or text is None:
            return text
        return self.pattern.sub(self._wrap_match, text)

    def escape_deep(self, value: Any) -> Any:
        """Escape every key and string of a JSON-like value."""
        if isinstance(value, dict):
            return {self.escape_deep(k): self.escape_deep(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.escape_deep(v) for v in value]
        return self.escape(value) if isinstance(value, str) else value


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
    escaper: _TextEscaper,
    assistant_escaper: _TextEscaper,
) -> list[dict[str, Any]]:
    # vLLM additions to the reference: Responses API part types, image_pil,
    # tool_reference, and ValueError (400) instead of the reference's asserts.
    # A tool_reference renders as the tool name; `_add_updated_tool_schemas`
    # lists the referenced tools after the user turn.
    result: list[dict[str, Any]] = []
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            original_message["content"] = list(content)
        result.append(dict(copy.deepcopy(original_message)))
    image_idx = 0
    for message in result:
        for key in _ENCODER_KEYS:
            message.pop(key, None)
        image_indices: list[int] = []
        message["_image_indices"] = image_indices
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]

        # Assistant text keeps the grounding tokens, as in deepseek-recipe.
        text_escaper = assistant_escaper if role == "assistant" else escaper
        if "reasoning_content" in message:
            message["reasoning_content"] = text_escaper.escape(
                message["reasoning_content"]
            )
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            tool_references = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    if block.get("text") is not None:
                        parts.append(text_escaper.escape(block["text"]))
                elif part_type in (
                    "image_url",
                    "input_image",
                    "image_pil",
                    "image_embeds",
                ):
                    parts.append(IMAGE_PLACEHOLDER)
                    image_indices.append(image_idx)
                    image_idx += 1
                elif part_type == "tool_reference":
                    ref_name = block.get("name")
                    if ref_name is None:
                        continue
                    parts.append(escaper.escape(ref_name))
                    tool_references.append(ref_name)
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
            if tool_references:
                message["_tool_references"] = tool_references
        elif content is not None:
            message["content"] = text_escaper.escape(content)
        # Tool call names and arguments are plain text for every token.
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            function["name"] = escaper.escape(function.get("name"))
            # The same parsing as the encoder, so what it renders is escaped.
            function["arguments"] = escaper.escape_deep(
                parse_tool_call_arguments(function.get("arguments"))
            )

    return result


def _is_deferred(tool: dict[str, Any]) -> bool:
    return bool(
        tool.get("defer_loading") or tool.get("function", {}).get("defer_loading")
    )


def _tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    function = {
        k: v
        for k, v in tool["function"].items()
        if k != "defer_loading" and v is not None
    }
    return {"type": "function", "function": function}


def _add_updated_tool_schemas(
    conversation: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Like deepseek-recipe, follow each user turn whose tool results reference
    tools with a system turn listing those tools' schemas, in reference order."""
    tools_by_name = {tool["function"]["name"]: tool for tool in tools or []}
    result: list[dict[str, Any]] = []
    referenced: list[dict[str, Any]] = []
    for message, next_message in zip(conversation, [*conversation[1:], {}]):
        result.append(message)
        names = message.pop("_tool_references", [])
        # Without tools (e.g. tool_choice "none"), references stay unlisted.
        for name in names if tools else []:
            if name not in tools_by_name:
                raise ValueError(f"tool_reference {name!r} not found in tools")
            referenced.append(_tool_schema(tools_by_name[name]))
        if referenced and next_message.get("role") not in ("user", "tool"):
            result.append(
                {"role": "system", "content": "", "updated_tools": referenced}
            )
            referenced = []
    return result


def _prepare_conversation(
    messages: list[ChatCompletionMessageParam],
    tools: list[dict[str, Any]] | None,
    escaper: _TextEscaper,
    assistant_escaper: _TextEscaper,
) -> list[dict[str, Any]]:
    # The generic renderer's conversation has already flattened text
    # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
    conversation = _normalize_messages(messages, escaper, assistant_escaper)
    conversation = _add_updated_tool_schemas(conversation, tools)
    # As in deepseek-recipe, deferred tools load through tool search.
    listed = [_tool_schema(t) for t in tools or [] if not _is_deferred(t)]
    if tools and not listed:
        raise ValueError(
            "At least one tool must have defer_loading=false; "
            "all tools cannot be deferred."
        )
    if listed:
        system = next(
            (
                m
                for m in conversation
                if m["role"] == "system" and "updated_tools" not in m
            ),
            None,
        )
        if system is None:
            system = {"role": "system", "content": ""}
            conversation.insert(0, system)
        system["tools"] = listed
    # Tool definitions and the response format schema are plain text.
    for message in conversation:
        for key in ("tools", "updated_tools", "response_format"):
            if key in message:
                message[key] = escaper.escape_deep(message[key])
    return conversation


def _resolve_thinking_and_effort(kwargs: Mapping[str, Any]) -> tuple[bool, str | int]:
    thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
    if kwargs.get("thinking") is None and kwargs.get("enable_thinking") is None:
        thinking = True
    effort = kwargs.get("reasoning_effort")
    if effort == "none":
        thinking = False
        effort = None
    if effort is None:
        effort = "high"
    if not (
        (type(effort) is int and 1 <= effort <= 100)
        or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
    ):
        raise ValueError(
            "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
            "or an integer within [1, 100] in chat_template_kwargs"
        )
    return thinking, effort


def _build_trie_regex(node: dict[str, Any]) -> str:
    branches = [
        re.escape(char) + _build_trie_regex(child)
        for char, child in node.items()
        if char
    ]
    if not branches:
        return ""
    if "" in node:
        # Prefer a longer token before falling back to this prefix.
        return f"(?:{'|'.join(branches)})?"
    return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"


def _compile_added_tokens_pattern(tokens: list[str]) -> re.Pattern[str] | None:
    """Match the longest added token at each position using shared prefixes."""
    if not tokens:
        return None

    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # End of a token, even if the node has children.

    return re.compile(_build_trie_regex(trie))


def _build_plain_tokenizer(tokenizer: HfTokenizer) -> tokenizers.Tokenizer:
    """Build a copy of the backend without added tokens so escaped text encodes
    as ordinary text, as in deepseek-recipe."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None:
        raise RuntimeError(
            "DeepSeek V4.1 needs a tokenizers-backed tokenizer to encode "
            "reserved tokens in text as plain text"
        )
    spec = json.loads(backend.to_str())
    spec["added_tokens"] = []
    spec["truncation"] = None
    spec["padding"] = None
    return tokenizers.Tokenizer.from_str(json.dumps(spec))


def _unwrap_sentinel_match(match: re.Match[str]) -> str:
    return match.group(1)


def _tokenize_with_escaped_sentinels(
    prompt: str,
    sentinel_re: re.Pattern[str],
    added_tokens_re: re.Pattern[str],
    added_vocab: Mapping[str, int],
    plain_tokenizer: tokenizers.Tokenizer,
    *,
    truncation: bool,
    max_length: int | None,
    truncation_side: str,
) -> list[int]:
    """Encode prompt with escaped spans as plain text and unescaped added tokens
    as their special token IDs."""
    # Added tokens outside the sentinels (even split parts) are special;
    # the text between two of them is encoded whole, as in deepseek-recipe.
    regions: list[str] = []
    special_ids: list[int] = []
    run: list[str] = []
    for index, part in enumerate(sentinel_re.split(prompt)):
        if index % 2:
            run.append(part)
            continue
        pos = 0
        for match in added_tokens_re.finditer(part):
            run.append(part[pos : match.start()])
            regions.append("".join(run))
            run.clear()
            special_ids.append(added_vocab[match.group(0)])
            pos = match.end()
        run.append(part[pos:])
    regions.append("".join(run))

    encodings = plain_tokenizer.encode_batch_fast(regions, add_special_tokens=False)
    ids: list[int] = []
    for encoding, special_id in zip(encodings, special_ids):
        ids.extend(encoding.ids)
        ids.append(special_id)
    ids.extend(encodings[-1].ids)

    if truncation and max_length is not None:
        if truncation_side == "left":
            ids = ids[max(len(ids) - max_length, 0) :]
        else:
            ids = ids[:max_length]
    return ids


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()

    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore[name-defined]
        _plain_tokenizer: tokenizers.Tokenizer | None = None

        def _get_plain_tokenizer(self) -> tokenizers.Tokenizer:
            plain = self._plain_tokenizer
            if plain is None:
                plain = _build_plain_tokenizer(tokenizer)
                self._plain_tokenizer = plain
            return plain

        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            image_order: list[int] | None = None,
            **kwargs,
        ) -> str | list[int]:
            nonce = uuid.uuid4().hex
            escaper = _TextEscaper.for_nonce(added_tokens_re, nonce)
            assistant_escaper = _TextEscaper.for_nonce(assistant_tokens_re, nonce)
            conversation = _prepare_conversation(
                messages, tools, escaper, assistant_escaper
            )
            thinking, effort = _resolve_thinking_and_effort(kwargs)

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
                image_order=image_order,
                add_generation_prompt=kwargs.get("add_generation_prompt", True),
                continue_final_message=kwargs.get("continue_final_message", False),
            )
            sentinel_re = None
            if nonce in prompt:
                sentinel_re = re.compile(
                    f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL
                )
            if not kwargs.get("tokenize", True):
                if sentinel_re is None:
                    return prompt
                return sentinel_re.sub(_unwrap_sentinel_match, prompt)
            max_length = kwargs.get("max_length")
            truncation = kwargs.get("truncation", max_length is not None)
            if isinstance(truncation, str):
                strategy = TruncationStrategy(truncation)
                if strategy is TruncationStrategy.ONLY_SECOND:
                    raise ValueError("A chat prompt has no second sequence to truncate")
                truncation = strategy is not TruncationStrategy.DO_NOT_TRUNCATE
            elif truncation is not None and not isinstance(truncation, bool):
                raise ValueError("Invalid truncation strategy")
            if truncation and max_length is None:
                max_length = getattr(self, "model_max_length", None)
            if truncation and max_length is not None:
                if type(max_length) is not int or max_length < 0:
                    raise ValueError("max_length must be a nonnegative integer")
                if max_length == 0:
                    return []
                # HF uses an unbounded sentinel above the backend integer range.
                if max_length >= 2**63:
                    max_length = None
            if sentinel_re is None:
                tokenizer_kwargs = {}
                if truncation and max_length is not None:
                    tokenizer_kwargs = {"truncation": True, "max_length": max_length}
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)

            assert added_tokens_re is not None
            return _tokenize_with_escaped_sentinels(
                prompt,
                sentinel_re,
                added_tokens_re,
                added_vocab,
                self._get_plain_tokenizer(),
                truncation=bool(truncation),
                max_length=max_length,
                truncation_side=getattr(self, "truncation_side", "right"),
            )

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:  # type: ignore[override]
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
