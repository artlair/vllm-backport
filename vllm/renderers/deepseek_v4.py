# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator, Mapping
from typing import Any

from vllm.config import VllmConfig
from vllm.entrypoints.chat_utils import (
    ChatCompletionMessageParam,
    ChatTemplateContentFormat,
    ConversationMessage,
    _get_embeds_data,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams


def _materialize_content(messages: list[ChatCompletionMessageParam]) -> None:
    # Both chat parsing and the original-message encoder need these parts.
    for message in messages:
        content = message.get("content")
        if isinstance(content, Iterator):
            message["content"] = list(content)


class DeepseekV4Renderer(BaseRenderer[DeepseekV4Tokenizer]):
    _content_format: ChatTemplateContentFormat = "string"

    def __init__(
        self,
        config: VllmConfig,
        tokenizer: DeepseekV4Tokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(self, *args, **kwargs):
        return self.get_tokenizer().apply_chat_template(*args, **kwargs), None

    def _reorder_image_mapping(
        self,
        items: Mapping[str, Any] | None,
        image_order: list[int],
    ) -> dict[str, Any] | None:
        if items is None:
            return None
        if "image" not in items:
            return dict(items)
        updated = dict(items)
        if not image_order:
            del updated["image"]
            return updated
        images = updated["image"]
        if isinstance(images, dict):
            processor = self.get_mm_processor()
            parsed = processor.info.parse_mm_data({"image": images})
            updated["image"] = _get_embeds_data(
                "image",
                [dict(parsed["image"][i]) for i in image_order],
                processor,
            )
        elif image_order != list(range(len(images))):
            updated["image"] = [images[i] for i in image_order]
        return updated

    def _build_prompt(
        self,
        rendered: tuple[str | list[int], list[int] | None],
        mm_data: MultiModalDataDict | None,
        mm_uuids: MultiModalUUIDDict | None,
    ) -> DictPrompt:
        prompt_raw, image_order = rendered
        prompt = parse_dec_only_prompt(prompt_raw)
        if image_order is not None:
            image_uuids = (mm_uuids or {}).get("image")
            if (
                not image_order
                or image_uuids is None
                or image_order != list(range(len(image_uuids)))
            ):
                mm_data = self._reorder_image_mapping(mm_data, image_order)
                mm_uuids = self._reorder_image_mapping(mm_uuids, image_order)
        if mm_data:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        _materialize_content(messages)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format=self._content_format,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
            preserve_tool_arguments=self._content_format == "openai",
        )

        rendered = self._apply_chat_template(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        _materialize_content(messages)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format=self._content_format,
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
            preserve_tool_arguments=self._content_format == "openai",
        )

        rendered = await self._apply_chat_template_async(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        return conversation, self._build_prompt(rendered, mm_data, mm_uuids)


class DeepseekV41Renderer(DeepseekV4Renderer):
    _content_format = "openai"

    def _apply_chat_template(self, *args, **kwargs):
        image_order: list[int] = []
        kwargs["image_order"] = image_order
        # A caller's tokenize=False would return text that the engine tokenizes
        # again, making reserved tokens in client text special.
        kwargs["tokenize"] = True
        for key in ("padding", "truncation", "max_length", "tokenizer_kwargs"):
            kwargs.pop(key, None)
        prompt_raw = self.get_tokenizer().apply_chat_template(*args, **kwargs)
        return prompt_raw, image_order
