# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker


def _input_batch(req_ids: list[str], structured: bool) -> InputBatch:
    num_reqs = len(req_ids)
    buffers = InputBuffers(num_reqs, num_reqs, torch.device("cuda"))
    batch = InputBatch.make_dummy(num_reqs, num_reqs, buffers)
    return replace(batch, req_ids=req_ids, has_structured_output_reqs=structured)


def _set_draft_toks(
    handler: DraftTokensHandler,
    req_ids: list[str],
    tokens: list[list[int]],
    structured: bool,
) -> None:
    batch = _input_batch(req_ids=req_ids, structured=structured)
    handler.set_draft_tokens(batch, torch.tensor(tokens, device="cuda"))


def _get_draft_toks(handler: DraftTokensHandler) -> dict[str, list[int]]:
    drafts = handler.get_draft_tokens()
    assert drafts is not None
    return dict(zip(drafts.req_ids, drafts.draft_token_ids, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_draft_tokens_follow_request_lifecycle() -> None:
    handler = DraftTokensHandler(torch.device("cuda"))

    # The worker samples two structured-output requests
    _set_draft_toks(
        handler,
        req_ids=["a", "b"],
        tokens=[[11, 12], [21, 22]],
        structured=True,
    )

    # "b" finishes before this result is handed back to the scheduler
    handler.discard("b")
    assert _get_draft_toks(handler) == {"a": [11, 12]}

    # "a" continues and "b" is re-added with a new draft row
    _set_draft_toks(
        handler,
        req_ids=["a", "b"],
        tokens=[[13, 14], [23, 24]],
        structured=True,
    )
    assert _get_draft_toks(handler) == {
        "a": [13, 14],
        "b": [23, 24],
    }

    # A batch without structured-output must not erase drafts from live requests
    _set_draft_toks(
        handler,
        req_ids=["plain"],
        tokens=[[31, 32]],
        structured=False,
    )
    assert _get_draft_toks(handler) == {"plain": [-1, -1]}
    assert _get_draft_toks(handler) == {}

    # Grammar validation only fetches the requests in the latest scheduler
    # output.
    deferred_output = SchedulerOutput.make_empty()
    deferred_output.has_structured_output_spec_decode = True
    deferred_output.scheduled_spec_decode_tokens = {"a": [-1, -1]}
    handler.begin_step(deferred_output)
    assert _get_draft_toks(handler) == {"a": [13, 14]}

    # Discarded requests must not reappear in later grammar fetches.
    handler.discard("a")
    deferred_output.scheduled_spec_decode_tokens["b"] = [-1, -1]
    handler.begin_step(deferred_output)
    assert _get_draft_toks(handler) == {"b": [23, 24]}
    handler.discard("b")
    handler.discard("plain")
    handler.begin_step(deferred_output)
    assert _get_draft_toks(handler) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_grammar_masks_follow_scheduled_positions_after_adaptive_trim():
    worker = StructuredOutputsWorker(vocab_size=33, mask_stride=3, num_bonus_tokens=1)
    batch = _input_batch(["a", "b"], structured=True)
    batch.num_draft_tokens_per_req = np.array([2, 1], dtype=np.int32)
    # Only the bonus logit survived for a. Its two unused mask rows must
    # neither hit b nor shift b's own masks.
    batch.cu_num_logits = torch.tensor([0, 1, 3], device="cuda", dtype=torch.int32)
    masks = np.zeros((5, 2), dtype=np.int32)
    masks[0, 1], masks[1, 0], masks[2, 0] = 1, 4, 8
    logits = torch.zeros((3, 33), device="cuda")
    worker.apply_grammar_bitmask(logits, batch, ["b", "a"], masks)
    assert torch.isfinite(logits).nonzero().tolist() == [[0, 3], [1, 32], [2, 2]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("words", [1, 3])
def test_grammar_width_follows_backend_across_interleaved_pp_steps(words):
    from collections import deque
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    handler = DraftTokensHandler(torch.device("cuda"))
    _set_draft_toks(handler, ["a"], [[5, 7]], structured=True)
    _set_draft_toks(handler, ["b"], [[11, 13]], structured=True)
    step = SchedulerOutput.make_empty()
    step.has_structured_output_spec_decode = True
    step.has_structured_output_requests = True
    step.num_scheduled_tokens = {"a": 3}
    step.total_num_scheduled_tokens = 3
    step.scheduled_spec_decode_tokens = {"a": [-1, -1]}
    handler.begin_step(step)

    # Exercise the engine's immediate sampling path with a delayed grammar
    # fetch, including the scheduler's actual draft replacement.
    core = object.__new__(EngineCore)
    core.batch_queue = deque()
    core.batch_queue_size = 7
    core.is_ec_consumer = True
    core.is_pooling_model = False
    core.log_error_detail = Mock(return_value=nullcontext())
    core.model_executor = Mock()
    core.model_executor.take_draft_token_ids.side_effect = handler.get_draft_tokens
    scheduler = object.__new__(Scheduler)
    core.scheduler = scheduler
    scheduler.should_schedule = Mock(return_value=True)
    scheduler.schedule = Mock(return_value=step)
    request = Mock(use_structured_output=True, is_prefill_chunk=False)
    request.is_finished.return_value = False
    scheduler.requests = {"a": request}
    manager = Mock()
    scheduler.structured_output_manager = manager
    manager.should_advance.return_value = False
    masks = np.zeros((3, words), dtype=np.int32)
    masks[:, 0] = [1 << 5, 1 << 7, 1]
    manager.grammar_bitmask.return_value = masks
    assert core.step_with_batch_queue() == (None, True)
    manager.grammar_bitmask.assert_called_once_with(
        scheduler.requests, ["a"], {"a": [5, 7]}
    )
    grammar = core.model_executor.sample_tokens.call_args.args[0]
    batch = _input_batch(["a"], structured=True)
    batch.num_draft_tokens_per_req = np.array([2], dtype=np.int32)
    batch.cu_num_logits = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    logits = torch.zeros((3, 33), device="cuda")
    worker = StructuredOutputsWorker(vocab_size=33, mask_stride=3, num_bonus_tokens=1)
    worker.apply_grammar_bitmask(
        logits, batch, grammar.structured_output_request_ids, grammar.grammar_bitmask
    )
    assert torch.isfinite(logits).nonzero().tolist() == [[0, 5], [1, 7], [2, 0]]
