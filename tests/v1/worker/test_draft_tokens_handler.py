# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace

import pytest
import torch

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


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
    assert _get_draft_toks(handler) == {
        "a": [13, 14],
        "b": [23, 24],
        "plain": [-1, -1],
    }

    # Grammar validation only fetches the requests in the latest scheduler
    # output.
    deferred_output = SchedulerOutput.make_empty()
    deferred_output.has_structured_output_spec_decode = True
    deferred_output.scheduled_spec_decode_tokens = {"a": [-1, -1]}
    handler.begin_step(deferred_output)
    assert _get_draft_toks(handler) == {"a": [13, 14]}

    # Without structured-output spec decode, all retained drafts are fetched.
    handler.begin_step(SchedulerOutput.make_empty())

    # Requests finish independently, and the handler is empty once all are gone
    handler.discard("a")
    assert _get_draft_toks(handler) == {
        "b": [23, 24],
        "plain": [-1, -1],
    }
    handler.discard("b")
    handler.discard("plain")
    assert _get_draft_toks(handler) == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_grammar_masks_follow_scheduled_positions_after_adaptive_trim():
    import numpy as np

    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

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
