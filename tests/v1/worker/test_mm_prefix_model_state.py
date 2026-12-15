# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 multimodal attention on PP stages with and without an encoder."""

from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v4_1.nvidia.model_state import DeepseekV41ModelState
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, SlidingWindowMLASpec
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

WINDOW = 128
BLOCK_SIZE = 64
REQUIRES_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _state(first_rank, *, vision=True, model_clamp=False, device="cpu", **hf_kwargs):
    hf = DeepseekV41Config(
        text_config={"sliding_window": WINDOW},
        vision_config={"num_hidden_layers": int(vision)},
    )
    text = copy(hf)
    text.update(hf_kwargs)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf,
            hf_text_config=text,
            max_model_len=100_000,
            get_inputs_embeds_size=Mock(return_value=4),
            get_sliding_window=Mock(return_value=WINDOW),
            dtype=torch.bfloat16,
            enforce_eager=True,
            uses_mrope=False,
            enable_prompt_embeds=False,
            is_mm_prefix_lm=ModelArchConfigConvertorBase(hf, text).is_mm_prefix_lm(),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=1024),
        observability_config=None,
        speculative_config=None,
    )
    model = SimpleNamespace(
        token_lookback_depth=0, mm_prefix_clamp_sliding_window=model_clamp
    )
    cache = EncoderCache() if first_rank and vision else None
    return DeepseekV41ModelState(config, model, cache, torch.device(device))


def _add(state, index, req_id, *positions):
    features = [
        MultiModalFeatureSpec(None, "image", str(feature_idx), pos)
        for feature_idx, pos in enumerate(positions)
    ]
    if state.supports_mm_inputs:
        state.encoder_cache.add_request(req_id, features)
    state.add_request(index, SimpleNamespace(req_id=req_id, mm_features=features))


class _RangeBuilder:
    def build(self, common_prefix_len, common_attn_metadata):
        ranges = common_attn_metadata.mm_req_doc_ranges
        if ranges is not None:
            assert (
                sum(map(len, ranges.values())) <= common_attn_metadata.num_actual_tokens
            )
        return ranges


def _prepare(state, req_ids, query_len, *, context=0, builder=None, block_ids=None):
    device = state.device
    num_reqs = len(req_ids)
    num_tokens = num_reqs * query_len
    batch = InputBatch.make_dummy(
        num_reqs, num_tokens, InputBuffers(num_reqs, num_tokens, device)
    )
    batch.req_ids = req_ids
    batch.is_prefilling_np.fill(True)
    batch.seq_lens += context
    batch.seq_lens_cpu_upper_bound += context
    positions = torch.arange(num_tokens, device=device).view(1, num_tokens) + context
    if block_ids is not None:
        assert num_reqs == 1
        table = torch.tensor([block_ids], dtype=torch.int32, device=device)
        block_size = builder.block_size if builder is not None else BLOCK_SIZE
        slots = table[0, positions // block_size] * block_size + positions % block_size
    else:
        blocks = (context + query_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        table = torch.arange(num_reqs * blocks, dtype=torch.int32, device=device).view(
            num_reqs, blocks
        )
        slots = positions
    group = Mock(layer_names=["swa"])
    group.get_metadata_builder.return_value = (
        builder if builder is not None else _RangeBuilder()
    )
    metadata = state.prepare_attn(
        batch,
        CUDAGraphMode.NONE,
        (table,),
        slots,
        [[group]],
        SimpleNamespace(kv_cache_groups=[group]),
    )
    return metadata["swa"]


@pytest.mark.cpu_test
@pytest.mark.parametrize("first_rank", [True, False])
def test_mm_ranges_follow_request_across_batches_and_reuse(first_rank):
    state = _state(first_rank, mm_prefix_span_leading_pad_modulus=0)
    _add(state, 0, "images", PlaceholderRange(2, 274), PlaceholderRange(276, 274))
    _add(state, 1, "text")
    assert _prepare(state, ["text", "images"], 276) == {0: [], 1: [(2, 275)]}
    assert _prepare(state, ["images"], 274, context=276) == {0: [(276, 549)]}
    # A prefix-cache hit inside an image still needs the full span.
    assert _prepare(state, ["images"], 38, context=512) == {0: [(276, 549)]}

    state.remove_request("images")
    # Dummy batches may contain IDs without a live request.
    assert _prepare(state, ["images"], 7) == {0: []}
    _add(state, 0, "images", PlaceholderRange(2, 5))
    assert _prepare(state, ["images"], 7) == {0: [(2, 6)]}
    state.remove_request("images")
    _add(state, 0, "images")
    assert _prepare(state, ["images"], 7) == {0: []}


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("hf_kwargs", "expected"),
    [
        ({"mm_prefix_span_leading_pad_modulus": 2}, [(3, 7), (9, 13)]),
        ({"mm_prefix_span_leading_pad_modulus": None}, [(4, 6), (10, 12)]),
        ({"mm_prefix_span_leading_pad_modulus": 0}, [(4, 6), (10, 12)]),
    ],
)
def test_aligned_image_block_or_embed_mask(hf_kwargs, expected):
    state = _state(False, **hf_kwargs)
    mask = torch.tensor([False, False, True, True, True, False], device="cpu")
    _add(
        state,
        0,
        "images",
        PlaceholderRange(2, 6, is_embed=mask),
        PlaceholderRange(9, 5, is_embed=mask[1:]),
    )
    assert _prepare(state, ["images"], 14) == {0: expected}


@pytest.mark.cpu_test
@pytest.mark.parametrize("first_rank", [True, False])
@pytest.mark.parametrize("pad", [0, 1])
def test_v41_streaming_append_preserves_emitted_padding(first_rank, pad):
    state = _state(first_rank, mm_prefix_span_leading_pad_modulus=2)
    # Appending after three tokens flips the original alignment parity.
    mask = torch.tensor([False] * pad + [True] * 274, device="cpu")
    _add(state, 0, "stream", PlaceholderRange(6 - pad, 274 + pad, mask))
    assert _prepare(state, ["stream"], 277, context=3) == {0: [(6, 279)]}


@pytest.mark.cpu_test
def test_unclamped_window_filters_only_oversized_spans():
    state = _state(
        True, mm_prefix_clamp_sliding_window=False, mm_prefix_span_leading_pad_modulus=0
    )
    _add(state, 0, "images", PlaceholderRange(0, 128), PlaceholderRange(128, 129))
    assert _prepare(state, ["images"], 257) == {0: [(0, 127)]}


@pytest.mark.cpu_test
def test_model_level_clamp_retains_only_visual_ranges():
    state = _state(
        False,
        mm_prefix_clamp_sliding_window=False,
        model_clamp=True,
        mm_prefix_span_leading_pad_modulus=0,
    )
    features = [
        MultiModalFeatureSpec(
            None, modality, modality, PlaceholderRange(feature_idx * 129, 129)
        )
        for feature_idx, modality in enumerate(
            ("image", "audio", "video", "prompt_embeds")
        )
    ]
    state.add_request(0, SimpleNamespace(req_id="mixed", mm_features=features))
    assert _prepare(state, ["mixed"], 516) == {0: [(0, 128), (258, 386)]}


@pytest.mark.cpu_test
def test_text_only_model_has_no_mm_ranges():
    state = _state(False, vision=False)
    _add(state, 0, "text")
    assert _prepare(state, ["text"], 7) is None


def _swa_builder(state, block_size=BLOCK_SIZE):
    spec = SlidingWindowMLASpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        sliding_window=WINDOW,
        cache_dtype_str="auto",
        model_version="deepseek_v4",
    )
    return DeepseekSparseSWAMetadataBuilder(
        spec, ["swa"], state.vllm_config, state.device
    )


@REQUIRES_CUDA
@pytest.mark.parametrize("start, retention", [(277, 0), (239, None)])
def test_v41_replayed_image_has_all_swa_slots(start, retention):
    """A hit at 512 would leave 39 image queries, or one decode query."""
    full_block_size = 64
    swa_block_size = 32
    init_none_hash(sha256)
    state = _state(False, device="cuda")
    builder = _swa_builder(state, block_size=swa_block_size)
    config = make_kv_cache_config(block_size=full_block_size, num_blocks=128)
    config.disable_chunked_mm_input = True
    config.kv_cache_groups.append(KVCacheGroupSpec(["swa"], builder.kv_cache_spec))
    manager = make_kv_cache_manager(
        config,
        max_model_len=2048,
        hash_block_size=swa_block_size,
        retention_interval=retention,
    )
    position = PlaceholderRange(start, 274)
    tokens = list(range(start + position.length))
    seed = make_request("seed", tokens, swa_block_size, sha256, [position])
    assert manager.allocate_slots(seed, len(tokens)) is not None
    manager.free(seed)

    replay = make_request("replay", tokens, swa_block_size, sha256, [position])
    blocks, hit, boundary = manager.get_computed_blocks(replay)
    assert hit == start // full_block_size * full_block_size
    assert boundary == 0
    query_len = len(tokens) - hit
    assert manager.allocate_slots(replay, query_len, hit, blocks) is not None
    _, pages = manager.get_block_ids(replay.request_id)
    _add(state, 0, replay.request_id, position)
    md = _prepare(
        state,
        [replay.request_id],
        query_len,
        context=hit,
        builder=builder,
        block_ids=pages,
    )
    assert md.num_decode_tokens == 0
    first_key = start - WINDOW + 1
    assert len(tokens) - md.prefill_gather_lens.item() <= first_key
    slots = [
        pages[p // swa_block_size] * swa_block_size + p % swa_block_size
        for p in range(first_key, len(tokens))
    ]
    assert min(slots) >= swa_block_size  # The null block occupies slots 0..31.
    for row, expected in [(start - hit, slots), (-1, slots[-position.length :])]:
        assert md.prefill_swa_lens[row].item() == len(expected)
        assert md.prefill_swa_indices[row, 0, : len(expected)].tolist() == expected


@REQUIRES_CUDA
@pytest.mark.parametrize("first_rank", [True, False])
@pytest.mark.parametrize("length", [5, 274])
@pytest.mark.parametrize("hf_kwargs", [{}, {"mm_prefix_span_leading_pad_modulus": 0}])
def test_v41_sparse_swa_sees_entire_image_on_each_pp_stage(
    first_rank, length, hf_kwargs
):
    state = _state(first_rank, device="cuda", **hf_kwargs)
    builder = _swa_builder(state)
    modulus = getattr(
        state.model_config.hf_text_config, "mm_prefix_span_leading_pad_modulus", 0
    )
    start = 3 if modulus else 2
    second_offset = start + length
    pad = int(bool(modulus) and second_offset % 2 == 0)
    _add(
        state,
        0,
        "images",
        PlaceholderRange(2, second_offset - 2),
        PlaceholderRange(second_offset, length + pad),
    )
    first = _prepare(state, ["images"], second_offset, builder=builder)
    assert first.prefill_swa_lens[:start].tolist() == list(range(1, start + 1))
    assert first.prefill_swa_lens[start].item() == second_offset
    second = _prepare(
        state, ["images"], length + pad, context=second_offset, builder=builder
    )
    assert (
        second.prefill_swa_lens[pad].item()
        == min(WINDOW, second_offset + pad + 1) + length - 1
    )


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_test),
        pytest.param("cuda", marks=REQUIRES_CUDA),
    ],
)
@pytest.mark.parametrize("first_rank", [True, False])
def test_swa_span_buffer_only_receives_scheduled_images(first_rank, device):
    state = _state(first_rank, device=device, mm_prefix_span_leading_pad_modulus=2)
    # 1050 images exceed the 1024-token step budget. Each request schedules
    # just one image with a leading pad at position zero.
    req_ids = ["a", "b", "c"]
    positions = [PlaceholderRange(0, 275)]
    positions.extend(
        PlaceholderRange(1 + image_idx * 274, 274) for image_idx in range(1, 350)
    )
    for req_idx, req_id in enumerate(req_ids):
        _add(state, req_idx, req_id, *positions)
    if device == "cpu":
        assert _prepare(state, req_ids, 275) == {
            req_idx: [(1, 274)] for req_idx in range(3)
        }
        return
    metadata = _prepare(state, req_ids, 275, builder=_swa_builder(state))
    assert metadata.prefill_swa_lens.view(3, 275)[:, :2].tolist() == [[1, 275]] * 3
