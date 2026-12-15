# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification on the DeepSeek-V4.1 Ampere sparse attention path.

Adaptive verification trims verification drafts on the device, so a captured
FULL decode graph can be replayed with fewer live rows, a different per-request
split, a different request order and zero-draft requests. That is only safe if
the attention metadata comes from the device query start locations and every
persistent buffer is either rewritten for the padded tail or provably unread.

These tests pin the two claims the Ampere builders now make:

* the SM8x sparse-MLA, compressed-slot, SWA and indexer decode metadata is
  identical whether or not the CPU copy of the query lengths is stale, and the
  indexer takes the flattened per-token route for any ``next_n``;
* a captured sparse decode replayed at a padded bucket with a changed live split
  matches an independent per-token reference, and padded rows stay inert.
"""

import math
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.kernels.attention.test_rocm_triton_attn_dsv4 import (
    HEAD_DIM,
    NOPE_HEAD_DIM,
    _read_fp8_ds_mla_cache_rows,
)
from tests.v1.attention.utils import create_vllm_config
from vllm.config import set_current_vllm_config
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.model_executor.layers import sparse_attn_indexer as indexer
from vllm.models.deepseek_v4_1.amd import rocm
from vllm.models.deepseek_v4_1.amd.rocm import (
    DeepseekV4ROCMAiterMLASparseBackend,
    DeepseekV4ROCMAiterSparseSWAMetadataBuilder,
    DeepseekV41ROCMAiterMLAAttention,
    DeepseekV41ROCMAiterSparseSWABackend,
    _combine_topk_swa_indices_torch,
    combine_topk_swa_indices,
    compute_global_topk_ragged_indices_and_indptr,
)
from vllm.models.deepseek_v4_1.ampere.ampere_sparse import (
    DeepseekV41AmpereMLAAttention,
    DeepseekV41AmpereMLASparseBackend,
    DeepseekV41AmpereMLASparseMetadataBuilder,
    DeepseekV41AmpereSparseSWABackend,
    DeepseekV41AmpereSparseSWAMetadataBuilder,
)
from vllm.models.deepseek_v4_1.common.ops.cache_utils import (
    quantize_and_insert_k_cache,
)
from vllm.models.deepseek_v4_1.sparse_mla import DeepseekV4SparseMLAMetadataBuilder
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils import torch_utils
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV41IndexerBackend,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_sparse_attn_decode
from vllm.v1.kv_cache_interface import (
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    get_kv_quant_mode,
)
from vllm.v1.worker import workspace
from vllm.v1.worker.block_table import get_block_table_width
from vllm.v1.worker.gpu.attn_utils import (
    get_attn_cg_support,
    get_query_lens_mismatch_unsupported_backend,
)
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    maybe_create_adaptive_verification_manager,
)
from vllm.v1.worker.utils import AttentionGroup

NUM_SPECULATIVE_TOKENS = 4
DECODE_QUERY_LEN = 1 + NUM_SPECULATIVE_TOKENS
WINDOW = 128
SWA_BLOCK_SIZE = 32
COMPRESSED_BLOCK_SIZE = 128
ROPE_HEAD_DIM = HEAD_DIM - NOPE_HEAD_DIM
HEAD_SIZE = HEAD_DIM
NUM_HEADS = 16
TOPK = 32
# Positions of the synthetic indexer top-k entries, one per row of the buffer.
TOPK_POSITIONS = list(range(0, 8 * TOPK, 8))
# Every request owns this many slots in each cache, so a slot id encodes
# (request, position) and the reference can be written by hand.
SLOTS_PER_REQUEST = 256
MAX_SEQ_LEN = SLOTS_PER_REQUEST

GPU = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Ampere sparse path needs CUDA"
)


@pytest.fixture(autouse=True)
def _no_breakable_cudagraph(monkeypatch):
    """Keep this module from changing the process-wide cudagraph defaults.

    Building a VllmConfig for a DSv4.1 architecture sets
    VLLM_USE_BREAKABLE_CUDAGRAPH in os.environ, which would silently change how
    unrelated tests in the same process capture graphs.
    """
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")


def _spec_config(adaptive: bool, num_speculative_tokens: int = NUM_SPECULATIVE_TOKENS):
    return SimpleNamespace(
        method="dspark",
        num_speculative_tokens=num_speculative_tokens,
        parallel_drafting=True,
        enable_adaptive_verification=adaptive,
        use_dspark=lambda: True,
    )


def _lane_config(*, adaptive: bool, max_num_seqs: int = 16):
    config = create_vllm_config(
        model_name="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        max_model_len=4096,
        block_size=COMPRESSED_BLOCK_SIZE,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=256,
    )
    config.speculative_config = _spec_config(adaptive)
    return config


def _compressed_spec(compress_ratio: int) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=COMPRESSED_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=torch.uint8,
        tokens_per_state=compress_ratio,
    )


def _swa_spec() -> SlidingWindowMLASpec:
    return SlidingWindowMLASpec(
        block_size=SWA_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE,
        dtype=torch.uint8,
        sliding_window=WINDOW,
        cache_dtype_str="fp8_ds_mla",
        state_content_bytes=584,
        alignment=576,
        model_version="deepseek_v4",
        kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"),
    )


def _request_blocks(num_reqs: int, block_size: int) -> torch.Tensor:
    """Block table giving request ``r`` the slot range [r*SLOTS_PER_REQUEST, ...)."""
    per_req = -(-SLOTS_PER_REQUEST // block_size)
    table = torch.empty((num_reqs, per_req), dtype=torch.int32)
    for r in range(num_reqs):
        base = r * per_req
        table[r] = torch.arange(base, base + per_req, dtype=torch.int32)
    return table


def _slot(request: int, position: int) -> int:
    return request * SLOTS_PER_REQUEST + position


def _common_metadata(
    query_lens: list[int],
    seq_lens: list[int],
    cpu_query_lens: list[int],
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    causal: bool = True,
    max_query_len: int | None = None,
) -> CommonAttentionMetadata:
    device = block_table.device
    query_start_loc = torch.zeros(len(query_lens) + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.tensor(
        query_lens, dtype=torch.int32, device=device
    ).cumsum(0)
    cpu_query_start_loc = torch.zeros(
        len(cpu_query_lens) + 1, dtype=torch.int32, device="cpu"
    )
    cpu_query_start_loc[1:] = torch.tensor(
        cpu_query_lens, dtype=torch.int32, device="cpu"
    ).cumsum(0)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=cpu_query_start_loc,
        seq_lens=seq_lens_t,
        seq_lens_cpu_upper_bound=seq_lens_t.cpu(),
        _seq_lens_cpu=seq_lens_t.cpu(),
        num_reqs=len(query_lens),
        num_actual_tokens=sum(query_lens),
        max_query_len=max_query_len or DECODE_QUERY_LEN,
        max_seq_len=int(seq_lens_t.max()),
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
        causal=causal,
    )


@pytest.mark.parametrize(
    "adaptive,expected",
    [(True, AttentionCGSupport.ALWAYS), (False, AttentionCGSupport.UNIFORM_BATCH)],
)
def test_ampere_builders_report_always_only_for_adaptive_runs(adaptive, expected):
    """Varlen decode is only proven for the device-trimmed batch.

    With adaptive verification off a trimmed batch cannot occur, so the Ampere
    builders keep the shared UNIFORM_BATCH contract instead of newly accepting
    varlen replay.
    """
    config = SimpleNamespace(speculative_config=_spec_config(adaptive))
    for builder_cls in (
        DeepseekV41AmpereMLASparseMetadataBuilder,
        DeepseekV41AmpereSparseSWAMetadataBuilder,
    ):
        assert builder_cls.get_cudagraph_support(config, None) is expected

    # Every other user of the shared builders keeps its contract.
    for builder_cls in (
        DeepseekV4SparseMLAMetadataBuilder,
        DeepseekV4ROCMAiterSparseSWAMetadataBuilder,
    ):
        assert (
            builder_cls.get_cudagraph_support(config, None)
            is AttentionCGSupport.UNIFORM_BATCH
        )


def test_ampere_attention_binds_ampere_scoped_builders():
    """The SWA cache reads ``swa_backend_cls``, so the layer must rebind it."""
    assert DeepseekV41AmpereMLAAttention.backend_cls is (
        DeepseekV41AmpereMLASparseBackend
    )
    assert DeepseekV41AmpereMLAAttention.swa_backend_cls is (
        DeepseekV41AmpereSparseSWABackend
    )
    assert DeepseekV41AmpereMLASparseBackend.get_builder_cls() is (
        DeepseekV41AmpereMLASparseMetadataBuilder
    )
    assert DeepseekV41AmpereSparseSWABackend.get_builder_cls() is (
        DeepseekV41AmpereSparseSWAMetadataBuilder
    )

    # The ROCm layer and the shared backends stay on the shared builders.
    assert DeepseekV41ROCMAiterMLAAttention.backend_cls is (
        DeepseekV4ROCMAiterMLASparseBackend
    )
    assert DeepseekV41ROCMAiterMLAAttention.swa_backend_cls is (
        DeepseekV41ROCMAiterSparseSWABackend
    )
    assert DeepseekV4ROCMAiterMLASparseBackend.get_builder_cls() is (
        DeepseekV4SparseMLAMetadataBuilder
    )
    assert DeepseekV41ROCMAiterSparseSWABackend.get_builder_cls() is (
        DeepseekV4ROCMAiterSparseSWAMetadataBuilder
    )

    assert DeepseekV41AmpereMLASparseBackend.supports_compute_capability(
        DeviceCapability(8, 6)
    )
    assert not DeepseekV41AmpereMLASparseBackend.supports_compute_capability(
        DeviceCapability(9, 0)
    )


@GPU
def test_adaptive_gate_accepts_the_ampere_group_shape():
    """The boot gate must pass for the Ampere target groups and fail on ROCm ones.

    ``maybe_create_adaptive_verification_manager`` rejects a backend whose decode
    plan reads the CPU query lengths and any target builder that is not ALWAYS.
    This is the exact set of groups a DSv4.1 Ampere target presents.
    """
    device = torch.device("cuda")
    config = _lane_config(adaptive=True)
    max_num_seqs = config.scheduler_config.max_num_seqs
    max_model_len = config.model_config.max_model_len
    swa_spec = _swa_spec()
    specs = [_compressed_spec(1), _compressed_spec(2)]

    def groups(mla_backend, swa_backend):
        result = []
        for ratio, spec in zip((1, 2), specs):
            group = AttentionGroup(mla_backend, [f"compressed.{ratio}"], spec, 0)
            group.metadata_builders = [
                mla_backend.get_builder_cls()(spec, group.layer_names, config, device)
            ]
            result.append([group])
        swa_group = AttentionGroup(swa_backend, ["swa"], swa_spec, 0)
        swa_group.metadata_builders = [
            swa_backend.get_builder_cls()(swa_spec, ["swa"], config, device)
        ]
        result.append([swa_group])
        indexer_spec = specs[0]
        width = get_block_table_width(
            indexer_spec.max_num_blocks_per_req(config, max_model_len),
            indexer_spec.block_size,
        )
        indexer_group = AttentionGroup(
            DeepseekV41IndexerBackend, ["indexer"], indexer_spec, 0
        )
        indexer_group.metadata_builders = [
            DeepseekV32IndexerMetadataBuilder(
                indexer_spec,
                ["indexer"],
                config,
                device,
                block_table_width=width,
            )
        ]
        result.append([indexer_group])
        return result

    ampere = groups(
        DeepseekV41AmpereMLASparseBackend, DeepseekV41AmpereSparseSWABackend
    )
    assert get_query_lens_mismatch_unsupported_backend(ampere) is None
    assert (
        get_attn_cg_support(ampere, config).min_cg_support == AttentionCGSupport.ALWAYS
    )

    req_states = SimpleNamespace(
        num_speculative_steps=NUM_SPECULATIVE_TOKENS,
        device=device,
        max_num_reqs=max_num_seqs,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
    )
    manager = maybe_create_adaptive_verification_manager(
        enable_adaptive_verification=True,
        attn_groups=ampere,
        attn_cg_support=get_attn_cg_support(ampere, config),
        req_states=req_states,
        query_start_loc=torch.zeros(max_num_seqs + 1, dtype=torch.int32, device=device),
        num_bonus_tokens=1,
        max_total_logits=1024,
        vllm_config=config,
    )
    assert manager is not None

    # The shared ROCm backends are untouched, so the same set still fails on the
    # builder that never declared varlen decode.
    rocm = groups(
        DeepseekV4ROCMAiterMLASparseBackend, DeepseekV41ROCMAiterSparseSWABackend
    )
    with pytest.raises(ValueError, match="UNIFORM_BATCH"):
        maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=True,
            attn_groups=rocm,
            attn_cg_support=get_attn_cg_support(rocm, config),
            req_states=req_states,
            query_start_loc=torch.zeros(
                max_num_seqs + 1, dtype=torch.int32, device=device
            ),
            num_bonus_tokens=1,
            max_total_logits=1024,
            vllm_config=config,
        )


@GPU
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("compress_ratio", [1, 2])
def test_sparse_metadata_is_independent_of_the_cpu_query_lens(compress_ratio, causal):
    """Sparse-MLA, compressed-slot and SWA metadata follow the device split.

    Under adaptive verification the CPU query lengths are only exact in total:
    the draft budget is redistributed evenly on the CPU while the device admits
    it best-first. Every per-row decode bound has to come from the device query
    start locations. Causal covers the target layers; non-causal covers the
    DSpark draft block, which shares the same SWA builder.
    """
    device = torch.device("cuda")
    # 10 live tokens in a 16-row bucket. The CPU copy keeps the exact total but
    # a different per-request split, which is all adaptive verification leaves.
    query_lens = [3, 2, 4, 1]
    cpu_query_lens = [4, 1, 3, 2]
    seq_lens = [131, 96, 200, 129]
    live = sum(query_lens)
    num_reqs = len(query_lens)
    assert sum(cpu_query_lens) == live

    config = _lane_config(adaptive=True)
    swa_block_table = _request_blocks(num_reqs, SWA_BLOCK_SIZE).to(device)
    compressed_block_table = _request_blocks(num_reqs, COMPRESSED_BLOCK_SIZE).to(device)
    slot_mapping = torch.cat(
        [
            torch.arange(live, dtype=torch.int64, device=device),
            torch.full((6,), -1, dtype=torch.int64, device=device),
        ]
    )

    def build(cpu_lens: list[int]):
        swa_builder = DeepseekV41AmpereSparseSWAMetadataBuilder(
            _swa_spec(), ["swa"], config, device
        )
        mla_builder = DeepseekV41AmpereMLASparseMetadataBuilder(
            _compressed_spec(compress_ratio), ["compressed"], config, device
        )
        mla_meta = mla_builder.build(
            0,
            _common_metadata(
                query_lens,
                seq_lens,
                cpu_lens,
                compressed_block_table,
                slot_mapping,
            ),
        )
        return (
            swa_builder.build(
                0,
                _common_metadata(
                    query_lens,
                    seq_lens,
                    cpu_lens,
                    swa_block_table,
                    slot_mapping,
                    causal,
                ),
            ),
            mla_meta,
            mla_builder,
        )

    stale_swa, stale_mla, mla_builder = build(cpu_query_lens)
    truth_swa, truth_mla, _ = build(query_lens)

    expected_req = torch.repeat_interleave(
        torch.arange(num_reqs, device=device), torch.tensor(query_lens, device=device)
    )
    assert stale_swa.num_decodes == num_reqs
    assert stale_swa.num_decode_tokens == live
    torch.testing.assert_close(
        stale_swa.token_to_req_indices[:live], expected_req.int(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        stale_swa.is_valid_token[:live],
        torch.ones(live, dtype=torch.bool, device=device),
    )
    assert not stale_swa.is_valid_token[live:].any()

    for field in ("decode_swa_lens", "decode_swa_indices"):
        stale = getattr(stale_swa, field)
        truth = getattr(truth_swa, field)
        assert stale is not None and truth is not None
        torch.testing.assert_close(stale, truth, rtol=0, atol=0)

    # The ragged pair lives in persistent (uninitialized) graph buffers that are
    # only written for the live rows, so compare exactly what this step wrote.
    stale_ragged = stale_swa.decode_swa_ragged_indices
    truth_ragged = truth_swa.decode_swa_ragged_indices
    stale_indptr = stale_swa.decode_swa_ragged_indptr
    truth_indptr = truth_swa.decode_swa_ragged_indptr
    assert stale_ragged is not None and stale_indptr is not None
    assert truth_ragged is not None and truth_indptr is not None
    torch.testing.assert_close(
        stale_indptr[: live + 1], truth_indptr[: live + 1], rtol=0, atol=0
    )
    nnz = int(stale_indptr[live])
    torch.testing.assert_close(stale_ragged[:nnz], truth_ragged[:nnz], rtol=0, atol=0)

    torch.testing.assert_close(
        stale_mla.slot_mapping, truth_mla.slot_mapping, rtol=0, atol=0
    )
    torch.testing.assert_close(
        stale_mla.req_id_per_token[:live], expected_req.int(), rtol=0, atol=0
    )

    # Every row's window length follows its own device position, and the
    # graph-padding tail is cleared so a replayed bucket cannot read a previous
    # step's bounds. The DSpark draft block anchors one window per request and
    # widens it by the whole query block.
    if causal:
        expected_lens = [
            min(seq_len - qlen + j + 1, WINDOW)
            for seq_len, qlen in zip(seq_lens, query_lens)
            for j in range(qlen)
        ]
    else:
        expected_lens = [
            min(seq_len - qlen, WINDOW) + qlen
            for seq_len, qlen in zip(seq_lens, query_lens)
            for _ in range(qlen)
        ]
    assert stale_swa.decode_swa_lens[:live].tolist() == expected_lens
    assert not stale_swa.decode_swa_lens[live:].any()
    ragged_lens = stale_indptr[1 : live + 1] - stale_indptr[:live]
    assert ragged_lens.tolist() == expected_lens

    if compress_ratio > 1:
        compressed = stale_mla.slot_mapping
        assert compressed.numel() == live
        # One stored state per completed ratio group, and each lands in the
        # request's own slot range.
        expected_valid = sum(
            seq_len // compress_ratio - (seq_len - qlen) // compress_ratio
            for seq_len, qlen in zip(seq_lens, query_lens)
        )
        stored = compressed[compressed >= 0]
        assert stored.numel() == expected_valid
        stored_rows = torch.nonzero(compressed >= 0).flatten()
        owner = expected_req[stored_rows.long()]
        assert torch.equal(stored // (SLOTS_PER_REQUEST // compress_ratio), owner)
        # The persistent graph buffer is refilled with -1, so rows outside this
        # step's token range cannot keep a stale slot.
        assert not mla_builder.compressed_slot_mapping_buffer[live:].ge(0).any()


@GPU
def test_mixed_batch_keeps_the_decode_prefill_boundary():
    """Only the CPU decode split is stale; the boundary and prefill rows are exact.

    The CPU copy redistributes the draft budget across decode requests but keeps
    the batch total, and prefill rows are scheduled exactly. So the number of
    decode tokens (a cumsum at the decode/prefill boundary) and the prefill query
    lengths still describe the device batch, which is what lets the eager CPU
    slicing around a captured decode region stay correct.
    """
    device = torch.device("cuda")
    # Two decode requests plus a chunked prefill long enough to stay clear of the
    # 6..9 band where the SWA builder (threshold 9) and the indexer (threshold 5)
    # disagree about what is a decode.
    query_lens = [3, 1, 12]
    cpu_query_lens = [1, 3, 12]
    seq_lens = [131, 96, 200]
    live = sum(query_lens)
    num_decodes = 2
    assert sum(cpu_query_lens) == live

    config = _lane_config(adaptive=True)
    swa_block_table = _request_blocks(len(query_lens), SWA_BLOCK_SIZE).to(device)
    width = get_block_table_width(
        _compressed_spec(1).max_num_blocks_per_req(
            config, config.model_config.max_model_len
        ),
        COMPRESSED_BLOCK_SIZE,
    )
    compressed_block_table = _request_blocks(len(query_lens), COMPRESSED_BLOCK_SIZE).to(
        device
    )
    compressed_block_table = torch.cat(
        [
            compressed_block_table,
            torch.zeros(
                (len(query_lens), width - compressed_block_table.shape[1]),
                dtype=torch.int32,
                device=device,
            ),
        ],
        dim=1,
    )
    slot_mapping = torch.arange(live, dtype=torch.int64, device=device)
    max_query_len = max(query_lens)

    swa_meta = DeepseekV41AmpereSparseSWAMetadataBuilder(
        _swa_spec(), ["swa"], config, device
    ).build(
        0,
        _common_metadata(
            query_lens,
            seq_lens,
            cpu_query_lens,
            swa_block_table,
            slot_mapping,
            max_query_len=max_query_len,
        ),
    )
    indexer_builder = DeepseekV32IndexerMetadataBuilder(
        _compressed_spec(1), ["indexer"], config, device, block_table_width=width
    )
    indexer_meta = indexer_builder.build(
        0,
        _common_metadata(
            query_lens,
            seq_lens,
            cpu_query_lens,
            compressed_block_table,
            slot_mapping,
            max_query_len=max_query_len,
        ),
    )

    decode_tokens = sum(query_lens[:num_decodes])
    assert swa_meta.num_decodes == num_decodes
    assert swa_meta.num_decode_tokens == decode_tokens
    assert swa_meta.num_prefills == 1
    assert swa_meta.num_prefill_tokens == live - decode_tokens
    assert swa_meta.prefill_query_lens_cpu.tolist() == [12]
    assert swa_meta.prefill_seq_lens.tolist() == [200]

    assert indexer_meta.num_decodes == num_decodes
    assert indexer_meta.num_decode_tokens == decode_tokens
    assert indexer_meta.num_prefills == 1
    assert indexer_meta.prefill is not None
    (chunk,) = indexer_meta.prefill.chunks
    # The prefill region starts at the exact decode total, not at the stale CPU
    # per-request cumsum.
    assert chunk.token_start == decode_tokens
    assert chunk.token_end == live
    assert chunk.total_seq_lens == seq_lens[-1]


@GPU
@pytest.mark.parametrize("num_speculative_tokens", [1, NUM_SPECULATIVE_TOKENS])
def test_indexer_decode_metadata_uses_device_rows_for_any_next_n(
    num_speculative_tokens,
):
    """The indexer must flatten decode from device lengths even at k=1.

    At ``next_n=2`` SM8x would otherwise take the native per-request branch,
    whose ``requires_padding`` flag is decided from the CPU query lengths when
    the graph is captured and then frozen. With adaptive verification the device
    rows are the truth, so the flattened per-token route has to be taken for
    every ``next_n``.
    """
    device = torch.device("cuda")
    if num_speculative_tokens == 1:
        # decode_query_len == 2, so no row may be longer than two tokens.
        query_lens = [2, 1, 2, 1]
        cpu_query_lens = [1, 2, 2, 1]
    else:
        query_lens = [3, 1, 4, 2]
        cpu_query_lens = [2, 4, 2, 2]
    seq_lens = [131, 96, 200, 129]
    live = sum(query_lens)
    config = _lane_config(adaptive=True)
    config.speculative_config.num_speculative_tokens = num_speculative_tokens
    spec = _compressed_spec(2)
    width = get_block_table_width(
        spec.max_num_blocks_per_req(config, config.model_config.max_model_len),
        spec.block_size,
    )
    block_table = _request_blocks(len(query_lens), COMPRESSED_BLOCK_SIZE).to(device)
    if block_table.shape[1] < width:
        # Production block tables are max-model-length wide; the flattened
        # kernel asserts the builder's row width.
        block_table = torch.cat(
            [
                block_table,
                torch.zeros(
                    (block_table.shape[0], width - block_table.shape[1]),
                    dtype=torch.int32,
                    device=device,
                ),
            ],
            dim=1,
        )
    slot_mapping = torch.arange(live, dtype=torch.int64, device=device)
    builder = DeepseekV32IndexerMetadataBuilder(
        spec, ["indexer"], config, device, block_table_width=width
    )
    assert builder.use_flattening, "adaptive SM8x decode must flatten"
    assert builder.expanded_block_table_buffer.shape[0] == 16 * (
        1 + num_speculative_tokens
    )
    metadata = builder.build(
        0,
        _common_metadata(
            query_lens, seq_lens, cpu_query_lens, block_table, slot_mapping
        ),
    )

    decode = metadata.decode
    assert decode is not None
    assert decode.requires_padding is False
    assert int(decode.seq_lens.shape[0]) == live
    assert decode.seq_lens.shape[-1] == 1
    assert decode.decode_lens[:live].tolist() == [1] * live

    expected_req = torch.repeat_interleave(
        torch.arange(len(query_lens), device=device),
        torch.tensor(query_lens, device=device),
    )
    expected_seq_lens = [
        (seq_len - qlen + j + 1) // 2  # compressed indexer cache
        for seq_len, qlen in zip(seq_lens, query_lens)
        for j in range(qlen)
    ]
    assert decode.seq_lens[:live, 0].tolist() == expected_seq_lens
    torch.testing.assert_close(
        decode.block_table[:live], block_table[expected_req.long()], rtol=0, atol=0
    )
    # One row per query token means no batch-index indirection is emitted; the
    # per-token request map already is the row map.
    assert decode.indices is None

    # The graph-padding tail of the seq_lens buffer is cleared, so a replayed
    # bucket cannot read a previous step's context length.
    assert not builder.decode_seq_lens_buffer[live:].any()


class _DecodeRig:
    """Persistent decode buffers shared across capture and replay.

    Mirrors the runner: the metadata builders write into their own persistent
    buffers and the graph reads those buffers, so replay sees whatever the last
    eager build wrote.
    """

    def __init__(self, config, *, max_num_reqs: int, bucket: int):
        self.device = torch.device("cuda")
        self.bucket = bucket
        self.max_num_reqs = max_num_reqs
        self.scale = 1.0 / math.sqrt(HEAD_SIZE)
        self.qsl = torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=self.device)
        self.qsl_cpu = torch.zeros(max_num_reqs + 1, dtype=torch.int32)
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=self.device)
        self.slot_mapping = torch.full(
            (bucket,), -1, dtype=torch.int64, device=self.device
        )
        self.swa_blocks = _request_blocks(max_num_reqs, SWA_BLOCK_SIZE).to(self.device)
        self.compressed_blocks = _request_blocks(
            max_num_reqs, COMPRESSED_BLOCK_SIZE
        ).to(self.device)
        self.swa_block_table = torch.zeros_like(self.swa_blocks)
        self.compressed_block_table = torch.zeros_like(self.compressed_blocks)
        # Graph padding rows keep the previous step's top-k entries and hidden
        # states; only is_valid_token protects them.
        self.topk = torch.zeros((bucket, TOPK), dtype=torch.int32, device=self.device)
        self.q = torch.zeros(
            (bucket, NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device=self.device
        )
        self.out = torch.zeros_like(self.q)
        self.swa_builder = DeepseekV41AmpereSparseSWAMetadataBuilder(
            _swa_spec(), ["swa"], config, self.device
        )
        self.mla_builder = DeepseekV41AmpereMLASparseMetadataBuilder(
            _compressed_spec(1), ["compressed"], config, self.device
        )
        self.swa_cache = self._pack_cache(SWA_BLOCK_SIZE, seed=1)
        self.compressed_cache = self._pack_cache(COMPRESSED_BLOCK_SIZE, seed=2)

    def _pack_cache(self, block_size: int, seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        kv = (
            torch.randn(
                self.max_num_reqs * SLOTS_PER_REQUEST,
                HEAD_SIZE,
                dtype=torch.bfloat16,
                device=self.device,
            )
            * 0.125
        )
        num_blocks = self.max_num_reqs * SLOTS_PER_REQUEST // block_size
        cache = torch.zeros(
            (num_blocks, block_size, 584), dtype=torch.uint8, device=self.device
        )
        slots = torch.arange(
            self.max_num_reqs * SLOTS_PER_REQUEST,
            dtype=torch.int64,
            device=self.device,
        )
        quantize_and_insert_k_cache(
            kv, cache, slots, block_size=block_size, use_fnuz=False
        )
        return cache

    def load(self, batch: list[tuple[int, int, int]]) -> CommonAttentionMetadata:
        """Write one step's batch into the persistent buffers and build metadata."""
        num_reqs = len(batch)
        live = sum(qlen for _, qlen, _ in batch)
        assert live <= self.bucket, batch
        self.qsl[0] = 0
        self.qsl_cpu[0] = 0
        self.slot_mapping.fill_(-1)
        for row, (request, qlen, seq_len) in enumerate(batch):
            assert qlen <= DECODE_QUERY_LEN and seq_len <= MAX_SEQ_LEN
            self.qsl[row + 1] = self.qsl[row] + qlen
            self.qsl_cpu[row + 1] = self.qsl_cpu[row] + qlen
            self.seq_lens[row] = seq_len
            self.swa_block_table[row] = self.swa_blocks[request]
            self.compressed_block_table[row] = self.compressed_blocks[request]
        self.qsl[num_reqs + 1 :] = live
        self.qsl_cpu[num_reqs + 1 :] = live
        self.slot_mapping[:live] = torch.arange(live, device=self.device)
        torch.manual_seed(1234 + live + num_reqs)
        self.q[:live] = torch.randn(
            (live, NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device=self.device
        )
        topk_row = torch.tensor(TOPK_POSITIONS, dtype=torch.int32, device=self.device)
        for row in range(live):
            self.topk[row] = topk_row
        seq_lens_cpu = torch.tensor(
            [seq_len for _, _, seq_len in batch], dtype=torch.int32
        )
        return CommonAttentionMetadata(
            query_start_loc=self.qsl,
            query_start_loc_cpu=self.qsl_cpu,
            seq_lens=self.seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu,
            _seq_lens_cpu=seq_lens_cpu,
            num_reqs=num_reqs,
            num_actual_tokens=live,
            max_query_len=DECODE_QUERY_LEN,
            max_seq_len=int(seq_lens_cpu.max()),
            block_table_tensor=self.swa_block_table,
            slot_mapping=self.slot_mapping,
            causal=True,
        )

    def build(self, batch):
        common = self.load(batch)
        swa_meta = self.swa_builder.build(0, common)
        compressed_common = CommonAttentionMetadata(
            query_start_loc=common.query_start_loc,
            query_start_loc_cpu=common.query_start_loc_cpu,
            seq_lens=common.seq_lens,
            seq_lens_cpu_upper_bound=common.seq_lens_cpu_upper_bound,
            num_reqs=common.num_reqs,
            num_actual_tokens=common.num_actual_tokens,
            max_query_len=common.max_query_len,
            max_seq_len=common.max_seq_len,
            block_table_tensor=self.compressed_block_table,
            slot_mapping=self.slot_mapping,
            causal=True,
        )
        mla_meta = self.mla_builder.build(0, compressed_common)
        return swa_meta, mla_meta

    def run_decode(self, metadata) -> None:
        swa_meta, _ = metadata
        assert swa_meta.is_valid_token is not None
        topk_ragged, topk_indptr, topk_lens = (
            compute_global_topk_ragged_indices_and_indptr(
                self.topk,
                swa_meta.token_to_req_indices[: self.bucket],
                self.compressed_block_table[: self.bucket],
                COMPRESSED_BLOCK_SIZE,
                swa_meta.is_valid_token[: self.bucket],
            )
        )
        rocm_sparse_attn_decode(
            q=self.q,
            kv_cache=self.compressed_cache,
            swa_k_cache=self.swa_cache,
            swa_only=False,
            topk_indices=None,
            topk_lens=topk_lens,
            swa_indices=swa_meta.decode_swa_indices,
            swa_lens=swa_meta.decode_swa_lens,
            swa_ragged_indices=swa_meta.decode_swa_ragged_indices,
            swa_ragged_indptr=swa_meta.decode_swa_ragged_indptr,
            topk_ragged_indices=topk_ragged,
            topk_ragged_indptr=topk_indptr,
            attn_sink=None,
            scale=self.scale,
            head_dim=HEAD_SIZE,
            nope_head_dim=NOPE_HEAD_DIM,
            rope_head_dim=ROPE_HEAD_DIM,
            output=self.out,
        )

    def reference(self, batch: list[tuple[int, int, int]]) -> torch.Tensor:
        """Per-token attention over that token's own window plus top-k slots."""
        live = sum(qlen for _, qlen, _ in batch)
        q = self.q[:live]
        rows = []
        for request, qlen, seq_len in batch:
            prefix = seq_len - qlen
            for j in range(qlen):
                position = prefix + j
                window = range(max(0, position + 1 - WINDOW), position + 1)
                rows.append(
                    (
                        [_slot(request, p) for p in window],
                        [_slot(request, p) for p in TOPK_POSITIONS],
                    )
                )
        out = torch.empty_like(q)
        for i, (window_slots, topk_slots) in enumerate(rows):
            kv = torch.cat(
                [
                    _read_fp8_ds_mla_cache_rows(
                        self.swa_cache,
                        torch.tensor(window_slots, device=self.device),
                        SWA_BLOCK_SIZE,
                        False,
                    ),
                    _read_fp8_ds_mla_cache_rows(
                        self.compressed_cache,
                        torch.tensor(topk_slots, device=self.device),
                        COMPRESSED_BLOCK_SIZE,
                        False,
                    ),
                ]
            )
            scores = (kv.float() @ q[i].float().T) * self.scale
            probs = torch.softmax(scores, dim=0)
            out[i] = (probs.T @ kv).to(torch.bfloat16)
        return out


# Capture with a full bucket (every row live), then replay a different order, a
# single request at the widest verify step, zero-draft rows and batches that
# leave part of the bucket padded.
_REPLAY_BATCHES = {
    5: [
        [(0, 1, 150), (1, 1, 96), (2, 1, 200), (3, 1, 129), (4, 1, 170)],
        [(4, 1, 152), (3, 1, 98), (2, 1, 202), (1, 1, 131), (0, 1, 172)],
        [(2, 5, 204)],
        [(0, 1, 154), (2, 2, 206)],
        [(1, 1, 98)],
    ],
    10: [
        [
            (0, 1, 150),
            (1, 1, 96),
            (2, 1, 200),
            (3, 1, 129),
            (4, 1, 170),
            (5, 1, 110),
            (6, 1, 190),
            (7, 1, 140),
            (8, 1, 230),
            (9, 1, 100),
        ],
        [
            (9, 1, 102),
            (2, 3, 202),
            (5, 1, 112),
            (0, 2, 152),
            (8, 1, 232),
        ],
        [(6, 5, 194), (3, 4, 133)],
        [
            (1, 1, 98),
            (7, 1, 142),
            (4, 1, 172),
            (2, 1, 204),
            (0, 1, 154),
            (9, 1, 104),
            (5, 1, 114),
            (8, 1, 234),
            (6, 1, 192),
            (3, 1, 131),
        ],
        [(2, 1, 206)],
    ],
    20: [
        # 16 requests (the slot limit) holding 20 rows: four of them verify two
        # tokens, the rest are zero-draft.
        [(r, 1, 100 + 7 * r) for r in range(12)]
        + [(r, 2, 100 + 7 * r) for r in range(12, 16)],
        [(15, 5, 212), (0, 3, 102), (7, 1, 152)],
        [(3, 1, 124), (11, 2, 180), (5, 1, 138)],
        [(9, 5, 166)],
    ],
}


@GPU
@pytest.mark.parametrize("bucket", sorted(_REPLAY_BATCHES))
def test_captured_decode_replay_matches_per_request_reference(bucket, monkeypatch):
    """A FULL decode graph must follow the live split it is replayed with.

    Capture happens with a full bucket, where every row is live. Replay then
    presents fewer live rows, a different request order and zero-draft requests,
    while the persistent metadata buffers are rewritten eagerly. Every live row
    must match an independent per-token reference and the padded rows must stay
    finite garbage instead of leaking into the live rows.
    """
    # Graph teardown restores stream zero via vLLM's patched set_stream.
    monkeypatch.setattr(torch_utils, "_current_stream_tls", threading.local())
    config = _lane_config(adaptive=True)
    rig = _DecodeRig(config, max_num_reqs=16, bucket=bucket)
    capture_batch, *replay_batches = _REPLAY_BATCHES[bucket]
    assert sum(qlen for _, qlen, _ in capture_batch) == bucket
    # Guard the premise: at least one replay must leave part of the bucket padded.
    assert any(sum(qlen for _, qlen, _ in b) < bucket for b in replay_batches)

    capture_metadata = rig.build(capture_batch)
    # Warm up outside the graph so the Triton kernels are compiled.
    rig.run_decode(capture_metadata)
    graph = torch.cuda.CUDAGraph()
    # PyTorch selects a non-default capture stream even after another
    # graph test has restored stream zero.
    with torch.cuda.graph(graph):
        rig.run_decode(capture_metadata)

    for batch in [capture_batch, *replay_batches]:
        live = sum(qlen for _, qlen, _ in batch)
        rig.build(batch)
        expected = rig.reference(batch)
        graph.replay()
        torch.testing.assert_close(
            rig.out[:live].float(), expected.float(), rtol=2e-2, atol=2e-2
        )
        # Padding rows keep the previous step's hidden states and top-k entries,
        # and the ragged indptr tail is not cleared, so a dead row can still walk
        # its capture-time (in-bounds) index range. It must stay finite and the
        # live rows above must be untouched by it.
        assert torch.isfinite(rig.out).all()
        indptr = rig.swa_builder.decode_swa_ragged_indptr_buffer[: bucket + 1]
        assert int(indptr[0]) == 0
        assert bool((indptr[1 : live + 1] >= indptr[:live]).all())
        # Bounded read: a dead row re-reads its capture-time entries, each within
        # one window, which is what the persistent ragged buffer was sized for.
        assert bool(indptr.le(bucket * WINDOW).all())
        assert (
            bucket * WINDOW <= rig.swa_builder.decode_swa_ragged_indices_buffer.numel()
        )


@GPU
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("max_image_tokens", [0, 1024])
@patch.object(rocm, "_combine_topk_swa_indices_torch", side_effect=AssertionError)
def test_prefill_warmup_covers_text_and_image_widths(
    _fallback, ratio, max_image_tokens
):
    topk = 512 if ratio else 0
    warmup = rocm._COMBINE_TOPK_SWA_WARMUP
    keys = warmup.get_warmup_keys(
        topk=topk,
        compress_ratio=ratio,
        window_size=WINDOW,
        max_image_tokens=max_image_tokens,
    )
    assert {key.swa_width for key in keys} == {WINDOW, WINDOW + max_image_tokens}
    # Start cold even if an earlier test has already compiled these signatures.
    kernel = rocm._combine_topk_swa_indices_kernel
    with patch.dict(kernel.device_caches, clear=True):
        for key in keys:
            warmup.compile(key)
        cache = kernel.device_caches[torch.accelerator.current_device_index()][0]
        warmed = set(cache)
        assert len(warmed) == len(keys)
        # A mixed batch offsets the per-request and visibility pointers.
        starts = torch.tensor([0, 5, 21], device="cuda", dtype=torch.int32)
        seq = torch.tensor([5, 16], device="cuda", dtype=torch.int32)
        rows = torch.arange(512, device="cuda", dtype=torch.int32).repeat(21, 1)
        offsets = torch.arange(-5, 16, device="cuda", dtype=torch.int32)
        n = 16 // ratio if ratio else 0
        for images in [False, True] if max_image_tokens else [False]:
            combine_topk_swa_indices(
                rows[5:],
                starts[1:],
                seq[1:],
                seq[1:],
                WINDOW,
                ratio,
                topk,
                n + 16,
                n,
                left_visible=offsets[5:] if images else None,
                right_visible=(15 - offsets)[5:] if images else None,
                max_image_tokens=max_image_tokens,
            )
            assert set(cache) == warmed


@GPU
@patch.object(rocm, "_combine_topk_swa_indices_torch", side_effect=AssertionError)
def test_full_image_keeps_the_last_swa_tile(_fallback):
    # 127 cached text positions and a full image occupy all but one column.
    left = torch.arange(1024, device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 1024], device="cuda", dtype=torch.int32)
    seq = torch.tensor([1151], device="cuda", dtype=torch.int32)
    indices, lens = combine_topk_swa_indices(
        left[:, None],
        starts,
        seq,
        seq,
        WINDOW,
        0,
        0,
        1151,
        0,
        left_visible=left,
        right_visible=left.flip(0),
        max_image_tokens=1024,
    )
    assert lens[0].item() == 1151
    assert indices[0].tolist() == [*range(1151), -1]


@GPU
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("image_gather", [None, 4, 0])
def test_mixed_prefill_indices_match_cached_window(ratio, image_gather):
    images = image_gather is not None
    last_gather = image_gather if images else 4
    # Slice off a decode request, leaving unaligned pointers and a nonzero base.
    starts = torch.tensor([0, 5, 8, 10], device="cuda", dtype=torch.int32)
    seq = torch.tensor([5, 3, 16], device="cuda", dtype=torch.int32)
    gather = torch.tensor([5, 3, last_gather], device="cuda", dtype=torch.int32)
    topk = torch.tensor([[0, -1, 9, 3]] * 5, device="cuda", dtype=torch.int32)
    n = 8 if ratio else 0
    m = n + 4
    # The second span [10, 17] extends past both ends of its gather.
    # Even an empty gather must leave compressed counts intact.
    left = right = None
    if images:
        left = torch.tensor([0, 1, 2, 4, 5], device="cuda", dtype=torch.int32)
        # With no gathered KV, end the first query before the empty region.
        right = torch.tensor(
            [2, 1, 0, 3 if last_gather else 0, 2], device="cuda", dtype=torch.int32
        )
    indices, lens = combine_topk_swa_indices(
        topk,
        starts[1:],
        seq[1:],
        gather[1:],
        3,
        ratio,
        4 if ratio else 0,
        m,
        n,
        left_visible=left,
        right_visible=right,
        max_image_tokens=128,
    )
    assert indices.shape[1] == (256 if images else 128)
    expected = torch.full_like(indices, -1)
    lengths = []
    for row, pos in enumerate([0, 1, 2, 14, 15]):
        base = m if row >= 3 else 0
        prefix = 12 if row >= 3 else 0
        k = min(4, (pos + 1) // ratio) if ratio else 0
        entries = [base, -1, -1, base + 3][:k]
        if images:
            entries.extend(base + n + j for j in range(last_gather if row >= 3 else 3))
        else:
            entries.extend(
                base + n + j - prefix for j in range(max(0, pos - 2), pos + 1)
            )
        expected[row, : len(entries)] = torch.tensor(entries, device="cuda")
        lengths.append(len(entries))
    assert lens.tolist() == lengths
    torch.testing.assert_close(indices, expected)

    torch_indices, torch_lens = _combine_topk_swa_indices_torch(
        torch.full_like(indices, -1),
        torch.empty_like(lens),
        topk,
        starts[1:],
        seq[1:],
        gather[1:],
        3,
        ratio,
        4 if ratio else 0,
        m,
        n,
        left_visible=left,
        right_visible=right,
        max_image_tokens=128,
    )
    assert torch_lens.tolist() == lengths
    torch.testing.assert_close(torch_indices, expected)


@GPU
def test_decode_compacts_holes_before_mapping_physical_slots():
    rows = torch.full((3, 2048), -1, dtype=torch.int32, device="cuda")
    rows[:, 0] = 1
    rows[:, 1025] = 5
    rows[:, -1] = 2
    slots, indptr, lengths = compute_global_topk_ragged_indices_and_indptr(
        rows,
        torch.tensor([0, 1, 0], dtype=torch.int32, device="cuda"),
        torch.tensor([[3, 2], [4, 1]], dtype=torch.int32, device="cuda"),
        4,
        torch.tensor([True, True, False], device="cuda"),
    )
    assert indptr.tolist() == [0, 3, 6, 6]
    assert lengths.tolist() == [3, 3, 0]
    assert slots[:6].tolist() == [13, 9, 14, 17, 5, 18]


def _prefill_layer(config, ratio, topk_indices, chunk_size):
    return SimpleNamespace(
        topk_indices_buffer=topk_indices,
        compress_ratio=ratio,
        compressed_cache_prefix="compressed",
        is_kv_source=False,
        PREFILL_CHUNK_SIZE=chunk_size,
        max_model_len=config.model_config.max_model_len,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
        max_image_tokens=config.model_config.hf_config.vision_max_n_token,
        window_size=WINDOW,
        scale=1.0,
        head_dim=HEAD_SIZE,
        nope_head_dim=NOPE_HEAD_DIM,
        rope_head_dim=ROPE_HEAD_DIM,
        attn_sink=None,
    )


@GPU
@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("use_torch", [False, True])
def test_mixed_image_prefill_output_across_chunks(monkeypatch, ratio, use_torch):
    """A decode, two ragged prefills, then a 274-token image in another chunk."""
    device = torch.device("cuda")
    config = _lane_config(adaptive=True)
    config.scheduler_config.max_num_batched_tokens = 320
    config.model_config.max_model_len = 384
    query_lens = [5, 11, 13, 277]
    seq_lens = [5, 11, 180, 277]
    positions = torch.cat(
        [torch.arange(s - q, s, device=device) for s, q in zip(seq_lens, query_lens)]
    )
    common = _common_metadata(
        query_lens,
        seq_lens,
        query_lens,
        torch.arange(48, device=device, dtype=torch.int32).view(4, 12),
        positions,
        max_query_len=277,
    )
    builder = DeepseekV41AmpereSparseSWAMetadataBuilder(
        _swa_spec(), ["swa"], config, device
    )
    topk = torch.arange(512, dtype=torch.int32, device=device).repeat(
        sum(query_lens), 1
    )
    if ratio:
        # A misplaced decode or chunk offset must change the compressed rows.
        topk.masked_fill_(topk >= (positions[:, None] + 1) // ratio, -1)
    layer = _prefill_layer(config, ratio, topk, chunk_size=1)
    manager = workspace.WorkspaceManager(device)
    monkeypatch.setattr(workspace, "_manager", manager)
    q = torch.zeros(
        (sum(query_lens[1:]), NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device=device
    )
    out = torch.empty_like(q)
    with override_forward_context(ForwardContext({}, None, {})):
        DeepseekV41AmpereMLAAttention.forward_mqa(layer, q, q, positions[5:], out)
    manager.lock()

    # Zero queries give uniform weights. SWA rows after each image start
    # contain ones, compressed rows contain twos.
    rows = torch.zeros((4, 384, HEAD_SIZE), dtype=q.dtype, device=device)
    rows[2, 170:] = 1
    rows[3, 4:] = 1
    slots = torch.arange(4 * 384, device=device)
    swa_cache = torch.empty((48, SWA_BLOCK_SIZE, 584), dtype=torch.uint8, device=device)
    quantize_and_insert_k_cache(rows.flatten(0, 1), swa_cache, slots, SWA_BLOCK_SIZE)
    cache = metadata = None
    if ratio:
        block_size = COMPRESSED_BLOCK_SIZE // ratio
        cache = torch.empty((12, block_size, 584), dtype=torch.uint8, device=device)
        quantize_and_insert_k_cache(
            rows.flatten(0, 1).fill_(2), cache, slots[: 12 * block_size], block_size
        )
        blocks = torch.arange(12, device=device, dtype=torch.int32).view(4, 3)
        metadata = DeepseekV41AmpereMLASparseMetadataBuilder(
            _compressed_spec(ratio), ["compressed"], config, device
        ).build(0, replace(common, block_table_tensor=blocks))

    if use_torch:
        # Exercise the fallback without changing the CUDA gather or attention.
        monkeypatch.setattr(
            rocm,
            "current_platform",
            SimpleNamespace(is_cuda=lambda: False, is_fp8_fnuz=lambda: False),
        )
    for images in (True, False):
        common.mm_req_doc_ranges = {2: [(169, 175)], 3: [(3, 276)]} if images else None
        swa = builder.build(0, common)
        assert swa.num_decode_tokens == 5
        assert len(swa.get_prefill_chunk_plan(ratio, 1, bool(ratio))) == 2
        out.fill_(float("nan"))
        DeepseekV41AmpereMLAAttention._forward_prefill(
            layer, q, positions[5:], cache, swa_cache, out, metadata, swa
        )
        # IMAGE_START sees 273/277 on the SWA-only layer. IMAGE_END must
        # retain the first image row, beyond the ordinary 128-token window.
        expected = []
        for req, start in enumerate([None, 169, 3], 1):
            seq = seq_lens[req]
            for pos in range(seq - query_lens[req], seq):
                lo, hi = max(0, pos + 1 - WINDOW), pos + 1
                for a, b in (common.mm_req_doc_ranges or {}).get(req, []):
                    if a <= pos <= b:
                        lo, hi = min(lo, a), b + 1
                ones = max(0, hi - max(lo, start + 1)) if start is not None else 0
                k = (pos + 1) // ratio if ratio else 0
                expected.append((ones + 2 * k) / (hi - lo + k))
        ref = torch.tensor(expected, device=device, dtype=q.dtype)
        torch.testing.assert_close(
            out, ref[:, None, None].expand_as(out), atol=0, rtol=0
        )


@GPU
def test_relay_consumer_refreshes_compressed_prefill_each_step(monkeypatch):
    """A relay inserts new KV without running the source's attention locally."""
    device = torch.device("cuda")
    config = _lane_config(adaptive=False)
    tokens = 12
    positions = torch.arange(tokens, device=device)
    common = _common_metadata(
        [tokens],
        [tokens],
        [tokens],
        _request_blocks(1, SWA_BLOCK_SIZE).to(device),
        positions,
        max_query_len=tokens,
    )
    swa = DeepseekV41AmpereSparseSWAMetadataBuilder(
        _swa_spec(), ["swa"], config, device
    ).build(0, common)
    common.block_table_tensor = _request_blocks(1, COMPRESSED_BLOCK_SIZE).to(device)
    builder = DeepseekV41AmpereMLASparseMetadataBuilder(
        _compressed_spec(1), ["compressed"], config, device
    )
    layer = _prefill_layer(config, 1, positions.int().repeat(tokens, 1), chunk_size=4)
    manager = workspace.WorkspaceManager(device)
    monkeypatch.setattr(workspace, "_manager", manager)
    q = torch.zeros((tokens, NUM_HEADS, HEAD_SIZE), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    cache = torch.empty(
        (1, COMPRESSED_BLOCK_SIZE, 584), dtype=torch.uint8, device=device
    )
    swa_cache = torch.empty((1, SWA_BLOCK_SIZE, 584), dtype=torch.uint8, device=device)
    rows = torch.empty((tokens, HEAD_SIZE), dtype=q.dtype, device=device)
    for value in (2, 6):
        metadata = builder.build(0, common)
        quantize_and_insert_k_cache(
            rows.fill_(value), cache, positions, COMPRESSED_BLOCK_SIZE
        )
        for window in (0, 4):
            quantize_and_insert_k_cache(
                rows.fill_(window), swa_cache, positions, SWA_BLOCK_SIZE
            )
            DeepseekV41AmpereMLAAttention._forward_prefill(
                layer, q, positions, cache, swa_cache, out, metadata, swa
            )
            # Zero queries give equal weight to each visible compressed and SWA row.
            torch.testing.assert_close(out, torch.full_like(q, (value + window) / 2))
            if window == 0:
                # Overwrite cache in place: the next consumer in this step must
                # still read the retained compressed columns while refreshing SWA.
                quantize_and_insert_k_cache(
                    rows.fill_(10), cache, positions, COMPRESSED_BLOCK_SIZE
                )
        # An overlapping scratch write forces a miss and picks up the new cache.
        manager.get_simultaneous(((1, 2 * tokens, HEAD_SIZE), torch.bfloat16))
        DeepseekV41AmpereMLAAttention._forward_prefill(
            layer, q, positions, cache, swa_cache, out, metadata, swa
        )
        torch.testing.assert_close(out, torch.full_like(q, (10 + 4) / 2))


@GPU
@pytest.mark.parametrize(
    "drafts,deep_gemm,expected_mb", [(4, False, 5), (0, False, 1), (4, True, 1)]
)
def test_indexer_profiles_after_leaving_config_context(
    monkeypatch, drafts, deep_gemm, expected_mb
):
    config = _lane_config(adaptive=False)
    config.speculative_config.num_speculative_tokens = drafts
    monkeypatch.setattr(indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
    monkeypatch.setattr(indexer, "is_deep_gemm_supported", lambda: deep_gemm)
    device = torch.device("cuda")
    monkeypatch.setattr(workspace, "_manager", workspace.WorkspaceManager(device))
    dummy = torch.empty(1, device=device)
    cache = SimpleNamespace(prefix="indexer", kv_cache=dummy)
    indices = torch.empty((1, 512), device=device, dtype=torch.int32)
    with set_current_vllm_config(config):
        layer = indexer.SparseAttnIndexer(
            cache, 128, "ue8m0", 512, 128, 16384, 64, indices
        )
    # The real worker profile runs with forward metadata absent, after init.
    with (
        override_forward_context(ForwardContext({}, None, {})),
        patch.object(torch, "empty", wraps=torch.empty) as allocate,
    ):
        layer.forward_cuda(dummy, dummy, None, dummy)
    allocate.assert_any_call(
        expected_mb * 1024**2, dtype=torch.uint8, device=dummy.device
    )
