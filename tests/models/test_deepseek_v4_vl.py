# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 image processing and packed vision passes."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from vllm.config import MultiModalConfig
from vllm.entrypoints.chat_utils import _get_embeds_data
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.deepseek_v4.common.ops.vision import (
    apply_rotary,
    vision_qk_rotary,
    vision_spatial_merge,
)
from vllm.models.deepseek_v4.common.vision import (
    DeepseekV4Aligner,
    DeepseekV4RMSNorm,
    DeepseekV4ViT,
    build_packed_merge_metadata,
    encode_images,
    get_vision_cos_sin,
)
from vllm.models.deepseek_v4_1.common.mm_preprocess import (
    IMAGE_SENTINEL_BASE_ID,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
    DeepseekV4VLProcessor,
    image_sentinel_mask,
    image_token_types,
)
from vllm.models.deepseek_v4_1.nvidia.vl_model import DeepseekV41ForCausalLM
from vllm.multimodal.processing.context import InputProcessingContext
from vllm.platforms import current_platform
from vllm.renderers.deepseek_v4 import DeepseekV41Renderer
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA kernels"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(0, 1024), (7, 128), (83, 1024), (1566, 1024)])
@requires_cuda
@torch.inference_mode()
def test_vision_rms_norm_preserves_reference_rounding(dtype, weight_dtype, shape):
    """Fusing pointwise ops must preserve the ViT's FP32 mean and weight multiply."""
    torch.manual_seed(0)
    rows, dim = shape
    layer = DeepseekV4RMSNorm(dim).to(device="cuda", dtype=weight_dtype)
    layer.weight.normal_(mean=1.0, std=0.2)
    # An offset view also exercises unaligned input loads.
    x = torch.randn(rows * dim + 1, device="cuda", dtype=dtype)[1:].view(shape)
    if rows:
        x[0].zero_()
        x[1].mul_(1e-6)
        x[2].mul_(100)
    ref = x.float()
    ref = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + layer.eps)
    ref = (layer.weight * ref).to(dtype)
    torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("heads", [2, 4, 16])
@pytest.mark.parametrize("grids", [[(1, 7)], [(3, 5), (2, 9)], [(18, 87)]])
@requires_cuda
@torch.inference_mode()
def test_vision_qk_rotary_preserves_packed_positions(dtype, heads, grids):
    """Q/K fusion keeps per-image 2D positions and leaves the V slice untouched."""
    torch.manual_seed(0)
    n = sum(h * w for h, w in grids)
    dim = 64
    storage = torch.randn(n * 3 * heads * dim + 1, device="cuda", dtype=dtype)
    qkv = storage[1:].view(n, 3 * heads * dim)
    original = qkv.clone()
    tables = [get_vision_cos_sin(h, w, dim // 2, 10000.0) for h, w in grids]
    cos, sin = (torch.cat(parts).cuda() for parts in zip(*tables))
    q, k, _ = (t.view(n, heads, dim) for t in qkv.chunk(3, -1))
    expected = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
    actual = vision_qk_rotary(qkv, cos, sin, heads, dim)
    for out, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
    torch.testing.assert_close(qkv, original, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("grids", [[(2, 2)], [(3, 5), (7, 9)], [(18, 87)]])
@requires_cuda
@torch.inference_mode()
def test_vision_spatial_merge_preserves_channel_order_and_padding(dtype, grids):
    """The packed merge must match per-image padding and channel-major unfold."""
    torch.manual_seed(0)
    dim, ratio = 128, 3
    sizes = [h * w for h, w in grids]
    x = torch.randn(sum(sizes), dim, device="cuda", dtype=dtype)
    metadata = build_packed_merge_metadata(grids, ratio, device=x.device, dtype=dtype)
    expected = []
    for item, (h, w) in zip(x.split(sizes), grids, strict=True):
        item = item.view(h, w, dim).permute(2, 0, 1)
        item = torch.nn.functional.pad(item, (0, -w % ratio, 0, -h % ratio))
        expected.append(
            torch.nn.functional.unfold(item.unsqueeze(0), ratio, stride=ratio)
            .squeeze(0)
            .T
        )
    actual = vision_spatial_merge(x, metadata.merge_idx, metadata.merge_mask)
    torch.testing.assert_close(actual, torch.cat(expected), atol=0, rtol=0)


class _FakeFinalizingLanguageModel(nn.Module):
    finalizes_weights_during_load = True

    def __init__(self) -> None:
        super().__init__()
        self.tensor_a = nn.Parameter(torch.zeros(1))
        self.tensor_c = nn.Parameter(torch.zeros(1))
        self.load_calls = 0
        self.finalized_values: list[tuple[float, float]] = []

    def load_weights(self, weights) -> set[str]:
        self.load_calls += 1
        loaded = set()
        for name, value in weights:
            getattr(self, name).data.copy_(value)
            loaded.add(name)
        self.finalized_values.append((self.tensor_a.item(), self.tensor_c.item()))
        return loaded


def test_load_weights_streams_language_model_group() -> None:
    model = object.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(model)
    model.language_model = _FakeFinalizingLanguageModel()
    model.vision = nn.Module()
    model.vision.tensor_b = nn.Parameter(torch.zeros(1))
    model.hf_to_vllm_mapper = WeightsMapper()

    def interleaved_weights():
        yield "language_model.tensor_a", torch.tensor([1.0])
        # Loaded before the stream is drained, not after.
        assert model.language_model.tensor_a.item() == 1.0
        # Splits the language model's weights unless the wrapper regroups them.
        yield "vision.tensor_b", torch.tensor([2.0])
        yield "language_model.tensor_c", torch.tensor([3.0])

    loaded = model.load_weights(interleaved_weights())

    assert loaded == {
        "language_model.tensor_a",
        "vision.tensor_b",
        "language_model.tensor_c",
    }
    assert model.language_model.load_calls == 1
    assert model.language_model.finalized_values == [(1.0, 3.0)]
    assert model.vision.tensor_b.item() == 2.0


def test_v41_dummy_image_covers_wide_patch_grid():
    config = DeepseekV41Config(
        vision_config={"max_image_tokens": 384, "max_wh_ratio": 8}
    )
    info = DeepseekV4VLProcessingInfo(SimpleNamespace(get_hf_config=lambda _: config))
    size = info.get_image_size_with_most_features()
    # Seven rows of 53 patches use 371 cells plus nine delimiters.
    assert size == (2226, 294)
    features = DeepseekV4VLProcessor(config)(images=[Image.new("RGB", size)])
    assert features["patches"].shape[0] == 159 * 21
    assert len(features["types"]) == 380


@requires_cuda
def test_v41_raw_patches_match_normalized_inputs():
    config = DeepseekV41Config(vision_config={"min_pixels": 0})
    pixels = np.random.default_rng(0).integers(256, size=(58, 112, 3), dtype=np.uint8)
    images = [
        Image.fromarray(pixels),
        pixels,
        torch.from_numpy(pixels).permute(2, 0, 1),
    ]
    raw = DeepseekV4VLProcessor(config, do_rescale=False, do_normalize=False)(
        images=images
    )
    assert raw["patches"].dtype == torch.uint8
    expected = DeepseekV4VLProcessor(config)(images=images[:1])
    vision = nn.Module()
    vision.patch_embed = nn.Module()
    DeepseekV4ViT.enable_mm_device_normalize(vision)
    norm = vision.patch_embed.input_norm.cuda()
    actual = norm(raw["patches"].flatten(1).cuda(), torch.bfloat16)
    torch.testing.assert_close(
        actual.cpu(),
        expected["patches"].flatten(1).repeat(3, 1),
        rtol=1.6e-2,
        atol=1e-5,
    )
    assert torch.equal(raw["types"], expected["types"].repeat(3))


@requires_cuda
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v41_image_delimiters_follow_rows(device):
    model = object.__new__(DeepseekV41ForCausalLM)
    nn.Module.__init__(model)
    model.image_start, model.image_newline, model.image_end = torch.arange(
        3, dtype=torch.float32, device="cuda"
    ).view(3, 1)
    rows = torch.arange(3, 7, dtype=torch.bfloat16, device="cuda").view(4, 1)
    span = model._build_image_span(rows, image_token_types(2, 2).to(device))
    assert span.dtype == rows.dtype
    assert span.flatten().tolist() == [0, 3, 4, 1, 5, 6, 1, 2]
    ids = torch.tensor([42, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID + 1])
    assert image_sentinel_mask(ids).tolist() == [False, True, False]


@pytest.mark.parametrize("with_embeddings", [False, True])
def test_v41_tool_image_grids_and_embeddings_follow_rendered_order(with_embeddings):
    mm_config = SimpleNamespace(
        enable_mm_embeds=True,
        allow_missing_mm_embeddings=not with_embeddings,
        get_limit_per_prompt=lambda _: 3,
    )
    model_config = SimpleNamespace(
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
        get_inputs_embeds_size=lambda: 8,
    )
    info = DeepseekV4VLProcessingInfo(
        SimpleNamespace(
            model_config=model_config,
            tokenizer=object(),
            get_hf_config=lambda _: DeepseekV41Config(),
            get_mm_config=lambda: mm_config,
        )
    )
    renderer = object.__new__(DeepseekV41Renderer)
    renderer.mm_processor = DeepseekV4VLMultiModalProcessor(
        info, DeepseekV4VLDummyInputsBuilder(info)
    )
    grids = torch.tensor([[1, 2], [3, 1], [2, 2]])
    data = {"llm_grid": grids}
    embeddings = torch.arange(21 * 8).reshape(21, 8)
    if with_embeddings:
        with pytest.raises(ValueError, match="image_embeds"):
            info.parse_mm_data({"image": data})
        data["image_embeds"] = embeddings
    prompt = renderer._build_prompt(
        ("prompt", [2, 0]), {"image": data}, {"image": ["a", "b", "c"]}
    )
    assert prompt["multi_modal_uuids"]["image"] == ["c", "a"]
    reordered = prompt["multi_modal_data"]["image"]
    assert torch.equal(reordered["llm_grid"], grids[[2, 0]])
    assert DeepseekV41ForCausalLM.get_placeholder_str(
        "image_embeds", 0
    ) == DeepseekV41ForCausalLM.get_placeholder_str("image", 0)
    if with_embeddings:
        model = object.__new__(DeepseekV41ForCausalLM)
        last, first = model.embed_multimodal(**reordered)
        assert torch.equal(last, embeddings[-8:])
        assert torch.equal(first, embeddings[:5])
    else:
        assert set(reordered) == {"llm_grid"}


@requires_cuda
@torch.inference_mode()
def test_packed_images_match_individual_attention(dist_init):
    """Packing must not let either image attend to the other."""
    config = DeepseekV41Config(
        text_config={"hidden_size": 128},
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
        },
    )
    torch.manual_seed(0)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        tower = DeepseekV4ViT(config)
        aligner = DeepseekV4Aligner(config)
        if tower.blocks[0].attn.attn.attn_backend != AttentionBackendEnum.FLASH_ATTN:
            pytest.skip("Packing requires FlashAttention")
        for param in [*tower.parameters(), *aligner.parameters()]:
            if param.ndim == 1:
                param.fill_(1.0)
            else:
                param.normal_(std=0.06)
        grids = [[3, 5], [7, 9]]
        patches = torch.randn(78, 3, 14, 14)
        packed = encode_images(tower, aligner, patches, grids)
        for rows, image, (h, w) in zip(
            packed, patches.split([15, 63]), grids, strict=True
        ):
            expected = aligner(tower(image, h, w), h, w)
            torch.testing.assert_close(rows, expected, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("n", [0, 4])
def test_vision_cpu_fallback_noncontiguous(n):
    x = torch.arange(16 * n, dtype=torch.float32).reshape(n, 16)[:, ::2]
    idx = torch.arange(n).view(n // 4, 4)
    mask = torch.ones(n // 4, 4, 1)
    expected = x.reshape(n // 4, 4, 8).transpose(1, 2).reshape(n // 4, 32)
    torch.testing.assert_close(vision_spatial_merge(x, idx, mask), expected)
    norm = DeepseekV4RMSNorm(8)
    torch.testing.assert_close(
        norm(x), torch.nn.functional.rms_norm(x, (8,), eps=norm.eps)
    )
    cos, sin = get_vision_cos_sin(n, 1, 4, 10000.0)
    qkv = x.repeat(1, 3).repeat_interleave(2, dim=-1)[:, ::2]
    q, k = vision_qk_rotary(qkv, cos, sin, 1, 8)
    for actual in (q, k):
        torch.testing.assert_close(actual, apply_rotary(x[:, None], cos, sin))


class _ImageTokenizer:
    def convert_tokens_to_ids(self, token):
        return IMAGE_SENTINEL_BASE_ID


@pytest.fixture
def image_processor():
    mm = MultiModalConfig(
        limit_per_prompt={"image": 3},
        mm_device_do_normalize=False,
        enable_mm_embeds=True,
        mm_processor_cache_gb=0,
    )
    model = SimpleNamespace(
        model="test",
        hf_config=DeepseekV41Config(
            vision_config={"min_pixels": 0, "num_hidden_layers": 1}
        ),
        multimodal_config=mm,
        get_multimodal_config=lambda: mm,
        get_inputs_embeds_size=lambda: 8,
        dtype=torch.bfloat16,
        encoder_config=None,
        max_model_len=4096,
        skip_tokenizer_init=False,
    )
    info = DeepseekV4VLProcessingInfo(InputProcessingContext(model, _ImageTokenizer()))
    return DeepseekV4VLMultiModalProcessor(info, DeepseekV4VLDummyInputsBuilder(info))


def test_pad_free_image_spans_and_embedding_roundtrip(image_processor):
    processor = image_processor
    prompt = [42, 42, IMAGE_SENTINEL_BASE_ID, IMAGE_SENTINEL_BASE_ID]
    images = [Image.new("RGB", (84, 42)), Image.new("RGB", (42, 42))]
    output = processor(prompt, mm_items=processor.info.parse_mm_data({"image": images}))
    assert output["prompt_token_ids"] == [42, 42] + [IMAGE_SENTINEL_BASE_ID] * 9
    spans = output["mm_placeholders"]["image"]
    config = processor.info.get_hf_config()
    assert config.is_mm_prefix_lm and config.mm_prefix_clamp_sliding_window
    # A nonzero modulus makes the runner strip real sentinels at even offsets.
    assert getattr(config, "mm_prefix_span_leading_pad_modulus", 0) == 0
    assert [span.extract_embeds_range() for span in spans] == [[(2, 6)], [(7, 10)]]
    config.sliding_window = 4
    assert _runner_image_ranges(config, spans) == {0: [(2, 6), (7, 10)]}
    data = {
        "llm_grid": torch.tensor([[1, 2], [1, 1]]),
        "image_embeds": torch.rand(9, 8),
    }
    supplied = processor(prompt, mm_items=processor.info.parse_mm_data({"image": data}))
    assert supplied["mm_placeholders"] == output["mm_placeholders"]


@pytest.mark.parametrize(
    "grid,shape",
    [
        ([1], (5, 8)),
        ([1.0, 2.0], (5, 8)),
        ([1, 0], (3, 8)),
        ([1, 1022], (1025, 8)),
        ([1, 2], (5, 7)),
        ([1, 2], (4, 8)),
        ([1, 2], (1, 5, 8)),
    ],
)
def test_image_grid_validation_before_slicing(image_processor, grid, shape):
    data = {"llm_grid": torch.tensor([grid]), "image_embeds": torch.empty(shape)}
    with pytest.raises(ValueError, match="llm_grid"):
        image_processor.info.parse_mm_data({"image": data})


def test_image_rows_cannot_cross_uuid_boundaries(image_processor):
    items = [{"llm_grid": [1, 2], "image_embeds": torch.empty(n, 8)} for n in (4, 6)]
    with pytest.raises(ValueError, match="image_embeds"):
        _get_embeds_data("image", items, image_processor)


def test_amd_image_rows_and_delimiters():
    from vllm.models.deepseek_v4_1.amd.vl_model import DeepseekV41ForCausalLM as AmdVL

    model = object.__new__(AmdVL)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_patch_size=1)
    model.use_data_parallel = False
    model.image_start, model.image_newline, model.image_end = torch.arange(3.0).reshape(
        3, 1
    )
    model.aligner = SimpleNamespace(w1=SimpleNamespace(weight=torch.empty(1)))
    model._encode_image = lambda patches, h, w: patches[:, 0, 0, 0].view(-1, 1)
    grid = torch.tensor([[1, 2], [1, 1]])
    spans = model.embed_multimodal(
        patches=torch.arange(3.0, 6.0).reshape(3, 1, 1, 1).expand(-1, 3, -1, -1),
        llm_grid=grid,
        vit_grid=grid,
        types=torch.cat([image_token_types(1, 2), image_token_types(1, 1)]),
    )
    assert [s.flatten().tolist() for s in spans] == [[0, 3, 4, 1, 2], [0, 5, 1, 2]]
    torch.testing.assert_close(
        model.embed_multimodal(image_embeds=torch.cat(spans), llm_grid=grid), spans
    )


def test_v41_bare_embeddings_require_grid(image_processor):
    embeds = torch.zeros(1, 1025, 8)
    with pytest.raises(ValueError, match="llm_grid"):
        _get_embeds_data("image", [embeds], image_processor)
    for data in (embeds, embeds[0], embeds[0, :2], [embeds[0]]):
        with pytest.raises(ValueError, match="llm_grid"):
            image_processor.info.parse_mm_data({"image": data})


def _runner_image_ranges(config, spans):
    """Build the runner's common metadata for a single prefill on CPU."""
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    features = [SimpleNamespace(modality="image", mm_position=span) for span in spans]
    size = spans[-1].offset + spans[-1].length
    lengths = torch.tensor([size], dtype=torch.int32)
    offsets = torch.tensor([0, size], dtype=torch.int32)
    runner = SimpleNamespace(
        model=object(),
        model_config=SimpleNamespace(hf_text_config=config, rswa_window=None),
        is_mm_prefix_lm=config.is_mm_prefix_lm,
        requests={"req": SimpleNamespace(mm_features=features)},
        input_batch=SimpleNamespace(
            req_ids=["req"],
            req_id_to_index={"req": 0},
            num_computed_tokens_cpu_tensor=torch.zeros_like(lengths),
            num_prompt_tokens_cpu_tensor=lengths,
            block_table=[
                SimpleNamespace(
                    get_device_tensor=lambda n: torch.zeros((n, 1), dtype=torch.int32)
                )
            ],
        ),
        seq_lens=lengths,
        optimistic_seq_lens_cpu=lengths,
        query_start_loc=SimpleNamespace(cpu=offsets, gpu=offsets),
        positions=torch.arange(size),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=object())]
        ),
        cache_config=SimpleNamespace(use_replayssm=False),
        routed_experts_initialized=False,
        use_async_spec_decode=False,
        dcp_world_size=1,
        attn_groups=[[]],
        _get_encoder_seq_lens=lambda *args, **kwargs: (None, None),
        speculative_config=object(),
        drafter=object(),
    )
    _, metadata = GPUModelRunner._build_attention_metadata(
        runner,
        num_tokens=size,
        num_reqs=1,
        max_query_len=size,
        slot_mappings={0: torch.arange(size)},
    )
    return metadata.mm_req_doc_ranges


@pytest.mark.parametrize("other", [None, torch.zeros(5, 8)])
@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_image_embedding_formats_fail_validation(image_processor, other, reverse):
    from vllm.exceptions import VLLMValidationError

    inputs = [{"llm_grid": [1, 2], "image_embeds": torch.zeros(5, 8)}, other]
    if reverse:
        inputs.reverse()
    with pytest.raises(VLLMValidationError, match="same format"):
        _get_embeds_data("image", inputs, image_processor)
    assert _get_embeds_data("image", [None, None], image_processor) == [None, None]
