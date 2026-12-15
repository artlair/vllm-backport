# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from typing import cast

import pytest
import torch

import vllm.v1.worker.workspace as workspace
from vllm.config import VllmConfig
from vllm.utils import torch_utils
from vllm.v1.worker.gpu_worker import _num_workspace_lanes


class _SpecConfig:
    def __init__(self, dspark: bool) -> None:
        self._dspark = dspark

    def use_dspark(self) -> bool:
        return self._dspark


class _VllmConfig:
    def __init__(self, spec_config: _SpecConfig | None) -> None:
        self.speculative_config = spec_config


@pytest.mark.parametrize(
    ("use_v2_model_runner", "spec_config", "expected"),
    [
        (True, _SpecConfig(True), 2),
        (False, _SpecConfig(True), 1),
        (True, _SpecConfig(False), 1),
        (True, None, 1),
    ],
)
def test_workspace_lane_count_is_dspark_only(
    use_v2_model_runner: bool,
    spec_config: _SpecConfig | None,
    expected: int,
) -> None:
    config = cast(VllmConfig, _VllmConfig(spec_config))
    assert _num_workspace_lanes(config, use_v2_model_runner) == expected


def test_workspace_lanes_do_not_alias_and_restore_context(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    assert manager._current_workspaces == [None, None, None, None]

    (target,) = manager.get_simultaneous(((512,), torch.uint8))
    with workspace.use_workspace_lane(1):
        (draft,) = manager.get_simultaneous(((256,), torch.uint8))
        (draft_reused,) = manager.get_simultaneous(((8,), torch.uint8))
    (target_reused,) = manager.get_simultaneous(((8,), torch.uint8))

    assert manager._current_workspaces[0].numel() == 512  # type: ignore[union-attr]
    assert manager._current_workspaces[1].numel() == 256  # type: ignore[union-attr]
    assert manager._current_workspaces[2:] == [None, None]
    assert target.data_ptr() != draft.data_ptr()
    assert draft.data_ptr() == draft_reused.data_ptr()
    assert target.data_ptr() == target_reused.data_ptr()


def test_workspace_lanes_compose_with_ubatches(monkeypatch) -> None:
    active_ubatch = [0]
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: active_ubatch[0])
    manager = workspace.WorkspaceManager(
        torch.device("cpu"), num_ubatches=2, num_lanes=2
    )

    pointers = set()
    for ubatch_id in range(2):
        active_ubatch[0] = ubatch_id
        for lane in range(2):
            with workspace.use_workspace_lane(lane):
                (buffer,) = manager.get_simultaneous(((16,), torch.uint8))
                pointers.add(buffer.data_ptr())

    assert len(pointers) == 4


def test_workspace_lock_blocks_growth_and_unlock_restores(monkeypatch) -> None:
    """Once locked, oversized requests fail loudly instead of reallocating the
    buffer that captured CUDA graphs point at; unlock restores growth."""
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=1)

    (buf,) = manager.get_simultaneous(((256,), torch.uint8))
    manager.lock()
    assert manager.is_locked()

    # Requests within the reserved size still reuse the same buffer.
    (same,) = manager.get_simultaneous(((256,), torch.uint8))
    (smaller,) = manager.get_simultaneous(((8,), torch.uint8))
    assert same.data_ptr() == buf.data_ptr()
    assert smaller.data_ptr() == buf.data_ptr()

    with pytest.raises(AssertionError, match="Workspace is locked"):
        manager.get_simultaneous(((512,), torch.uint8))

    manager.unlock()
    (grown,) = manager.get_simultaneous(((512,), torch.uint8))
    assert grown.numel() == 512


def test_workspace_lane_validation(monkeypatch) -> None:
    monkeypatch.setattr(workspace, "dbo_current_ubatch_id", lambda: 0)
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=1)

    with (
        pytest.raises(ValueError, match="non-negative"),
        workspace.use_workspace_lane(-1),
    ):
        pass

    with (
        workspace.use_workspace_lane(1),
        pytest.raises(RuntimeError, match="is not configured"),
    ):
        manager.get_simultaneous(((1,), torch.uint8))

    with pytest.raises(ValueError, match="at least one"):
        workspace.WorkspaceManager(torch.device("cpu"), num_lanes=0)


def test_retained_gather_survives_only_disjoint_scratch() -> None:
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    manager.get_simultaneous(((1024,), torch.uint8))
    key = ("kv-source", (0, 2, 32, 40))
    shape = (2, 65)
    view, intact = manager.get_retained(key, shape, torch.bfloat16)
    assert not intact
    view.fill_(42)
    with workspace.use_workspace_lane(1):
        _, intact = manager.get_retained(key, shape, torch.bfloat16)
        assert not intact
    manager.get_simultaneous(((512,), torch.uint8))[0].zero_()
    reused, intact = manager.get_retained(key, shape, torch.bfloat16)
    assert intact and torch.all(reused == 42)
    # Same byte size with a different shape or dtype must miss.
    assert not manager.get_retained(key, (1, 130), torch.bfloat16)[1]
    assert not manager.get_retained(key, (1, 130), torch.float16)[1]
    view, intact = manager.get_retained(key, shape, torch.bfloat16)
    assert not intact
    manager.get_simultaneous(((513,), torch.uint8))
    assert not manager.get_retained(key, shape, torch.bfloat16)[1]
    assert not manager.get_retained(key, (2, 66), torch.bfloat16)[1]
    assert not manager.get_retained("other-source", shape, torch.bfloat16)[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_retained_gather_excludes_captured_scratch(monkeypatch) -> None:
    # Isolate the stream-zero restoration performed by graph teardown.
    monkeypatch.setattr(torch_utils, "_current_stream_tls", threading.local())
    manager = workspace.WorkspaceManager(torch.device("cuda"))
    manager.get_simultaneous(((1024,), torch.uint8))
    manager.lock()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        manager.get_simultaneous(((512,), torch.uint8))[0].zero_()
    for size, safe in [(512, True), (513, False)]:
        view, intact = manager.get_retained("source", (size,), torch.uint8)
        assert not intact
        view.fill_(42)
        graph.replay()
        reused, intact = manager.get_retained("source", (size,), torch.uint8)
        assert intact == safe
        assert torch.all(reused == 42).item() == safe


def test_empty_views_on_fresh_workspace() -> None:
    manager = workspace.WorkspaceManager(torch.device("cpu"), num_lanes=2)
    empty, intact = manager.get_retained("kv", (0, 16), torch.bfloat16)
    assert not intact and empty.shape == (0, 16)
    with workspace.use_workspace_lane(1):
        (scratch,) = manager.get_simultaneous(((0,), torch.uint8))
        assert scratch.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph required")
def test_retained_view_written_during_capture_is_never_reused(monkeypatch) -> None:
    monkeypatch.setattr(torch_utils, "_current_stream_tls", threading.local())
    manager = workspace.WorkspaceManager(torch.device("cuda"))
    manager.get_simultaneous(((1024,), torch.uint8))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        manager.get_retained("kv", (512,), torch.uint8)[0].zero_()
    view, intact = manager.get_retained("kv", (512,), torch.uint8)
    assert not intact
    view.fill_(42)
    graph.replay()
    view, intact = manager.get_retained("kv", (512,), torch.uint8)
    assert not intact and not view.any()
