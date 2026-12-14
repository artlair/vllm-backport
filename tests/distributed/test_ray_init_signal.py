# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import signal
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import Mock

import pytest

from vllm.v1.executor import ray_utils


def _overwrite_sigterm_during_init(
    address: str, *, fails: bool, replacement: object = signal.SIG_IGN
) -> None:
    signal.signal(signal.SIGTERM, replacement)
    if fails:
        raise ConnectionError(address)


@pytest.mark.parametrize("fails", [False, True])
def test_init_ray_restores_sigterm(monkeypatch, fails):
    ray = Mock()
    ray.init.side_effect = partial(_overwrite_sigterm_during_init, fails=fails)
    monkeypatch.setattr(ray_utils, "ray", ray)
    original = signal.getsignal(signal.SIGTERM)
    handler = Mock()
    try:
        signal.signal(signal.SIGTERM, handler)
        if fails:
            with pytest.raises(ConnectionError):
                ray_utils.init_ray("auto")
        else:
            ray_utils.init_ray("auto")
        assert signal.getsignal(signal.SIGTERM) is handler
        ray.init.assert_called_once_with("auto")
    finally:
        signal.signal(signal.SIGTERM, original)


def test_init_ray_keeps_ray_handler_when_sigterm_not_callable(monkeypatch):
    ray_handler = Mock()
    ray = Mock()
    ray.init.side_effect = partial(
        _overwrite_sigterm_during_init, fails=False, replacement=ray_handler
    )
    monkeypatch.setattr(ray_utils, "ray", ray)
    original = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        ray_utils.init_ray("auto")
        assert signal.getsignal(signal.SIGTERM) is ray_handler
    finally:
        signal.signal(signal.SIGTERM, original)


def test_init_ray_in_worker_thread(monkeypatch):
    ray = Mock()
    monkeypatch.setattr(ray_utils, "ray", ray)
    original = signal.getsignal(signal.SIGTERM)
    handler = Mock()
    try:
        # Install a callable handler on the main thread so the worker thread
        # would raise ValueError if it tried to call signal.signal().
        signal.signal(signal.SIGTERM, handler)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(ray_utils.init_ray, address="auto").result()
        assert signal.getsignal(signal.SIGTERM) is handler
        ray.init.assert_called_once_with(address="auto")
    finally:
        signal.signal(signal.SIGTERM, original)
