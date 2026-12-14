# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import signal
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from vllm.v1.executor import ray_utils


@pytest.mark.parametrize("fails", [False, True])
def test_init_ray_restores_sigterm(monkeypatch, fails):
    ray = Mock()
    monkeypatch.setattr(ray_utils, "ray", ray)
    original = signal.getsignal(signal.SIGTERM)
    handler = Mock()

    def init(address):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if fails:
            raise ConnectionError(address)

    ray.init.side_effect = init
    try:
        signal.signal(signal.SIGTERM, handler)
        if fails:
            with pytest.raises(ConnectionError):
                ray_utils.init_ray("auto")
        else:
            ray_utils.init_ray("auto")
        assert signal.getsignal(signal.SIGTERM) is handler
    finally:
        signal.signal(signal.SIGTERM, original)


def test_init_ray_in_worker_thread(monkeypatch):
    ray = Mock()
    monkeypatch.setattr(ray_utils, "ray", ray)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(ray_utils.init_ray, address="auto").result()
    ray.init.assert_called_once_with(address="auto")
