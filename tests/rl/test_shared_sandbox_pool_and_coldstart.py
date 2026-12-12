"""Unit tests for shared multi-task sandbox concurrency pool and sandbox cold-start optimizations."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime, _read_bundle_bytes
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TrialAgentLoopConfig,
    _get_shared_semaphore,
)


def test_shared_semaphore_enforces_global_cap_and_work_stealing():
    async def _run():
        shared_limit = 3
        active_global = 0
        max_global = 0
        active_a = 0
        max_a = 0
        active_b = 0
        max_b = 0

        per_a = asyncio.Semaphore(2)
        per_b = asyncio.Semaphore(3)
        pool = "test_pool_work_stealing"

        async def worker(kind: str, hold: float):
            nonlocal active_global, max_global, active_a, max_a, active_b, max_b
            per_sem = per_a if kind == "a" else per_b
            async with per_sem:
                async with _get_shared_semaphore(pool, shared_limit):
                    active_global += 1
                    max_global = max(max_global, active_global)
                    if kind == "a":
                        active_a += 1
                        max_a = max(max_a, active_a)
                    else:
                        active_b += 1
                        max_b = max(max_b, active_b)
                    try:
                        await asyncio.sleep(hold)
                    finally:
                        active_global -= 1
                        if kind == "a":
                            active_a -= 1
                        else:
                            active_b -= 1

        # Task A finishes quickly (2 caps); Task B should steal all 3 slots once A completes.
        tasks = [asyncio.create_task(worker("a", 0.02)) for _ in range(2)]
        tasks += [asyncio.create_task(worker("b", 0.05)) for _ in range(6)]
        await asyncio.gather(*tasks)

        assert max_global == 3
        assert max_a <= 2
        assert max_b == 3

    asyncio.run(_run())


def test_shared_semaphore_conflicting_limit_raises():
    async def _run():
        _get_shared_semaphore("conflict_pool", 4)
        with pytest.raises(ValueError, match="Conflicting shared_concurrency_limit"):
            _get_shared_semaphore("conflict_pool", 8)

    asyncio.run(_run())


def test_trial_agent_loop_config_validates_shared_pool_fields(tmp_path):
    from mini_agent import SequenceLimits
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialConfig
    from xtuner.v1.rl.utils.ray_cpu_worker import CPUResourcesConfig

    class DummyTrialCfg(TrialConfig):
        def build(self, ctx):
            raise NotImplementedError

    base_kwargs = dict(
        hf_checkpoint="/tmp/fake",
        trial_cfg=DummyTrialCfg(),
        model_name="m",
        model_url="http://127.0.0.1:8000",
        work_dir=tmp_path,
        limits=SequenceLimits(4096, 4096, 1024),
        max_concurrent_samples=4,
    )
    # Missing shared_concurrency_limit
    with pytest.raises(ValueError, match="shared_concurrency_limit"):
        TrialAgentLoopConfig(**base_kwargs, shared_concurrency_pool="p1")

    # Non-local cpu_resources rejected
    with pytest.raises(ValueError, match="local TrialAgentLoop"):
        TrialAgentLoopConfig(
            **base_kwargs,
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
            shared_concurrency_pool="p1",
            shared_concurrency_limit=8,
        )

    # Valid config accepted
    cfg = TrialAgentLoopConfig(**base_kwargs, shared_concurrency_pool="p1", shared_concurrency_limit=8)
    assert cfg.shared_concurrency_pool == "p1"
    assert cfg.shared_concurrency_limit == 8


def test_read_bundle_bytes_node_local_cache(tmp_path, monkeypatch):
    import xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime as rt_mod

    monkeypatch.setattr(rt_mod, "_NODE_CACHE_MIN_BYTES", 16)
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CRG_RUNTIME_CACHE_DIR", str(cache_dir))

    archive = tmp_path / "runtime-test.tar.gz"
    payload = b"0123456789abcdef" * 4
    archive.write_bytes(payload)

    got1 = _read_bundle_bytes(str(archive))
    assert got1 == payload
    cached_files = list(cache_dir.glob("*runtime-test.tar.gz"))
    assert len(cached_files) == 1
    assert cached_files[0].read_bytes() == payload

    got2 = _read_bundle_bytes(str(archive))
    assert got2 == payload


def test_sandbox_trial_use_overlaps_prepare_and_preinstall_runtime():
    async def _run():
        events: list[str] = []

        async def fake_prepare(*args, **kwargs):
            events.append("prepare_start")
            await asyncio.sleep(0.04)
            events.append("prepare_end")
            return SimpleNamespace(resource=handle, path="/workspace")

        async def fake_preinstall(res):
            events.append("preinstall_start")
            await asyncio.sleep(0.04)
            events.append("preinstall_end")
            return None

        handle = SimpleNamespace(id="sbx-1", name="main")
        rt = SimpleNamespace(
            harness=SimpleNamespace(runtime_archive="/tmp/rt.tar.gz"),
            acquire=AsyncMock(return_value=handle),
            prepare=fake_prepare,
            preinstall_runtime=fake_preinstall,
        )
        trial = object.__new__(SandboxTrial)
        trial._opened = {}
        trial._services = {}
        trial._spec = SimpleNamespace(
            sandboxes={"main": {"image": "img:latest"}},
            prepare={"main": {"workspace": "/workspace"}},
            services=[],
            run_agent={"sandbox": "main"},
        )

        res_handle, ws = await trial._use("main", rt)
        assert res_handle is handle
        assert ws.path == "/workspace"
        # Both must have started before either ended (true overlap).
        assert set(events[:2]) == {"prepare_start", "preinstall_start"}

    asyncio.run(_run())


def test_preinstall_runtime_idempotent_per_sandbox_handle():
    async def _run():
        rt = object.__new__(SandboxRuntime)
        rt.harness = SimpleNamespace(runtime_archive="/tmp/rt.tar.gz", runtime_dir="/opt/rt")
        rt._installed_runtimes = set()
        rt._unpack_bundle = AsyncMock(return_value=None)

        h1 = SimpleNamespace(id="sbx-1")
        h2 = SimpleNamespace(id="sbx-2")
        assert await rt.preinstall_runtime(h1) is None
        assert await rt.preinstall_runtime(h1) is None  # skipped
        assert await rt.preinstall_runtime(h2) is None
        assert rt._unpack_bundle.await_count == 2

    asyncio.run(_run())
