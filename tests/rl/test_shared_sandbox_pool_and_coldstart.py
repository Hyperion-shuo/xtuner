"""Unit tests for P0 resource/ratio chain, unified quota-aware shared sandbox pool, and cold-start optimizations."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate, QuotaSnapshot
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import HBoxClient, _format_k8s_resources
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime, _read_bundle_bytes
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec, TaskInput, TrialConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TrialAgentLoopConfig,
    _SharedFixedGate,
    _get_or_create_shared_pool,
)


def test_resource_spec_float_cpu_ratio_and_override():
    spec = ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4)
    assert spec.cpus == 0.5
    assert spec.memory_mb == 1024
    assert spec.ratio == 4
    assert spec.to_dict() == {"cpus": 0.5, "memory_mb": 1024, "storage_mb": None, "ratio": 4}
    assert _format_k8s_resources(spec) == {"cpu": "0.5", "memory": "1024Mi"}
    assert _format_k8s_resources(ResourceSpec(cpus=2.0, memory_mb=4096)) == {"cpu": "2", "memory": "4096Mi"}

    with pytest.raises(Exception):
        ResourceSpec(cpus=True)
    with pytest.raises(Exception):
        ResourceSpec(ratio=False)
    with pytest.raises(Exception):
        ResourceSpec(ratio=0)

    class DummyCfg(TrialConfig):
        default_resources: ResourceSpec | None = ResourceSpec(cpus=2, memory_mb=4096)
        def build(self, ctx):
            raise NotImplementedError

    cfg = DummyCfg(resource_override=ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4))
    stale_row = TaskInput.from_dict(
        {
            "key": ["gdp", "1"],
            "instruction": "solve",
            "data": {},
            "resources": {"cpus": 2, "memory_mb": 4096},
        }
    )
    resolved = cfg.resolve_task_resources(stale_row.resources)
    assert resolved == ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4)
    assert cfg.apply_resource_override(ResourceSpec(cpus=4, memory_mb=8192)) == ResourceSpec(
        cpus=0.5, memory_mb=1024, ratio=4
    )


def test_hbox_client_create_sends_float_cpu_ratio_and_task_label(tmp_path):
    async def _run():
        cred = tmp_path / "cred.json"
        cred.write_text('{"access_key_id": "ak", "secret_key": "sk"}')
        cfg = SandboxConfig(
            backend="opensandbox",
            platform="hbox",
            endpoint="https://hbox.example.com",
            project="ailab-llmmultimodal",
            credential_file=str(cred),
            default_ratio=4,
            task_label="crg-hv4-test",
        )
        captured: dict = {}

        async def fake_req(method, path, *, timeout, json_body=None, **kwargs):
            captured["method"] = method
            captured["path"] = path
            captured["body"] = json_body
            return httpx.Response(
                200,
                json={"id": "sbx-ratio4", "accessToken": "sat-tok"},
                request=httpx.Request(method, "https://hbox.example.com" + path),
            )

        client = HBoxClient(cfg, session_id="sid-123")
        client._req = fake_req  # type: ignore[method-assign]
        try:
            res = await client.create(
                image="img:v1",
                ports=(),
                resources=ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4),
                ttl=3600,
                token="tok",
                op_id="op-1",
                timeout=10.0,
            )
            assert res == ("sbx-ratio4", "")
            assert captured["body"]["resources"] == {"cpu": "0.5", "memory": "1024Mi"}
            assert captured["body"]["ratio"] == 4
            assert captured["body"]["metadata"]["task"] == "crg-hv4-test"
            assert captured["body"]["metadata"]["purpose"] == "agent-rl-sid-123"
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_adaptive_gate_shared_quota_pacing_fairness_and_work_stealing():
    async def _run():
        import time as _time

        polls = 0
        now_t = _time.time()

        async def probe():
            nonlocal polls, now_t
            polls += 1
            now_t += 0.1
            return QuotaSnapshot(at=now_t, free=(50.0, 100.0, 100.0), hbox=False)

        gate = AdaptiveConcurrencyGate(
            maximum=4,
            cost=(0.5, 1.0, 1),
            probe=probe,
            ramp_step=4,
            allocate_interval_s=0.03,
        )

        grant_times: list[float] = []
        grant_order: list[str] = []
        active_by_task: dict[str, int] = {"fast": 0, "slow": 0}
        max_by_task: dict[str, int] = {"fast": 0, "slow": 0}
        active_global = 0
        max_global = 0

        async def worker(task_id: str, weight: float, hold: float):
            nonlocal active_global, max_global
            async with gate.acquire(task_id=task_id, weight=weight):
                grant_times.append(asyncio.get_running_loop().time())
                grant_order.append(task_id)
                active_global += 1
                max_global = max(max_global, active_global)
                active_by_task[task_id] += 1
                max_by_task[task_id] = max(max_by_task[task_id], active_by_task[task_id])
                try:
                    await asyncio.sleep(hold)
                finally:
                    active_global -= 1
                    active_by_task[task_id] -= 1

        # Enqueue 2 fast + 6 slow simultaneously: fairness ensures both tasks get early slots,
        # pacing spaces consecutive grants, and once fast finishes slow borrows all 4 slots.
        tasks = [asyncio.create_task(worker("fast", 1.0, 0.04)) for _ in range(2)]
        tasks += [asyncio.create_task(worker("slow", 1.0, 0.14)) for _ in range(6)]
        await asyncio.gather(*tasks)

        assert polls == 1
        assert max_global == 4
        assert max_by_task["slow"] == 4  # full idle work-stealing after fast finishes
        # Both tasks appeared in the first 2 grants (starvation-free)
        assert set(grant_order[:2]) == {"fast", "slow"}
        # Consecutive grants respected allocate_interval_s (~0.03s)
        deltas = [b - a for a, b in zip(grant_times, grant_times[1:])]
        assert min(deltas[:3]) >= 0.02

    asyncio.run(_run())


def test_shared_pool_registry_unifies_adaptive_gate_and_rejects_conflicts(tmp_path):
    async def _run():
        import logging
        from mini_agent import SequenceLimits

        class AdaptiveDummyTrial(TrialConfig):
            cost_cpu: float = 0.5

            def build_admission_gate(self, max_samples: int):
                async def probe():
                    return QuotaSnapshot(at=1000.0, free=(200.0, 400.0, 400.0), hbox=True)

                return AdaptiveConcurrencyGate(max_samples, (self.cost_cpu, 1.0, 1), probe)

            def build(self, ctx):
                raise NotImplementedError

        def make_cfg(pool: str, *, limit: int = 16, cost_cpu: float = 0.5, interval: float = 0.35, ramp: int = 64):
            return TrialAgentLoopConfig(
                hf_checkpoint="/tmp/fake",
                trial_cfg=AdaptiveDummyTrial(cost_cpu=cost_cpu),
                model_name="m",
                model_url="http://127.0.0.1:8000",
                work_dir=tmp_path,
                limits=SequenceLimits(4096, 4096, 1024),
                max_concurrent_samples=limit,
                shared_concurrency_pool=pool,
                shared_concurrency_limit=limit,
                shared_concurrency_task_id="t1",
                shared_concurrency_weight=1.5,
                shared_allocate_interval_s=interval,
                shared_ramp_step=ramp,
            )

        logger = logging.getLogger("test_shared_pool")
        g1 = _get_or_create_shared_pool(make_cfg("unified_p"), logger)
        g2 = _get_or_create_shared_pool(make_cfg("unified_p"), logger)
        assert isinstance(g1, AdaptiveConcurrencyGate)
        assert g1 is g2
        assert g1.allocate_interval_s == 0.35
        assert g1.ramp_step == 64

        with pytest.raises(ValueError, match="Conflicting shared pool config"):
            _get_or_create_shared_pool(make_cfg("unified_p", limit=32), logger)
        with pytest.raises(ValueError, match="Conflicting shared pool config"):
            _get_or_create_shared_pool(make_cfg("unified_p", cost_cpu=2.0), logger)
        with pytest.raises(ValueError, match="Conflicting shared pool config"):
            _get_or_create_shared_pool(make_cfg("unified_p", interval=0.1), logger)

    asyncio.run(_run())


def test_shared_fixed_gate_work_stealing_and_fairness():
    async def _run():
        gate = _SharedFixedGate(3)
        active_global = 0
        max_global = 0
        active_b = 0
        max_b = 0
        order: list[str] = []
        release_blockers = asyncio.Event()
        blockers_ready = asyncio.Event()
        held = 0

        async def blocker():
            nonlocal held
            async with gate.acquire(task_id="init", weight=1.0):
                held += 1
                if held == 3:
                    blockers_ready.set()
                await release_blockers.wait()

        async def worker(kind: str, hold: float):
            nonlocal active_global, max_global, active_b, max_b
            async with gate.acquire(task_id=kind, weight=1.0):
                order.append(kind)
                active_global += 1
                max_global = max(max_global, active_global)
                if kind == "b":
                    active_b += 1
                    max_b = max(max_b, active_b)
                try:
                    await asyncio.sleep(hold)
                finally:
                    active_global -= 1
                    if kind == "b":
                        active_b -= 1

        b_tasks = [asyncio.create_task(blocker()) for _ in range(3)]
        await blockers_ready.wait()
        # Enqueue both task "a" and task "b" waiters while the gate is full so fairness is tested under contention.
        tasks = [asyncio.create_task(worker("a", 0.02)) for _ in range(2)]
        tasks += [asyncio.create_task(worker("b", 0.06)) for _ in range(6)]
        await asyncio.sleep(0.01)
        release_blockers.set()
        await asyncio.gather(*b_tasks, *tasks)
        assert max_global == 3
        assert max_b == 3
        assert set(order[:2]) == {"a", "b"}

    asyncio.run(_run())


def test_trial_agent_loop_config_validates_shared_pool_fields(tmp_path):
    from mini_agent import SequenceLimits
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
    with pytest.raises(ValueError, match="shared_concurrency_limit"):
        TrialAgentLoopConfig(**base_kwargs, shared_concurrency_pool="p1")

    with pytest.raises(ValueError, match="local TrialAgentLoop"):
        TrialAgentLoopConfig(
            **base_kwargs,
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
            shared_concurrency_pool="p1",
            shared_concurrency_limit=8,
        )

    cfg = TrialAgentLoopConfig(
        **base_kwargs,
        shared_concurrency_pool="p1",
        shared_concurrency_limit=8,
        shared_concurrency_task_id="gdp_pdf",
        shared_concurrency_weight=1.6,
        shared_allocate_interval_s=0.35,
        shared_ramp_step=64,
    )
    assert cfg.shared_concurrency_pool == "p1"
    assert cfg.shared_concurrency_limit == 8
    assert cfg.shared_allocate_interval_s == 0.35
    assert cfg.shared_ramp_step == 64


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


def test_sandbox_trial_use_overlaps_prepare_and_preinstall_and_overrides_box_resources():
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

        class DummyCfg(TrialConfig):
            runtime_mount: None = None

            def build(self, ctx):
                raise NotImplementedError

        trial.cfg = DummyCfg(resource_override=ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4))
        trial._spec = SimpleNamespace(
            sandboxes={"main": {"image": "img:latest", "resources": {"cpus": 2, "memory_mb": 4096}}},
            prepare={"main": {"workspace": "/workspace"}},
            services=[],
            run_agent={"sandbox": "main"},
        )

        res_handle, ws = await trial._use("main", rt)
        assert res_handle is handle
        assert ws.path == "/workspace"
        assert set(events[:2]) == {"prepare_start", "preinstall_start"}
        assert rt.acquire.await_args.kwargs["resources"] == ResourceSpec(cpus=0.5, memory_mb=1024, ratio=4)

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
        assert await rt.preinstall_runtime(h1) is None
        assert await rt.preinstall_runtime(h2) is None
        assert rt._unpack_bundle.await_count == 2

    asyncio.run(_run())
