"""Exercise task refill and batch allocation separately, without Ray workers."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig, TaskSpecConfig
from xtuner.v1.rl.agent_loop_manager.flex_window import FlexWindow, pending_limit


def test_default_and_science_limits():
    quotas = [2] * 10 + [3] * 9 + [4] * 3 + [5]
    assert sum(quotas) == 64
    assert sum(pending_limit(q, 0, len(quotas)) for q in quotas) == 87
    limits = [pending_limit(q, 0, len(quotas), pending_extra_ratio=1.0) for q in quotas]
    assert limits == [2 * q for q in quotas]
    assert sum(limits) == 128
    assert pending_limit(3, 0, pending_extra_ratio=0.5) == 5
    assert pending_limit(3, 0, pending_extra_ratio=0) == 3
    assert pending_limit(3, 3, pending_extra_ratio=1.0) == 5
    assert pending_limit(3, 5, pending_extra_ratio=1.0) == 0
    assert pending_limit(8, 10, 4) == 5


def test_pending_ratio_keeps_backfill_unchanged():
    quotas = {f"task{i}": 3 for i in range(12)}
    ready = dict(quotas, task0=6, task1=0)
    # One fast task cannot cover all three missing groups, even with +100% pending.
    window = FlexWindow(quotas, pending_extra_ratio=1.0)
    assert window.allocate(ready) is None
    ready["task1"] = 1
    assert window.allocate(ready) == dict(ready, task0=5)


def test_small_task_can_supply_its_quota_but_not_backfill():
    quotas = {"small": 1, "normal": 2, "slow": 1}
    window = FlexWindow(quotas, steps=50, no_backfill_tasks=frozenset({"small"}))
    assert window.allocate({"small": 3, "normal": 2, "slow": 0}) is None
    assert window.allocate({"small": 3, "normal": 3, "slow": 0}) == {"small": 1, "normal": 3, "slow": 0}
    assert window.allocate({"small": 0, "normal": 3, "slow": 1}) == {"small": 0, "normal": 3, "slow": 1}
    state = window.snapshot()
    state.update(step=1, used=quotas)
    window.restore(state)
    state["used"] = {"small": 2, "normal": 1, "slow": 1}
    with pytest.raises(ValueError, match="Invalid domain counters"):
        window.restore(state)


def test_manager_uses_filtered_prompt_count_and_stops_refilling_at_quota():
    tasks = []
    for name, count in (("small", 19), ("normal", 20)):
        tasks.append(
            TaskSpecConfig.model_construct(
                task_name=name,
                agent_loop_config=Mock(),
                sampler_config=Mock(build=Mock(return_value=range(count))),
                produce_strategy_config=Mock(tail_batch_trigger_size=-1),
            )
        )
    cfg = AgentLoopManagerConfig(tasks=tasks, flex_pending_extra_ratio=1.75, flex_min_backfill_questions=20)
    manager = cfg.build(rollout_controller=Mock(), tokenizer=Mock(), replay_buffer=Mock())
    assert manager._flex.no_backfill_tasks == {"small"}
    for runner in manager.task_runners:
        runner.produce_strategy.reap_flex = AsyncMock()
        runner.produce_strategy.refill_flex = AsyncMock()
    contexts = {
        "small": SimpleNamespace(completed_count=AsyncMock(side_effect=[1, 3])),
        "normal": SimpleNamespace(completed_count=AsyncMock(side_effect=[0, 1])),
    }
    sizes = {"small": 1, "normal": 1}
    take = asyncio.run(manager._flex.fill(manager.task_runners, contexts, AsyncMock(), sizes, 1, Mock()))
    assert take == sizes
    manager.task_runners[0].produce_strategy.refill_flex.assert_awaited_once_with(contexts["small"], 0)
    manager.task_runners[1].produce_strategy.refill_flex.assert_awaited_once_with(contexts["normal"], 3)


def test_manager_refills_with_configured_limit():
    task = TaskSpecConfig.model_construct(
        task_name="science",
        agent_loop_config=Mock(),
        sampler_config=Mock(),
        produce_strategy_config=Mock(tail_batch_trigger_size=-1),
    )
    cfg = AgentLoopManagerConfig(tasks=task, flex_pending_extra_ratio=1.0)
    manager = cfg.build(rollout_controller=Mock(), tokenizer=Mock(), replay_buffer=Mock())
    strategy = manager.task_runners[0].produce_strategy
    strategy.reap_flex = AsyncMock()
    strategy.refill_flex = AsyncMock()
    ctx = SimpleNamespace(completed_count=AsyncMock(side_effect=[0, 3]))
    sizes = {"science": 3}
    take = asyncio.run(manager._flex.fill(manager.task_runners, {"science": ctx}, AsyncMock(), sizes, 1, Mock()))
    strategy.refill_flex.assert_awaited_once_with(ctx, 6)
    assert take == sizes


@pytest.mark.parametrize("ratio", [-1, float("inf"), float("nan")])
def test_reject_invalid_ratio(ratio):
    with pytest.raises(ValueError, match="flex_pending_extra_ratio"):
        AgentLoopManagerConfig(tasks=[], flex_pending_extra_ratio=ratio)
