"""Fair selection under contention in the shared sandbox pool."""

import asyncio

import pytest

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate, FairWaitQueue
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import _SharedFixedGate


def test_one_selection_for_a_wave_of_waiters():
    lookups = 0

    class TaskId(str):
        def __hash__(self):
            nonlocal lookups
            lookups += 1
            return super().__hash__()

    queue = FairWaitQueue()
    busy = TaskId("busy")
    assert queue.try_grant(queue.enqueue(busy, 1))
    waiting = [queue.enqueue(busy, 1) for _ in range(256)]
    last = queue.enqueue(TaskId("idle"), 1)
    lookups = 0
    # 尾部任务最优，前面所有等待者都要让出本轮名额。总查表次数应随队长线性增长。
    assert not any(queue.try_grant(entry) for entry in waiting)
    assert queue.try_grant(last)
    assert lookups <= 4 * (len(waiting) + 1)
    assert queue.try_grant(waiting[0])


def test_arrival_and_release_change_the_next_grant():
    queue = FairWaitQueue()
    assert queue.try_grant(queue.enqueue("a", 1))
    assert queue.try_grant(queue.enqueue("b", 1))
    a = queue.enqueue("a", 1)
    b = queue.enqueue("b", 2)
    assert not queue.try_grant(a)  # 1/2 优先于 1/1
    c = queue.enqueue("c", 1)
    assert queue.try_grant(c)  # 新任务无在途请求
    assert not queue.try_grant(a)
    queue.release("a")
    assert queue.try_grant(a)
    assert queue.try_grant(b)


def test_last_named_cancellation_restores_anonymous_admission():
    queue = FairWaitQueue()
    first = queue.enqueue(None, 1)
    named = queue.enqueue("named", 1)
    last = queue.enqueue(None, 1)
    assert not queue.try_grant(last)
    assert queue.discard(named)
    assert queue.try_grant(last)
    assert queue.try_grant(first)


@pytest.mark.parametrize("adaptive", [True, False])
def test_cancel_selected_waiter_wakes_earlier_waiter(adaptive):
    async def run():
        gate = AdaptiveConcurrencyGate(1, None, None) if adaptive else _SharedFixedGate(1)

        async def enter(task):
            async with gate.acquire(task_id=task):
                return task

        async with gate.acquire(task_id="a"):
            earlier = asyncio.create_task(enter("a"))
            selected = asyncio.create_task(enter("b"))
            await asyncio.sleep(0)
            assert gate.waiters == 2

        # 广播已唤醒 a 和 b。a 会先让给从未获得名额的 b，b 取消后必须立即重选。
        selected.cancel()
        with pytest.raises(asyncio.CancelledError):
            await selected
        assert await asyncio.wait_for(earlier, timeout=2) == "a"
        assert gate.waiters == gate.n == 0

    asyncio.run(run())
