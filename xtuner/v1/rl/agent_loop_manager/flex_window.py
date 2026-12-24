"""Bounded, synchronous consumption of completed groups across N async producers.

Upgraded from Yuhang's hardcoded 16-domain `FlexWindow` to dynamically adapt to ANY
registered benchmark/harness task set (`sizes`), batch size, repeat-K, and total_steps
while remaining 100% backward-compatible with `cx16d`'s 16-domain `TARGET`.
"""

import asyncio
import math
import os
import time
from collections import Counter


# Default legacy 16-domain target (preserved for cx16d compatibility)
TARGET = {
    "lifesci_swe": 6,
    "scivis": 6,
    "scienceworld": 5,
    "sciagentgym": 6,
    "bixbench": 5,
    "qiskit_humaneval": 3,
    "compmat_bench": 2,
    "pde_agent_bench": 2,
    "astroagentbench": 1,
    "cancer-swe-envs": 3,
    "newtonbench": 7,
    "sgi": 4,
    "matagentbench": 3,
    "github-trending": 4,
    "scienceboard-lean": 2,
    "verilog-eval": 5,
}
SIZE = 64
STEPS = 15


def _headroom(q: int, num_domains: int) -> int:
    # In 16-domain runs (Yuhang cx16d), +2 per domain gives 15*2=30 backfill capacity.
    # In smaller N-domain runs (e.g. 4-8 domains), scale headroom proportionally so a single
    # slow domain never deadlocks the batch.
    return 2 if num_domains >= 12 else max(2, (q + 1) // 2)


def pending_limit(
    q: int,
    ready: int,
    num_domains: int = 16,
    *,
    pending_extra_ratio: float | None = None,
    allow_backfill: bool = True,
) -> int:
    """Limit pending groups per task, shrinking the allowance as ready groups accumulate."""
    h = _headroom(q, num_domains) if allow_backfill else 0
    if ready >= q + h:
        return 0
    extra = 1 if pending_extra_ratio is None else math.ceil(q * pending_extra_ratio)
    # Retain the ready + pending guard, allowing the requested initial window at ready=0.
    return min(q + extra, q + max(h + 3, extra) - ready)


class FlexWindow:
    def __init__(
        self,
        target: dict[str, int] | None = None,
        steps: int | None = None,
        *,
        pending_extra_ratio: float | None = None,
        no_backfill_tasks: frozenset[str] = frozenset(),
        require_final_coverage: bool = True,
    ):
        self.pending_extra_ratio = pending_extra_ratio
        self.no_backfill_tasks = no_backfill_tasks
        self.require_final_coverage = require_final_coverage
        self.step = 0
        self.target: dict[str, int] | None = dict(target) if target else None
        self.size: int = sum(self.target.values()) if self.target else SIZE
        self.steps: int = int(steps or os.environ.get("TOTAL_TRAIN_STEPS", str(STEPS)))
        self.used: dict[str, int] = dict.fromkeys(self.target or TARGET, 0)
        self.missed: dict[str, int] = dict.fromkeys(self.target or TARGET, 0)

    def _bind_target(self, sizes: dict[str, int]) -> None:
        if self.target is None:
            self.target = {str(k): int(v) for k, v in sizes.items()}
            self.size = sum(self.target.values())
            self.used = dict.fromkeys(self.target, 0)
            self.missed = dict.fromkeys(self.target, 0)

    def snapshot(self) -> dict:
        tgt = self.target or dict(TARGET)
        return dict(step=self.step, used=dict(self.used), missed=dict(self.missed), target=dict(tgt), steps=self.steps)

    def _batch_cap(self, name: str, q: int) -> int:
        if name in self.no_backfill_tasks:
            return q
        return q + _headroom(q, len(self.target or TARGET))

    def restore(self, state) -> None:
        if not isinstance(state, dict) or not isinstance(state.get("target"), dict) or not state["target"]:
            raise ValueError("Flex quota checkpoint is missing or incompatible")
        tgt = {str(k): int(v) for k, v in state["target"].items()}
        if self.target is not None and self.target != tgt:
            raise ValueError(f"Flex quota checkpoint target mismatch: {tgt} != {self.target}")
        self.target = tgt
        self.size = sum(tgt.values())
        self.steps = int(state.get("steps") or self.steps)
        step, used, missed = state["step"], state["used"], state["missed"]
        if type(step) is not int or not 0 <= step <= self.steps or set(used) != set(tgt) or set(missed) != set(tgt):
            raise ValueError("Invalid flex quota checkpoint")
        for name, q in tgt.items():
            if (
                type(used[name]) is not int
                or type(missed[name]) is not int
                or not 0 <= missed[name] <= step
                or not 0 <= used[name] <= (step - missed[name]) * self._batch_cap(name, q)
                or (used[name] == 0) != (missed[name] == step)
            ):
                raise ValueError("Invalid domain counters")
        if sum(used.values()) != step * self.size or (
            self.require_final_coverage and step == self.steps and not all(used.values())
        ):
            raise ValueError("Invalid accumulated batch size or coverage")
        self.step, self.used, self.missed = step, dict(used), dict(missed)

    def allocate(self, ready: dict[str, int]) -> dict[str, int] | None:
        tgt = self.target or TARGET
        size = self.size
        # 关闭全程覆盖要求时，末步沿用普通补位规则，仍须凑齐整批。
        if (
            self.require_final_coverage
            and self.step == self.steps - 1
            and any(not self.used[n] and not ready[n] for n in tgt)
        ):
            return None
        cap = {n: min(ready[n], self._batch_cap(n, q)) for n, q in tgt.items()}
        if sum(cap.values()) < size:
            return None
        take = {n: min(ready[n], q) for n, q in tgt.items()}
        for _ in range(size - sum(take.values())):
            eligible = (n for n in tgt if take[n] < cap[n])
            name = min(eligible, key=lambda n: (self.used[n] + take[n]) / max(1, tgt[n]))
            take[name] += 1
        return take

    async def fill(self, runners, contexts, replay, sizes, step, logger):
        self._bind_target(sizes)
        assert self.target is not None
        if {k: int(v) for k, v in sizes.items()} != self.target or step != self.step + 1 or step > self.steps:
            raise ValueError(
                f"Unexpected flex schedule step={step} after={self.step}, sizes={sizes}, expected={self.target}"
            )
        strategies = {t.task_name: t.produce_strategy for t in runners}
        next_log = 0.0
        while True:
            for strategy in strategies.values():
                await strategy.reap_flex()
            ready = {n: await contexts[n].completed_count() for n in self.target}
            take = self.allocate(ready)
            if time.monotonic() >= next_log or take is not None:
                pending = {n: strategies[n].pending_task_count() for n in self.target}
                logger.info(f"FlexWindow step={step} ready={ready} pending={pending} allocation={take}")
                next_log = time.monotonic() + 60
            if take is not None:
                if await replay.is_ready(take):
                    return take
            for n, q in self.target.items():
                limit = pending_limit(
                    q,
                    ready[n],
                    len(self.target),
                    pending_extra_ratio=self.pending_extra_ratio,
                    allow_backfill=n not in self.no_backfill_tasks,
                )
                await strategies[n].refill_flex(contexts[n], limit)
            await asyncio.sleep(0.5)

    def record(self, take, groups, logger):
        assert self.target is not None
        actual = Counter()
        unique = set()
        for group in groups:
            keys = {(s.task_name, s.group_id) for s in group}
            if len(keys) != 1 or not group:
                raise RuntimeError("Expected a complete single-group rollout")
            key = next(iter(keys))
            unique.add(key)
            actual[key[0]] += 1
        if len(unique) != self.size or len(groups) != self.size or actual != Counter(take):
            raise RuntimeError(f"Flex delivery mismatch: {actual} expected {take}")
        self.step += 1
        for n, count in take.items():
            self.used[n] += count
            self.missed[n] = 0 if count else self.missed[n] + 1
            if self.missed[n] >= 3:
                logger.warning(f"FlexWindow no valid groups consumed domain={n} consecutive={self.missed[n]}")
        filled = sum(max(0, take[n] - q) for n, q in self.target.items())
        logger.info(f"FlexWindow committed step={self.step} groups={take} backfill={filled} cumulative={self.used}")
