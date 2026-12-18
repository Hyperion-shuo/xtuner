"""Bounded, synchronous consumption of completed K4 groups across sixteen async producers."""
import asyncio
import time
from collections import Counter

TARGET = {"lifesci_swe": 6, "scivis": 6, "scienceworld": 5, "sciagentgym": 6, "bixbench": 5, "qiskit_humaneval": 3, "compmat_bench": 2, "pde_agent_bench": 2, "astroagentbench": 1, "cancer-swe-envs": 3, "newtonbench": 7, "sgi": 4, "matagentbench": 3, "github-trending": 4, "scienceboard-lean": 2, "verilog-eval": 5}
SIZE = 64
STEPS = 15


def pending_limit(q, ready):
    return 0 if ready >= q + 2 else min(q + 1, q + 5 - ready)


class FlexWindow:
    def __init__(self):
        self.step = 0
        self.used = dict.fromkeys(TARGET, 0)
        self.missed = dict.fromkeys(TARGET, 0)

    def snapshot(self):
        return dict(step=self.step, used=dict(self.used), missed=dict(self.missed), target=dict(TARGET))

    def restore(self, state):
        if not isinstance(state, dict) or state.get("target") != TARGET:
            raise ValueError("Flex quota checkpoint is missing or incompatible")
        step, used, missed = state["step"], state["used"], state["missed"]
        if type(step) is not int or not 0 <= step <= STEPS or set(used) != set(TARGET) or set(missed) != set(TARGET):
            raise ValueError("Invalid flex quota checkpoint")
        for name, q in TARGET.items():
            if (type(used[name]) is not int or type(missed[name]) is not int
                    or not 0 <= missed[name] <= step or not 0 <= used[name] <= (step - missed[name]) * (q + 2)
                    or (used[name] == 0) != (missed[name] == step)):
                raise ValueError("Invalid domain counters")
        if sum(used.values()) != step * SIZE or (step == STEPS and not all(used.values())):
            raise ValueError("Invalid accumulated batch size or coverage")
        self.step, self.used, self.missed = step, dict(used), dict(missed)

    def allocate(self, ready):
        # The last batch must cover any domain still absent from the run.
        if self.step == STEPS - 1 and any(not self.used[n] and not ready[n] for n in TARGET):
            return None
        cap = {n: min(ready[n], q + 2) for n, q in TARGET.items()}
        if sum(cap.values()) < SIZE:
            return None
        take = {n: min(ready[n], q) for n, q in TARGET.items()}
        for _ in range(SIZE - sum(take.values())):
            eligible = (n for n in TARGET if take[n] < cap[n])
            # Max relative deficit. The common (step+1) term cancels.
            name = min(eligible, key=lambda n: (self.used[n] + take[n]) / TARGET[n])
            take[name] += 1
        return take

    async def fill(self, runners, contexts, replay, sizes, step, logger):
        if sizes != TARGET or step != self.step + 1 or step > STEPS:
            raise ValueError(f"Unexpected flex schedule step={step} after={self.step}, sizes={sizes}")
        strategies = {t.task_name: t.produce_strategy for t in runners}
        next_log = 0.0
        while True:
            # The producer already delivered each group once. Reap its task, never reinsert its result.
            for strategy in strategies.values():
                await strategy.reap_flex()
            ready = {n: await contexts[n].completed_count() for n in TARGET}
            take = self.allocate(ready)
            if time.monotonic() >= next_log or take is not None:
                pending = {n: strategies[n].pending_task_count() for n in TARGET}
                logger.info(f"Flex16 step={step} ready={ready} pending={pending} allocation={take}")
                next_log = time.monotonic() + 60
            if take is not None:
                # This manager is the only consumer. Other live tasks can only add completed groups.
                if await replay.is_ready(take):
                    return take
            for n, q in TARGET.items():
                await strategies[n].refill_flex(contexts[n], pending_limit(q, ready[n]))
            await asyncio.sleep(0.5)

    def record(self, take, groups, logger):
        actual = Counter()
        unique = set()
        for group in groups:
            keys = {(s.task_name, s.group_id) for s in group}
            if len(keys) != 1 or len({s.rollout_id for s in group}) != 4:
                raise RuntimeError("Expected a complete K4 group (possibly multi-segment)")
            key = next(iter(keys))
            unique.add(key)
            actual[key[0]] += 1
        if len(unique) != SIZE or len(groups) != SIZE or actual != Counter(take):
            raise RuntimeError(f"Flex delivery mismatch: {actual} expected {take}")
        self.step += 1
        for n, count in take.items():
            self.used[n] += count
            self.missed[n] = 0 if count else self.missed[n] + 1
            if self.missed[n] >= 3:
                logger.warning(f"Flex16 no valid groups consumed domain={n} consecutive={self.missed[n]}")
        filled = sum(max(0, take[n] - q) for n, q in TARGET.items())
        logger.info(f"Flex16 committed step={self.step} groups={take} backfill={filled} cumulative={self.used}")

