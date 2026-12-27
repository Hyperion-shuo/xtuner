"""One event loop's quota admission ledger; no platform or worker
dependencies."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import floor, isfinite
from typing import cast


@dataclass(frozen=True)
class QuotaSnapshot:
    at: float
    free: tuple[float, float, float]  # CPU cores, GiB, sandbox count.
    hbox: bool = False


class QuotaUnavailable(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(eq=False)
class Ticket:
    started: float
    ended: float | None = None


@dataclass(eq=False)
class _WaitEntry:
    seq: int
    task_id: str | None
    weight: float


class FairWaitQueue:
    """Share one weighted selection across all waiters woken on the same event loop."""

    def __init__(self) -> None:
        self._wait_seq = 0
        self._grant_seq = 0
        self._entries: set[_WaitEntry] = set()
        self._named = 0
        self._selected: _WaitEntry | None = None
        self._last_grant: dict[str, int] = {}
        self.in_flight: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def _priority(self, entry: _WaitEntry) -> tuple[float, int, int]:
        task = entry.task_id or ""
        return self.in_flight.get(task, 0) / entry.weight, self._last_grant.get(task, -1), entry.seq

    def enqueue(self, task_id: str | None, weight: float) -> _WaitEntry:
        self._wait_seq += 1
        entry = _WaitEntry(self._wait_seq, task_id, float(weight))
        self._entries.add(entry)
        if task_id is not None:
            self._named += 1
        if self._selected is not None and self._priority(entry) < self._priority(self._selected):
            self._selected = entry
        return entry

    def try_grant(self, entry: _WaitEntry) -> bool:
        # 整轮唤醒共用一次选择。全部任务匿名时仍由先就绪的请求直接获得名额。
        if self._selected is None and self._named:
            self._selected = min(self._entries, key=self._priority)
        if self._selected is not None and self._selected is not entry:
            return False
        self.discard(entry)
        if entry.task_id is not None:
            self._grant_seq += 1
            self.in_flight[entry.task_id] = self.in_flight.get(entry.task_id, 0) + 1
            self._last_grant[entry.task_id] = self._grant_seq
        return True

    def discard(self, entry: _WaitEntry) -> bool:
        """Return whether removing this waiter invalidated a pending selection."""
        if entry not in self._entries:
            return False
        self._entries.remove(entry)
        if entry.task_id is not None:
            self._named -= 1
        if self._selected is not None and (self._selected is entry or not self._named):
            self._selected = None
            return True
        return False

    def release(self, task_id: str | None) -> None:
        if task_id is not None:
            self._selected = None
            self.in_flight[task_id] -= 1
            if not self.in_flight[task_id]:
                del self.in_flight[task_id]


class AdaptiveConcurrencyGate:
    def __init__(
        self,
        maximum: int,
        cost: tuple[float, float, int] | None,
        probe: Callable[[], Awaitable[QuotaSnapshot]] | None,
        *,
        mono: Callable[[], float] = time.monotonic,
        utc: Callable[[], float] = time.time,
        unseen_ttl_s: float = 180.0,
        ramp_step: int = 8,
        allocate_interval_s: float = 0.0,
        context: dict | None = None,
    ):
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
            raise ValueError("maximum must be a positive integer")
        if probe is not None and (cost is None or len(cost) != 3 or any(not isfinite(v) or v <= 0 for v in cost)):
            raise ValueError("quota admission requires three positive finite costs")
        if isinstance(ramp_step, bool) or not isinstance(ramp_step, int) or ramp_step <= 0:
            raise ValueError("ramp_step must be a positive integer")
        if isinstance(allocate_interval_s, bool) or not isfinite(allocate_interval_s) or allocate_interval_s < 0.0:
            raise ValueError("allocate_interval_s must be a non-negative finite float")
        self.max, self.cost, self.probe = maximum, cost, probe
        self.mono, self.utc, self.unseen_ttl_s = mono, utc, unseen_ttl_s
        self.ramp_step = ramp_step
        self.allocate_interval_s = float(allocate_interval_s)
        self.context = dict(context or {})
        self.logger = logging.getLogger(__name__)
        self.limit, self.n = (0 if probe else 1), 0
        self.credit: int | None
        self.mode, self.credit = ("cold", 0) if probe else ("passive", None)
        self.next_tick = self.cool_until = 0.0
        self._next_alloc_at = 0.0
        self.last_stamp: float | None = None
        self.last_raw: int | None = None
        self.last_k: int | None = None
        self.last_free: tuple[float, float, float] | None = None
        self.observed_zero = False
        self.unseen: set[Ticket] = set()
        self.polling = self.success = False
        self.alarm: asyncio.TimerHandle | None = None
        self._alarm_at: float | None = None
        self.changed = asyncio.Event()
        self.health = None
        self.rate_limited_count = 0
        self._queue = FairWaitQueue()

    def configure_pacing(self, *, allocate_interval_s: float | None = None, ramp_step: int | None = None) -> None:
        if allocate_interval_s is not None:
            if isinstance(allocate_interval_s, bool) or not isfinite(allocate_interval_s) or allocate_interval_s < 0.0:
                raise ValueError("allocate_interval_s must be a non-negative finite float")
            self.allocate_interval_s = float(allocate_interval_s)
        if ramp_step is not None:
            if isinstance(ramp_step, bool) or not isinstance(ramp_step, int) or ramp_step <= 0:
                raise ValueError("ramp_step must be a positive integer")
            self.ramp_step = ramp_step

    def pulse(self):
        old, self.changed = self.changed, asyncio.Event()
        old.set()

    def tick_due(self):
        self.alarm = None
        self._alarm_at = None
        self.pulse()

    def _schedule_alarm(self, wake_at: float) -> None:
        if self.alarm is not None:
            if self._alarm_at is not None and wake_at < self._alarm_at - 1e-6:
                self.alarm.cancel()
                self.alarm = None
                self._alarm_at = None
            else:
                return
        delay = max(0.0, wake_at - self.mono())
        self.alarm = asyncio.get_running_loop().call_later(delay, self.tick_due)
        self._alarm_at = wake_at

    @property
    def waiters(self) -> int:
        return len(self._queue)

    def control(self, mode, limit, reason):
        if self.mono() < self.cool_until:
            limit = min(limit, self.limit)
        health = "ok" if reason in {"fresh", "same_snapshot", "no_reader", "create_429"} else reason
        if (mode, limit, health) != (self.mode, self.limit, self.health) or reason == "create_429":
            event = {
                **self.context,
                "event": "adaptive_sandbox_admission",
                "old_mode": self.mode,
                "mode": mode,
                "reason": reason,
                "old_limit": self.limit,
                "limit": limit,
                "in_flight": self.n,
                "waiters": self.waiters,
                "free": self.last_free,
                "cost": self.cost,
                "credit": self.credit,
                "unseen": len(self.unseen),
                "snapshot_at": self.last_stamp,
                "age_s": None if self.last_stamp is None else self.utc() - self.last_stamp,
                "cooldown_s": max(0, self.cool_until - self.mono()),
                "rate_limited_count": self.rate_limited_count,
                "task_in_flight": dict(self._queue.in_flight) if self._queue.in_flight else None,
            }
            self.logger.info(f"sandbox admission {self.mode} -> {mode} {json.dumps(event, sort_keys=True)}")
        self.mode, self.limit, self.health = mode, limit, health

    def fresh(self, snapshot: QuotaSnapshot):
        if self.last_stamp is not None and snapshot.at < self.last_stamp:
            raise QuotaUnavailable("out_of_order")
        if snapshot.at == self.last_stamp:
            self.control("quota", self.limit, "same_snapshot")
            return
        # 只有构造时已验证成本的探测器才会交付水位。
        cost = cast(tuple[float, float, int], self.cost)
        raw = min(floor(f / c) for f, c in zip(snapshot.free, cost))
        k = min(raw, self.last_raw or 0) if snapshot.hbox else raw
        if raw == 0 or k > 0:
            self.observed_zero = raw == 0
        cut = snapshot.at - 2
        # 按合法水位才清除过老预留：平台可能已计账，但外部释放掩盖了余量下降。
        self.unseen = {
            t for t in self.unseen if (t.ended is None or t.ended > cut) and t.started > cut - self.unseen_ttl_s
        }
        eligible = sorted((t for t in self.unseen if t.started <= cut), key=lambda t: t.started)
        # 合法水位同时记录 raw 与 k，比较时使用同一份水位。
        fall = max(0, cast(int, self.last_k) - raw) if self.last_raw is not None else 0
        self.unseen.difference_update(eligible[:fall])
        self.last_stamp, self.last_raw, self.last_k = snapshot.at, raw, k
        self.last_free = snapshot.free
        usable = max(1, k * 9 // 10) if k else 0
        spare = usable - len(self.unseen)
        self.credit = max(0, spare)
        self.control("quota", max(0, min(self.max, self.n + spare, self.limit + self.ramp_step)), "fresh")

    def passive(self, ceiling, reason):
        first = self.mode != "passive"
        base = 1 if first else self.limit + int(self.success and self.mono() >= self.cool_until)
        self.credit = None
        self.control("passive", min(self.max, ceiling, max(1, base)), reason)

    async def refresh(self):
        if self.probe is None:
            self.passive(self.max, "no_reader")
            return
        try:
            self.fresh(await self.probe())
        except QuotaUnavailable as exc:
            # 坏快照不能认领活票，也不能解除已确认的零容量。
            self.unseen = {t for t in self.unseen if t.ended is None or t.ended > self.utc() - 92}
            self.last_raw = None
            recent = self.last_stamp is not None and self.utc() - self.last_stamp <= 90
            if self.observed_zero or recent:
                self.credit = (self.credit or 0) if recent else 0
                self.control("hold", self.limit if self.credit else min(self.limit, self.n), exc.reason)
            else:
                self.passive(4, exc.reason)

    @asynccontextmanager
    async def acquire(self, *, task_id: str | None = None, weight: float = 1.0):
        if task_id is not None and (isinstance(weight, bool) or not isfinite(weight) or weight <= 0.0):
            raise ValueError("weight must be a positive finite float")
        entry = self._queue.enqueue(task_id, weight)
        try:
            while True:
                now = self.mono()
                if not self.polling and now >= self.next_tick:
                    self.polling, self.next_tick = True, now + 20
                    try:
                        await self.refresh()
                        self.success = False
                    finally:
                        self.polling = False
                        self.pulse()
                    continue
                credit_ok = self.credit is None or (
                    self.credit > 0 and self.last_stamp is not None and self.utc() - self.last_stamp <= 90
                )
                admit_ok = not self.polling and now >= self.cool_until and self.n < self.limit and credit_ok
                pacing_ok = self.allocate_interval_s <= 0.0 or now >= self._next_alloc_at
                if admit_ok and pacing_ok and self._queue.try_grant(entry):
                    ticket = Ticket(started=self.utc())
                    if self.probe is not None:
                        self.unseen.add(ticket)
                    if self.credit is not None:
                        self.credit -= 1
                    self.n += 1  # 检查与扣票之间不 await，全部样本共享这一笔本地额度。
                    if self.allocate_interval_s > 0.0:
                        self._next_alloc_at = now + self.allocate_interval_s
                    if self.waiters:
                        if self.allocate_interval_s <= 0.0:
                            self.pulse()
                        else:
                            self._schedule_alarm(self._next_alloc_at)
                    break
                if not self.polling:
                    wake_at = min(self.next_tick, self.cool_until) if now < self.cool_until else self.next_tick
                    if admit_ok and not pacing_ok:
                        wake_at = min(wake_at, self._next_alloc_at)
                    self._schedule_alarm(wake_at)
                await self.changed.wait()
        finally:
            if self._queue.discard(entry):
                self.pulse()
            if not self.waiters and self.alarm is not None:
                self.alarm.cancel()
                self.alarm = None
                self._alarm_at = None
        try:
            yield
        finally:
            ticket.ended = self.utc()
            self.n -= 1
            self._queue.release(task_id)
            self.pulse()

    def on_rate_limited(self):
        first = self.mono() >= self.cool_until
        self.cool_until, self.success = self.mono() + 40, False
        self.rate_limited_count += 1
        if first:
            self.control(self.mode, max(1, self.limit // 2) if self.limit else 0, "create_429")
        self.pulse()

    def on_success(self):
        if self.mono() >= self.cool_until:
            self.success = True
