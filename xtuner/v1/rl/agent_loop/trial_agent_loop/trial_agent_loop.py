"""Trial orchestration and training admission for sandbox Agents."""

from __future__ import annotations

import asyncio
import time
from builtins import BaseExceptionGroup, ExceptionGroup
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from dataclasses import asdict, dataclass
from logging import Logger
from math import isfinite
from pathlib import Path
from statistics import pstdev
from typing import Any, Literal, NotRequired, TypedDict, cast
from weakref import WeakKeyDictionary

from mini_agent import Failure, ModelSettings, SequenceLimits
from mini_agent.protocol import SamplingParams
from pydantic import Field, model_validator

from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    TrainMeta,
    discard_rollout_state,
    get_group_status,
)
from xtuner.v1.rl.agent_loop.agent_loop import (
    AgentLoopConfig,
    BaseAgentLoop,
    GLMToolProtocolMode,
    apply_glm_tool_protocol,
    maybe_filter_invalid_sample,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate
from xtuner.v1.rl.agent_loop.trial_agent_loop.observation import observe_trial
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    SerializedTaskInput,
    TaskInput,
    TrialConfig,
    TrialContext,
    TrialResult,
    TrialTerminal,
)
from xtuner.v1.rl.agent_loop_manager.sampler import put_to_ray
from xtuner.v1.rl.judger import Judger, RemoteJudger
from xtuner.v1.rl.observability import (
    Observation,
    current_observation,
    otel,
    record_admission_decision,
    record_execution_result,
)
from xtuner.v1.rl.rollout.controller import RolloutControllerProxy
from xtuner.v1.rl.rollout.multimodal import image_training_info
from xtuner.v1.rl.rollout.trace_store import (
    TraceExportStats,
    call_trace_store,
    get_store,
    release_and_discard_rollout_groups,
)
from xtuner.v1.rl.tool_protocol import GLMToolDetector, ToolTurn
from xtuner.v1.rl.utils import await_owned_operation
from xtuner.v1.rl.utils.async_utils import finish_owned

from .error_handling import record_production_exception
from .trial.execution import execute_trial


class TraceData(TypedDict):
    tool_turns: NotRequired[list[ToolTurn]]
    truncated_turn_spans: NotRequired[list[tuple[int, int]]]
    image_data: NotRequired[list[str]]
    image_data_in_response: NotRequired[bool]
    input_ids: list[int]
    labels: list[int]
    logprobs: list[float]
    prompt_ids: list[int]
    response_ids: list[int]
    response_model_steps: list[int]
    request_ids: list[str]
    routed_experts: Any
    finish_reason: Literal["stop", "length"]


@dataclass
class _TraceSession:
    # Release retains this fact even if export's observation or error handling raises.
    confirmed_sid: bool = False
    stats: TraceExportStats | None = None


@dataclass(eq=False)
class _FixedWaitEntry:
    seq: int
    task_id: str | None
    weight: float


class _SharedFixedGate:
    """Weighted fair work-stealing fixed-limit gate with optional pre-create pacing."""

    def __init__(self, maximum: int, *, allocate_interval_s: float = 0.0) -> None:
        self.max = maximum
        self.allocate_interval_s = float(allocate_interval_s)
        self.n = 0
        self.waiters = 0
        self._next_alloc_at = 0.0
        self._wait_seq = 0
        self._grant_seq = 0
        self._wait_entries: list[_FixedWaitEntry] = []
        self._task_in_flight: dict[str, int] = {}
        self._task_last_grant: dict[str, int] = {}
        self._changed = asyncio.Event()
        self._alarm: asyncio.TimerHandle | None = None
        self._alarm_at: float | None = None

    def _pulse(self) -> None:
        old, self._changed = self._changed, asyncio.Event()
        old.set()

    def _tick_due(self) -> None:
        self._alarm = None
        self._alarm_at = None
        self._pulse()

    def _schedule_alarm(self, wake_at: float) -> None:
        if self._alarm is not None:
            if self._alarm_at is not None and wake_at < self._alarm_at - 1e-6:
                self._alarm.cancel()
                self._alarm = None
                self._alarm_at = None
            else:
                return
        delay = max(0.0, wake_at - time.monotonic())
        self._alarm = asyncio.get_running_loop().call_later(delay, self._tick_due)
        self._alarm_at = wake_at

    def _is_next_waiter(self, entry: _FixedWaitEntry) -> bool:
        if not self._wait_entries or all(item.task_id is None for item in self._wait_entries):
            return True
        best = min(
            self._wait_entries,
            key=lambda item: (
                self._task_in_flight.get(item.task_id or "", 0) / item.weight,
                self._task_last_grant.get(item.task_id or "", -1),
                item.seq,
            ),
        )
        return best is entry

    @asynccontextmanager
    async def acquire(self, *, task_id: str | None = None, weight: float = 1.0):
        self._wait_seq += 1
        entry = _FixedWaitEntry(seq=self._wait_seq, task_id=task_id, weight=float(weight))
        self._wait_entries.append(entry)
        self.waiters += 1
        try:
            while True:
                now = time.monotonic()
                pacing_ok = self.allocate_interval_s <= 0.0 or now >= self._next_alloc_at
                if self.n < self.max and pacing_ok and self._is_next_waiter(entry):
                    self.n += 1
                    if task_id is not None:
                        self._grant_seq += 1
                        self._task_in_flight[task_id] = self._task_in_flight.get(task_id, 0) + 1
                        self._task_last_grant[task_id] = self._grant_seq
                    if self.allocate_interval_s > 0.0:
                        self._next_alloc_at = now + self.allocate_interval_s
                    if entry in self._wait_entries:
                        self._wait_entries.remove(entry)
                    if self._wait_entries:
                        if self.allocate_interval_s <= 0.0:
                            self._pulse()
                        else:
                            self._schedule_alarm(self._next_alloc_at)
                    break
                if self.n < self.max and not pacing_ok:
                    self._schedule_alarm(self._next_alloc_at)
                await self._changed.wait()
        finally:
            if entry in self._wait_entries:
                self._wait_entries.remove(entry)
            self.waiters -= 1
            if not self.waiters and self._alarm is not None:
                self._alarm.cancel()
                self._alarm = None
                self._alarm_at = None
        try:
            yield
        finally:
            self.n -= 1
            if task_id is not None:
                rem = self._task_in_flight.get(task_id, 0) - 1
                if rem > 0:
                    self._task_in_flight[task_id] = rem
                else:
                    self._task_in_flight.pop(task_id, None)
            self._pulse()


@dataclass(frozen=True)
class _SharedPoolEntry:
    limit: int
    adaptive: bool
    cost: tuple[float, float, int] | None
    allocate_interval_s: float
    ramp_step: int
    gate: AdaptiveConcurrencyGate | _SharedFixedGate


_SHARED_POOL_GATES: WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, _SharedPoolEntry]] = WeakKeyDictionary()


def _get_or_create_shared_pool(
    config: TrialAgentLoopConfig,
    logger: Logger,
) -> AdaptiveConcurrencyGate | _SharedFixedGate:
    """Return a single event-loop-scoped shared pool gate (adaptive quota ledger or fixed fair gate)."""
    pool_name = cast(str, config.shared_concurrency_pool)
    limit = cast(int, config.shared_concurrency_limit)
    allocate_interval_s = float(config.shared_allocate_interval_s)
    ramp_step = int(config.shared_ramp_step)

    loop = asyncio.get_running_loop()
    pools = _SHARED_POOL_GATES.setdefault(loop, {})
    candidate = config.trial_cfg.build_admission_gate(limit)
    adaptive = candidate is not None
    cost = candidate.cost if candidate is not None else None

    existing = pools.get(pool_name)
    if existing is not None:
        if (existing.limit, existing.adaptive, existing.cost, existing.allocate_interval_s, existing.ramp_step) != (
            limit,
            adaptive,
            cost,
            allocate_interval_s,
            ramp_step,
        ):
            raise ValueError(
                f"Conflicting shared pool config for {pool_name!r}: "
                f"existing=(limit={existing.limit}, adaptive={existing.adaptive}, cost={existing.cost}, "
                f"allocate_interval_s={existing.allocate_interval_s}, ramp_step={existing.ramp_step}) vs "
                f"new=(limit={limit}, adaptive={adaptive}, cost={cost}, "
                f"allocate_interval_s={allocate_interval_s}, ramp_step={ramp_step})"
            )
        return existing.gate

    if candidate is not None:
        candidate.configure_pacing(allocate_interval_s=allocate_interval_s, ramp_step=ramp_step)
        candidate.logger = logger
        candidate.context["run_id"] = config.model_name
        candidate.context["shared_pool"] = pool_name
        gate: AdaptiveConcurrencyGate | _SharedFixedGate = candidate
    else:
        gate = _SharedFixedGate(limit, allocate_interval_s=allocate_interval_s)

    pools[pool_name] = _SharedPoolEntry(
        limit=limit,
        adaptive=adaptive,
        cost=cost,
        allocate_interval_s=allocate_interval_s,
        ramp_step=ramp_step,
        gate=gate,
    )
    return gate


class TrialAgentLoopConfig(AgentLoopConfig[list[RolloutState]]):
    """在既有 AgentLoopConfig 上增补声明式 trial_cfg 与会话预算字段（不再强绑沙箱/Harness 私有配置）。"""

    requires_rollout_proxy: bool = True
    mode: Literal["train", "eval"] = "train"
    fail_fast: bool = False
    train_on_timeout: bool = False
    timeout_reward: float = Field(default=-1.0, allow_inf_nan=False)
    supports_expired_rerollout: Literal[False] = False  # A settled Attempt permanently retires its SID.
    require_turn_provenance: Literal[True] = True  # Always strict; advertises the existing Trainer capability.
    enable_last_assistant_rollback: bool = False  # 保留既有默认；mini-swe 正式配方显式开启。
    glm_tool_protocol_mode: GLMToolProtocolMode = "off"
    repeated_tool_call_mode: GLMToolProtocolMode = "off"
    # True 在导出时屏蔽，False 保留，positive_advantage 等训练器算出优势后再处理。
    mask_truncated_turns: bool | Literal["positive_advantage"] = True
    unmask_truncated_turns_at_score: float | None = Field(default=None, allow_inf_nan=False)
    dispatch_mode: Literal["local", "ray_task"] = "local"  # 保持公共默认；正式实验配方显式选 ray_task。
    trial_cpus: float = Field(default=1, gt=0)  # 模型 placement group 之外的 CPU 额度。
    trial_cfg: TrialConfig
    model_name: str
    model_url: str
    model_api_key_file: str | None = None
    model_template: dict[str, str | int | float | bool | None] = {}
    work_dir: Path
    limits: SequenceLimits
    budgets: Budgets = Budgets()
    max_concurrent_samples: int = Field(default=64, gt=0)
    shared_concurrency_pool: str | None = Field(default=None, min_length=1)
    shared_concurrency_limit: int | None = Field(default=None, gt=0)
    shared_concurrency_task_id: str | None = Field(default=None, min_length=1)
    shared_concurrency_weight: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    shared_allocate_interval_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    shared_ramp_step: int = Field(default=8, gt=0)
    min_valid_attempts: int = Field(default=2, ge=2)
    require_reward_variation: bool = True
    min_reward_std: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    observability: bool = True
    rate_limit_backoff_s: float = Field(default=5.0, gt=0)

    @model_validator(mode="after")
    def validate_truncation_policy(self):
        if self.mask_truncated_turns == "positive_advantage" and self.unmask_truncated_turns_at_score is not None:
            raise ValueError("Cannot combine positive_advantage with a reward-based truncation exception")
        return self

    @model_validator(mode="after")
    def validate_single_admission_owner(self):
        # 多个actor会各建一个闸门，局部计数不能合成同一作业的并发上限。
        if (
            self.cpu_resources is not None
            and self.cpu_resources.num_workers > 1
            and self.trial_cfg.build_admission_gate(self.max_concurrent_samples) is not None
        ):
            raise ValueError("Adaptive sandbox admission requires a single AgentLoop instance")
        if self.shared_concurrency_pool is not None:
            if self.shared_concurrency_limit is None:
                raise ValueError("shared_concurrency_pool requires shared_concurrency_limit")
            if self.cpu_resources is not None:
                raise ValueError(
                    "shared_concurrency_pool requires local TrialAgentLoop instances (cpu_resources=None)"
                )
        return self

    def build_local(
        self,
        rollout_controller: RolloutControllerProxy | None = None,
        judger: Judger | None = None,
        logger: Logger | None = None,
    ) -> TrialAgentLoop:
        return TrialAgentLoop(self, rollout_controller, judger, logger)


class TrialAgentLoop(BaseAgentLoop[list[RolloutState]]):
    """返回一次 Attempt 的全部分段，接管并发、总超时、会话结算及真实轨迹组装。"""

    def __init__(
        self,
        config: TrialAgentLoopConfig,
        rollout_ctl: RolloutControllerProxy | None,
        judger: Judger | None = None,
        logger: Logger | None = None,
    ) -> None:
        super().__init__(
            rollout_ctl,
            config.sample_params,
            config.hf_checkpoint,
            judger,
            logger,
            enable_batch_judge=config.enable_batch_judge,
        )
        self.config: TrialAgentLoopConfig = config
        self.tool_detector = (
            GLMToolDetector(self.tokenizer)
            if config.mode == "train"
            and (config.glm_tool_protocol_mode != "off" or config.repeated_tool_call_mode != "off")
            else None
        )
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(config.max_concurrent_samples)
        if config.shared_concurrency_pool is not None:
            # Shared pool tasks share one event-loop-scoped AdaptiveConcurrencyGate rather than polling independently.
            self._admission = None
        else:
            self._admission = config.trial_cfg.build_admission_gate(config.max_concurrent_samples)
            if self._admission is not None:
                self._admission.configure_pacing(
                    allocate_interval_s=config.shared_allocate_interval_s,
                    ramp_step=config.shared_ramp_step,
                )
                self._admission.logger = self.logger
                self._admission.context["run_id"] = config.model_name
        self.trace_store = get_store()
        # 准入闸门只留在宿主；Trial配置仍为声明式，执行端自行构建Runner/client。

    @observe_trial
    async def generate_sample(
        self,
        rollout_state: RolloutState,
        *,
        enable_partial_rollout: bool = False,
    ) -> list[RolloutState]:
        if rollout_state.session_id is None:
            raise ValueError("TrialAgentLoop requires session_id")
        shared_pool = self.config.shared_concurrency_pool
        shared_limit = self.config.shared_concurrency_limit
        shared_gate = _get_or_create_shared_pool(self.config, self.logger) if shared_pool is not None else None
        gate: AdaptiveConcurrencyGate | None = (
            shared_gate if isinstance(shared_gate, AdaptiveConcurrencyGate) else self._admission
        )

        async def _enter_gates(stack: AsyncExitStack) -> None:
            if shared_gate is not None and shared_limit is not None:
                # Only enforce per-task cap when explicitly tighter than the shared pool limit.
                if self.config.max_concurrent_samples < shared_limit:
                    await stack.enter_async_context(self._semaphore)
                await stack.enter_async_context(
                    shared_gate.acquire(
                        task_id=self.config.shared_concurrency_task_id,
                        weight=self.config.shared_concurrency_weight,
                    )
                )
            else:
                await stack.enter_async_context(gate.acquire() if gate is not None else self._semaphore)

        async with AsyncExitStack() as _concurrency_stack:
            await _enter_gates(_concurrency_stack)
            raw_task: SerializedTaskInput = cast(SerializedTaskInput, rollout_state.extra_fields["task"])
            task: TaskInput = TaskInput.from_dict(raw_task)
            sid: str = str(rollout_state.session_id)

            params: SampleParams = self.sample_params.model_copy(deep=True)
            if params.sampling_seed is not None:
                params.sampling_seed += cast(int, rollout_state.rollout_id)
            rollout_state.sample_params = params

            sampling_cfg = cast(SamplingParams, params.model_dump())
            ctx = TrialContext(
                task=task,
                session_id=sid,
                output_dir=self.config.work_dir / "attempts" / sid,
                budgets=self.config.budgets,
                model=ModelSettings(
                    url=self.config.model_url,
                    session_id=sid,
                    name=self.config.model_name,
                    sampling=sampling_cfg,
                    sequence_limits=self.config.limits,
                    template=dict(self.config.model_template),
                    api_key_file=self.config.model_api_key_file,
                ),
                rollout_ctl=self.rollout_ctl,
                fail_fast=self.config.fail_fast,
                judger=(
                    RemoteJudger(self.judger.actor, self.judger.get_judger_name())
                    if isinstance(self.judger, RemoteJudger) and not self.enable_batch_judge
                    else None
                ),
            )
            ctx.output_dir.mkdir(parents=True, exist_ok=True)

            execution_outcome: TrialResult | Failure | None = None
            training_result: list[RolloutState] | Failure = []
            trace_session = _TraceSession()
            try:
                try:
                    execution_outcome = await execute_trial(
                        self.config.trial_cfg,
                        ctx,
                        dispatch_mode=self.config.dispatch_mode,
                        trial_cpus=self.config.trial_cpus,
                    )
                    # Execution owns model settlement (including route retirement).
                    # Record its original score before training conversion can fail.
                    record_execution_result(execution_outcome)
                    exported = await self._export_trace_session(execution_outcome, ctx, trace_session)
                    training_result = self._build_rollout_states(
                        rollout_state, execution_outcome, ctx, exported, trace_session.stats
                    )
                finally:
                    # A completed list owns its R3 refs before this first release
                    # await; conversion still owns any list it has not returned.
                    await self._release_trace_session(
                        ctx,
                        expect_session=trace_session.confirmed_sid,
                        discard=execution_outcome is None
                        or (isinstance(execution_outcome, Failure) and execution_outcome.code == "MODEL_UNSETTLED"),
                    )

                if gate is not None and isinstance(execution_outcome, TrialResult):
                    gate.on_success()
                if isinstance(training_result, Failure):
                    apply_trial_failure(rollout_state, training_result)
                    if self.config.mode == "train":
                        record_admission_decision(
                            [rollout_state], stage="trace", accepted=False, reason=training_result.code
                        )
                    if training_result.code == "RESOURCE_RATE_LIMITED":
                        if gate is not None:
                            gate.on_rate_limited()
                        # Trial and Store are settled; keep the original slot
                        # during cooldown to avoid flooding resource creation.
                        observation = current_observation()
                        with observation.phase("dispatch/rate_limit_backoff") if observation else nullcontext():
                            await asyncio.sleep(self.config.rate_limit_backoff_s)
                    return [rollout_state]

                assert training_result, "successful Attempt must export at least one training segment"
                if self.config.mode == "train":
                    if isinstance(execution_outcome, Failure):
                        record_admission_decision(
                            training_result,
                            stage="timeout",
                            accepted=True,
                            reason="agent_timeout_recovered",
                            training_score=self.config.timeout_reward,
                            execution_failure=asdict(execution_outcome),
                        )
                    record_admission_decision(training_result, stage="trace", accepted=True, reason="accepted")
                return training_result
            except BaseException:
                # Until return, this layer owns the complete list, including when
                # Store release or admission raises, or cancellation is deferred.
                if isinstance(training_result, list):
                    try:
                        _discard_training_segments(training_result)
                    except _TrainingSegmentCleanupError as exc:
                        record_production_exception(
                            exc, phase="trace/discard", ctx=ctx, isolation={"local_segments": "unconfirmed"}
                        )
                        raise
                raise

    async def _export_trace_session(
        self, execution_outcome: TrialResult | Failure, ctx: TrialContext, session: _TraceSession
    ) -> list[TraceData] | Failure | None:
        if self.config.mode == "eval":
            return None
        request_ids: list[str] | None
        mask_truncated = self.config.mask_truncated_turns
        if isinstance(execution_outcome, Failure):
            if not (self.config.train_on_timeout and execution_outcome.code == "AGENT_TIMEOUT"):
                return None
            if not isfinite(self.config.timeout_reward):
                return Failure("INVALID_TIMEOUT_REWARD", "trace", "timeout_reward must be finite")
            request_ids = None
        else:
            request_ids = execution_outcome.observed_request_ids
            # 仅已判分的 Trial 可解除截断掩码，超时补分仍沿用原策略。
            unmask_score = self.config.unmask_truncated_turns_at_score
            if unmask_score is not None and execution_outcome.score == unmask_score:
                mask_truncated = False
        observation = current_observation()
        exported: list[TraceData] | Failure
        try:
            with observation.phase("trace/export") if observation else nullcontext() as span:
                result = await call_trace_store(
                    self.trace_store,
                    "export_session",
                    ctx.session_id,
                    request_ids,
                    observation=span.attributes if span is not None else None,
                    enable_last_assistant_rollback=self.config.enable_last_assistant_rollback,
                    mask_truncated_turns=mask_truncated,
                    **({"include_tool_turns": True} if self.tool_detector is not None else {}),
                    return_stats=observation is not None,
                )
                if isinstance(result, tuple):
                    exported, session.stats = result
                else:
                    exported = result
                # Record Store existence before any observation or conversion can fail.
                session.confirmed_sid = isinstance(exported, list)
                if isinstance(exported, Failure) and span is not None:
                    span.fail(exported)
            return exported
        except Exception as exc:
            record_production_exception(
                exc,
                phase="trace/export",
                ctx=ctx,
                request_ids=request_ids,
                isolation={"model_session": "settled", "local_segments": "none", "store_release": "pending"},
            )
            if ctx.fail_fast:
                raise
            return Failure("TRACE_EXPORT_EXCEPTION", "trace", str(exc))

    async def _release_trace_session(self, ctx: TrialContext, *, expect_session: bool, discard: bool = False) -> None:
        sid = ctx.session_id
        deferred = None
        try:
            release_ref = (
                self.trace_store.release_sessions.remote([sid], discard=True)
                if discard
                else self.trace_store.release_sessions.remote([sid])
            )
            released, deferred = await finish_owned(asyncio.ensure_future(release_ref))
            if isinstance(released, BaseException):
                raise released
            if expect_session and released != [sid]:
                raise RuntimeError(f"Trace Store did not acknowledge release of exported session {sid}")
        except Exception as exc:
            # A query for an absent SID cannot certify release: the Store
            # removes it from its index before releasing the backing data.
            record_production_exception(
                exc, phase="trace/release", ctx=ctx, isolation={"store_release": "unconfirmed"}
            )
            if deferred is not None:
                raise BaseExceptionGroup("trace release failed during cancellation", [deferred, exc]) from None
            raise
        if deferred is not None:
            raise deferred

    def _build_rollout_states(
        self,
        state: RolloutState,
        execution_outcome: TrialResult | Failure,
        ctx: TrialContext,
        exported: list[TraceData] | Failure | None,
        export_stats: TraceExportStats | None,
    ) -> list[RolloutState] | Failure:
        # Evaluation consumes execution truth, independently of training traces,
        # pack limits and timeout reward policy. Settlement and Store cleanup are shared.
        if self.config.mode == "eval":
            if isinstance(execution_outcome, Failure):
                return execution_outcome
            state.status = Status.COMPLETED
            state.reward = {"score": execution_outcome.score}
            eval_terminal = execution_outcome.terminal
            if eval_terminal in _OVERLONG_ATTEMPT_TERMINALS:
                state.finish_reason = "length"
            else:
                state.finish_reason = "timeout" if eval_terminal == "AgentTimeout" else "stop"
            state.extra_fields.update(agent_session_id=state.session_id, agent_terminal=execution_outcome.terminal)
            return [state]

        timeout_failure = None
        if isinstance(execution_outcome, Failure):
            if not (self.config.train_on_timeout and execution_outcome.code == "AGENT_TIMEOUT"):
                return execution_outcome
            timeout_failure = execution_outcome
            score = self.config.timeout_reward
            terminal: TrialTerminal = "AgentTimeout"
            request_ids = None  # Only server-committed requests; never invent client observations.
        else:
            score = execution_outcome.score
            terminal = execution_outcome.terminal
            request_ids = execution_outcome.observed_request_ids
        observation = current_observation()
        assert exported is not None, "training conversion requires the original Store export"
        parts: list[RolloutState] | Failure
        if isinstance(exported, Failure):
            parts = exported
        else:
            try:
                if observation:
                    supervised = sum(len(part["labels"]) - part["labels"].count(-100) for part in exported)
                    event_stats: dict[str, Any] = {"supervised_tokens": supervised}
                    if export_stats is not None and supervised == export_stats["supervised_tokens"]:
                        observed = export_stats["observed_generated_tokens"]
                        event_stats.update(
                            export_stats, supervision_retention_ratio=supervised / observed if observed else None
                        )
                    elif export_stats is not None:
                        # 标签不一致由原转换流程处理，观测不替代其错误和收尾。
                        self.logger.warning(
                            "Trace export stats mismatch for %s: Store supervised=%s, exported supervised=%s",
                            ctx.session_id,
                            export_stats["supervised_tokens"],
                            supervised,
                        )
                    versions = [version for part in exported for version in part["response_model_steps"]]
                    observation.emit(
                        "trace_exported",
                        observed_request_ids=request_ids,
                        request_ids=list(dict.fromkeys(rid for part in exported for rid in part["request_ids"])),
                        segments=len(exported),
                        trace_input_tokens=sum(len(part["input_ids"]) for part in exported),
                        model_version_min=min(versions) if versions else None,
                        model_version_max=max(versions) if versions else None,
                        **event_stats,
                    )
                parts = materialize_training_segments(
                    state,
                    exported,
                    score=score,
                    terminal=terminal,
                    pack=self.config.limits.pack,
                    timeout_failure=timeout_failure,
                    processor=self.processor,
                    tool_detector=self.tool_detector,
                    mask_glm_tool_errors=self.config.glm_tool_protocol_mode == "mask",
                    audit_glm_tool_errors=self.config.glm_tool_protocol_mode != "off",
                    repeated_tool_call_mode=self.config.repeated_tool_call_mode,
                )
            except Exception as exc:
                settled = not isinstance(exc, _TrainingSegmentCleanupError)
                record_production_exception(
                    exc,
                    phase="trace/conversion",
                    ctx=ctx,
                    request_ids=request_ids,
                    exported=exported,
                    isolation={
                        "model_session": "settled",
                        "local_segments": "discarded" if settled else "unconfirmed",
                        "store_release": "pending",
                    },
                )
                if ctx.fail_fast or not settled:
                    raise
                parts = Failure("TRACE_CONVERSION_EXCEPTION", "trace", str(exc))
        if isinstance(parts, Failure) and timeout_failure is not None:
            record_admission_decision([state], stage="timeout", accepted=False, reason=parts.code, detail=parts.detail)
            return timeout_failure
        return parts

    async def generate_group(
        self,
        rollout_state: list[RolloutState],
        *,
        enable_partial_rollout: bool = False,
    ) -> list[RolloutState]:
        tasks: list[asyncio.Task[list[RolloutState]]] = []
        owned: list[RolloutState] = []
        handed_off: bool = False

        async def _run_one(state: RolloutState) -> list[RolloutState]:
            parts = await self.generate_sample(state, enable_partial_rollout=enable_partial_rollout)
            # Own every segment before Teacher can raise or be cancelled.
            owned.extend(parts)
            if self.config.mode == "eval":
                return parts
            for idx, part in enumerate(parts):
                if part.status != Status.COMPLETED:
                    continue
                assert part.train_meta is not None  # Completed segments own their training fields.
                if part.train_meta.supervised_tokens > 0:
                    parts[idx] = await self._teacher_scorer.on_sample_ready(part)
            return parts

        try:
            async with asyncio.TaskGroup() as group:
                for state in rollout_state:
                    tasks.append(group.create_task(_run_one(state)))
            samples: list[RolloutState] = [part for t in tasks for part in t.result()]
            if self.config.mode == "eval":
                handed_off = True
                return samples
            observation = None
            if rollout_state and (self.config.observability or otel.enabled()):
                directory = self.config.work_dir / "observability" if self.config.observability else None
                group = rollout_state[0]
                observation = Observation(
                    directory,
                    {"run_id": self.config.model_name, "group_id": group.group_id, "task_name": group.task_name},
                )
            with observation.phase("admission/sample") if observation else nullcontext():
                samples = await self._retain_trainable_trials(samples)
            if self.judger is not None and self.enable_batch_judge and get_group_status(samples) == Status.COMPLETED:
                samples = await self.run_judger(samples)
            samples = maybe_filter_invalid_sample(samples, self.is_valid_sample_fn, self.logger)
            samples = await self._teacher_scorer.on_group_ready(samples)
            # Postprocessing can fail or filter a previously trainable Attempt.
            with observation.phase("admission/sample") if observation else nullcontext():
                samples = await self._retain_trainable_trials(samples)
            with observation.phase("admission/group") if observation else nullcontext():
                samples = await self._filter_training_group(samples)
            handed_off = True
            return samples
        finally:
            if not handed_off:
                await await_owned_operation(release_and_discard_rollout_groups([rollout_state, owned]))

    async def _retain_trainable_trials(self, samples: list[RolloutState]) -> list[RolloutState]:
        """Keep complete SIDs with supervision; retain terminal placeholders
        when none survive."""
        by_session: dict[int, list[RolloutState]] = {}
        for sample in samples:
            assert sample.session_id is not None
            by_session.setdefault(sample.session_id, []).append(sample)

        kept: list[RolloutState] = []
        rejected: list[RolloutState] = []
        unsupervised: list[RolloutState] = []
        for parts in by_session.values():
            first = parts[0]
            if any(part.status != Status.COMPLETED for part in parts):
                record_admission_decision(
                    parts,
                    stage="group",
                    accepted=False,
                    reason=first.extra_fields.get("agent_failure", {}).get("code") or first.status.value,
                )
                rejected.extend(parts)
                continue
            # 完成训练转换的片段已经带有训练元数据。
            part_tokens = [(part, cast(TrainMeta, part.train_meta).supervised_tokens) for part in parts]
            if not any(tokens > 0 for _, tokens in part_tokens):
                record_admission_decision(parts, stage="group", accepted=False, reason="no_supervised_tokens")
                rejected.extend(parts)
                continue
            record_admission_decision(parts, stage="sample", accepted=True, reason="accepted")
            kept.extend(part for part, tokens in part_tokens if tokens > 0)
            unsupervised.extend(part for part, tokens in part_tokens if tokens == 0)

        if not kept:
            return await _discard_training_group(samples)
        await await_owned_operation(release_and_discard_rollout_groups([rejected]))
        # These leaves share their SID with surviving leaves: discard their
        # own refs without retiring the surviving Attempt's session.
        for part in unsupervised:
            discard_rollout_state(part)
        return kept

    async def _filter_training_group(self, samples: list[RolloutState]) -> list[RolloutState]:
        """Check group policy after member filtering and all score/state
        changes."""
        if get_group_status(samples) != Status.COMPLETED:
            return samples
        # A SID may have several TITO leaves; count it and its reward once.
        attempts: dict[int, RolloutState] = {}
        for sample in samples:
            assert sample.session_id is not None
            attempts.setdefault(sample.session_id, sample)
        if len(attempts) < self.config.min_valid_attempts:
            record_admission_decision(samples, stage="group", accepted=False, reason="too_few_attempts")
            return await _discard_training_group(samples)
        if self.config.require_reward_variation or self.config.min_reward_std > 0:
            scores = [cast(dict[str, Any], part.reward)["score"] for part in attempts.values()]
            if self.config.require_reward_variation and len(set(scores)) < 2:
                record_admission_decision(samples, stage="group", accepted=False, reason="same_reward")
                return await _discard_training_group(samples)
            # 有效 SID 已去重，按每条轨迹的最终奖励计算总体标准差，等于阈值时保留。
            if self.config.min_reward_std > 0 and (std := pstdev(scores)) < self.config.min_reward_std:
                record_admission_decision(
                    samples,
                    stage="group",
                    accepted=False,
                    reason="low_reward_std",
                    reward_std=std,
                    min_reward_std=self.config.min_reward_std,
                )
                return await _discard_training_group(samples)
        record_admission_decision(samples, stage="group", accepted=True, reason="accepted")
        return samples


def materialize_training_segments(
    source: RolloutState,
    exported: list[TraceData],
    *,
    score: float,
    terminal: TrialTerminal,
    pack: int,
    timeout_failure: Failure | None = None,
    processor: Any = None,
    tool_detector: GLMToolDetector | None = None,
    mask_glm_tool_errors: bool = False,
    audit_glm_tool_errors: bool = True,
    repeated_tool_call_mode: GLMToolProtocolMode = "off",
) -> list[RolloutState] | Failure:
    """Transfer real routing refs to samples before the Store can release its
    last ref."""
    if mask_glm_tool_errors and tool_detector is None:
        raise ValueError("mask_glm_tool_errors=True requires tool_detector")
    if repeated_tool_call_mode != "off" and tool_detector is None:
        raise ValueError("Repeated tool call detection requires tool_detector")
    if not exported:
        return Failure("TRACE_INCOMPLETE", "trace", "no committed training segments")
    if any(len(item["input_ids"]) > pack for item in exported):
        return Failure("SEQUENCE_LIMIT", "trace", f"trace exceeds pack={pack}")
    source.reward = {"score": score}
    source.extra_fields["agent_session_id"] = source.session_id
    source.extra_fields["agent_terminal"] = terminal
    segments: list[RolloutState] = []
    supervised_tokens = 0
    handed_off = False
    try:
        for index, item in enumerate(exported):
            part = source.model_copy(deep=False)
            # Register before attaching refs and validating fields: both the
            # current half-built part and previous parts belong to this scope.
            segments.append(part)
            part.extra_fields = dict(source.extra_fields)
            part.routed_experts_shared = True
            part.routed_experts = item["routed_experts"]
            part.status = Status.COMPLETED
            # Preserve the terminal consumed by OverlongRLOO for every leaf.
            is_overlong = terminal in _OVERLONG_ATTEMPT_TERMINALS or item["finish_reason"] == "length"
            part.finish_reason = "length" if is_overlong else "stop"
            part.prompt_ids = item["prompt_ids"]
            part.response_ids = item["response_ids"]
            part.response_model_steps = item["response_model_steps"]
            if len(item["response_model_steps"]) != len(item["response_ids"]):
                raise ValueError("Trace response_model_steps length does not match response_ids")
            part.extra_fields.update(
                agent_trace_segment_index=index,
                agent_trace_segment_count=len(exported),
                request_ids=item["request_ids"],
            )
            if "truncated_turn_spans" in item:
                part.extra_fields["truncated_turn_spans"] = item["truncated_turn_spans"]
            if timeout_failure is not None:
                part.finish_reason = "timeout"
                part.extra_fields.update(agent_status="timeout", agent_timeout=asdict(timeout_failure))
            # 已拿到结算后的轨迹，图片、位置和 prompt 边界都以当前分段为准。
            part.mm_info = None
            part.position_ids = None
            part.extra_fields.pop("image_data", None)
            part.extra_fields.pop("image_processor_kwargs", None)
            part.extra_fields.pop("train_prompt_ids", None)
            if images := item.get("image_data"):
                part.extra_fields["image_data"] = list(images)
                part.extra_fields["train_prompt_ids"] = list(item["prompt_ids"])
                # 轨迹标记了后缀图片区间，按 TrainBatch 移位后的输入重建图片与位置。
                image_input_ids = item["input_ids"][:-1] if item.get("image_data_in_response") else item["prompt_ids"]
                part.mm_info, part.position_ids = image_training_info(processor, images, image_input_ids)
                put_to_ray(part)
            part.set_training_fields(input_ids=item["input_ids"], labels=item["labels"], logprobs=item["logprobs"])
            assert part.train_meta is not None
            # 超时回收先看原始监督量。仅因工具屏蔽清零的分段交由训练准入处理。
            supervised_tokens += part.train_meta.supervised_tokens
            if tool_detector is not None:
                apply_glm_tool_protocol(
                    part,
                    tool_turns=item["tool_turns"],
                    tool_detector=tool_detector,
                    mask_errors=mask_glm_tool_errors,
                    audit_errors=audit_glm_tool_errors,
                    repeated_tool_call_mode=repeated_tool_call_mode,
                )
        if timeout_failure is not None and supervised_tokens == 0:
            return Failure("TRACE_INCOMPLETE", "trace", "timeout trace has no supervised tokens")
        handed_off = True
        return segments
    finally:
        if not handed_off:
            _discard_training_segments(segments)


class _TrainingSegmentCleanupError(ExceptionGroup):
    """An incomplete discard cannot be isolated as a malformed trace."""


def _discard_training_segments(segments: list[RolloutState]) -> None:
    errors: list[Exception] = []
    for part in segments:
        try:
            discard_rollout_state(part)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise _TrainingSegmentCleanupError("Training segment discard failed", errors)


def apply_trial_failure(state: RolloutState, failure: Failure) -> None:
    """A Failure has no score; retain its cause separately from legal zero
    rewards."""
    state.status = Status.FAILED
    state.reward = None
    state.error_msg = f"{failure.code}/{failure.phase}: {failure.detail}"
    state.extra_fields["agent_failure"] = asdict(failure)


async def _discard_training_group(samples: list[RolloutState]) -> list[RolloutState]:
    """Preserve one terminal placeholder per SID before releasing all training
    refs."""
    status = Status.FAILED if all(sample.status == Status.FAILED for sample in samples) else Status.FILTERED
    placeholders: dict[int, RolloutState] = {}
    for sample in samples:
        sid = sample.session_id
        assert sid is not None
        if sid in placeholders:
            continue
        placeholders[sid] = RolloutState(
            message=sample.message,
            group_id=sample.group_id,
            rollout_id=sample.rollout_id,
            session_id=sid,
            task_name=sample.task_name,
            status=status,
            error_msg=sample.error_msg,
            reward=sample.reward,
            extra_fields=dict(sample.extra_fields),
        )
    await await_owned_operation(release_and_discard_rollout_groups([samples]))
    return list(placeholders.values())


_OVERLONG_ATTEMPT_TERMINALS: frozenset[str] = frozenset(
    {
        "ContextLimit",
        "MaxTurns",
    }
)
