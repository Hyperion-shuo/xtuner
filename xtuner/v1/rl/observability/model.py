"""Model request accounting observes the gate's evidence without changing
it."""

from __future__ import annotations

import contextvars
import hashlib
import json
import time
from contextlib import ExitStack
from typing import Any, Literal

from . import otel
from .events import Observation, Span, exception_fields


_request: contextvars.ContextVar[ModelRequest | None] = contextvars.ContextVar("observed_model_request", default=None)


def previous_tool_turn(messages: list[dict]) -> str | None:
    """Hash only the most recent complete exchange, never the full history or raw payload."""
    i = len(messages)
    while i and messages[i - 1].get("role") == "tool":
        i -= 1
    if not i or i == len(messages):
        return None
    assistant = messages[i - 1]
    calls = assistant.get("tool_calls") or []
    if assistant.get("role") != "assistant" or len(calls) != len(messages) - i:
        return None
    replies = {m.get("tool_call_id"): m for m in messages[i:]}
    if len(replies) != len(calls):
        return None
    # 匹配完整回执后再移除动态 ID，工具顺序按调用顺序对齐，消息本身保持不变。
    pairs = []
    for call in calls:
        cid = call.get("id")
        if not cid or cid not in replies:
            return None
        reply = replies.pop(cid)
        pairs.append(
            ({k: v for k, v in call.items() if k != "id"}, {k: v for k, v in reply.items() if k != "tool_call_id"})
        )
    turn = ({k: v for k, v in assistant.items() if k != "tool_calls"}, pairs)
    data = json.dumps(turn, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.blake2b(data.encode(), digest_size=16).hexdigest()


class ModelRequest:
    def __init__(self, observation: Observation):
        self.observation = observation
        self.data: dict[str, Any] = {
            "request_id": None,
            "model_version": None,
            "backend_ended": None,
            "trace_committed": False,
            "input_tokens": None,
            "generated_tokens": None,
            "http_status": None,
            "error": None,
        }

    def __enter__(self) -> ModelRequest:
        self.started = time.perf_counter()
        with ExitStack() as scope:
            scope.callback(_request.reset, _request.set(self))
            # The journal already records the full request as a single model_request.
            self.span = (
                scope.enter_context(Span(self.observation, "model/request", {}, journal=False))
                if otel.enabled()
                else None
            )
            self.wait: Span | None = self.observation.phase("model/gate_wait")
            self.wait.__enter__()
            self.scope = scope.pop_all()
        return self

    def observe_tools(self, messages: list[dict], assistant: dict, text_prefixes: tuple[str, ...] = ()) -> None:
        # 本轮工具返回要到下次请求才能看到。观测失败不能中断推理。
        self.data["tool_turn"] = bool(assistant.get("tool_calls"))
        try:
            self.data["previous_tool_turn"] = previous_tool_turn(messages)
            # 文本动作协议将回执放在下一条 user 消息里，由使用方按 harness 选择口径。
            if (
                len(messages) >= 2
                and messages[-2].get("role") == "assistant"
                and messages[-1].get("role") == "user"
                and isinstance(messages[-1].get("content"), str)
                and messages[-1]["content"].startswith(text_prefixes)
            ):
                data = json.dumps(messages[-2:], sort_keys=True, ensure_ascii=False)
                self.data["previous_text_turn"] = hashlib.blake2b(data.encode(), digest_size=16).hexdigest()
        except (AttributeError, TypeError, ValueError, RecursionError):
            self.data["previous_tool_turn"] = None

    def admitted(self, request_id: str, version: int) -> None:
        self.data.update(request_id=request_id, model_version=version)
        self._end_wait()

    def _end_wait(self, kind=None, exc=None, tb=None) -> None:
        wait, self.wait = self.wait, None
        if wait is not None:
            if self.data["request_id"] is not None:
                wait.attributes.update(request_id=self.data["request_id"], model_version=self.data["model_version"])
            if self.span is not None:
                self.span.attributes["gate_wait_s"] = time.perf_counter() - wait.started
            wait.__exit__(kind, exc, tb)

    def __exit__(self, kind, exc, tb) -> Literal[False]:
        try:
            self._end_wait(kind, exc, tb)
            status = "completed" if self.data["trace_committed"] else "failed"
            if exc is not None:
                status = {
                    "CancelledError": "cancelled",
                    "SessionRetiredError": "rejected",
                    "SessionBudgetExhausted": "rejected",
                }.get(type(exc).__name__, "failed")
                self.data["error"] = {
                    **exception_fields(exc),
                    "phase": "model/gate_wait" if self.data["request_id"] is None else "model/request",
                }
            if self.span is not None:
                self.span.status = status
                self.span.error = self.data["error"]
                self.span.attributes.update(self.data)
            self.observation.emit(
                "model_request", status=status, duration_s=time.perf_counter() - self.started, **self.data
            )
        finally:
            self.scope.__exit__(kind, exc, tb)
        return False


def current_model_request() -> ModelRequest | None:
    return _request.get()
