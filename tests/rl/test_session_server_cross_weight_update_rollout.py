"""SessionServer 的完整请求准入与结算测试。

Good Tests:
- 使用真实 SessionServer 转发路径、真实 RequestGate 和真实 HTTP 上游。
- 只通过 HTTP 状态、trace 写入和 gate 的 public 状态观察行为。

Bad Tests:
- 不 mock SessionServer._forward_request 或 gate 内部状态。
- 不断言内部 lease 字段以外的实现细节。
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import TCPConnector, web
from aiohttp.test_utils import TestClient, TestServer

from xtuner.v1.rl.rollout.request_gate import RequestGate
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


def _chat_response(*, finish_reason: str = "stop", status: int = 200) -> web.Response:
    return web.json_response(
        {
            "id": "upstream-id",
            "model": "test-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": finish_reason}
            ],
        },
        status=status,
    )


class TestSessionServerCrossWeightUpdateRollout(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.upstream_calls: list[dict] = []
        self.upstream_response = _chat_response()
        self.upstream_gate: asyncio.Event | None = None

        async def upstream_handler(request: web.Request) -> web.Response:
            body = await request.read()
            self.upstream_calls.append({"path": request.path, "body": body})
            if self.upstream_gate is not None:
                await self.upstream_gate.wait()
            return self.upstream_response

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()

        self.session_server = SessionServer.__new__(SessionServer)
        self.session_server.worker_base_url = str(self.upstream_server.make_url("")).rstrip("/")
        self.session_server.request_timeout = 10.0
        self.session_server.read_bufsize = 2**20
        self.session_server.enable_return_routed_experts = False
        self.session_server.stop_word = "<eos>"
        self.session_server.tokenizer = Mock()
        self.session_server.tokenizer.apply_chat_template.return_value = "rendered prompt"
        self.session_server.tokenizer.encode.return_value = [101, 102]
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        self.session_server.store = SimpleNamespace(
            search_text=SimpleNamespace(remote=AsyncMock(side_effect=store.search_text)),
            timed_call=SimpleNamespace(remote=AsyncMock(side_effect=store.timed_call)),
        )
        self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
        self.on_response = AsyncMock(return_value=None)
        self.session_server.on_response = self.on_response

        proxy_app = web.Application()
        proxy_app.router.add_route("*", "/{path:.*}", self.session_server._handle_request)
        self.proxy_client = TestClient(TestServer(proxy_app))
        await self.proxy_client.start_server()

    async def asyncTearDown(self):
        await self.proxy_client.close()
        await self.upstream_server.close()

    async def _publish(self, model_step: int = 0) -> None:
        gate = self.session_server.request_gate
        await gate.seal(1)
        await gate.drain(timeout=1)
        await gate.install_version(1, model_step)
        await gate.reopen(1)

    def _payload(self, *, session_id: str = "session-0", **overrides) -> dict:
        payload = {
            "model": "test-model",
            "session_id": session_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        }
        payload.update(overrides)
        return payload

    def _image_payload(self, session_id: str, *, anthropic: bool = False) -> dict:
        # 模拟 Claude Code 的 Read 读到无法识别的图片，base64 解码后为 "not an image"。
        data = "bm90IGFuIGltYWdl"
        if anthropic:
            source = {"type": "base64", "media_type": "image/png", "data": data}
            block = {"type": "tool_result", "tool_use_id": "read-1", "content": [{"type": "image", "source": source}]}
        else:
            block = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
        return self._payload(session_id=session_id, messages=[{"role": "user", "content": [block]}])

    async def test_session_budget_survives_publication_and_stops_before_forward(self):
        gate = RequestGate(wait_timeout=2, session_max_generated_tokens=5)
        self.session_server.request_gate = gate
        url = "/v1/chat/completions"

        async def generate(ids, **kwargs):
            reply = json.loads(_chat_response().body)
            reply["choices"][0]["output_ids"] = ids
            self.upstream_response = web.json_response(reply)
            response = await self.proxy_client.post(url, json=self._payload(**kwargs))
            self.assertEqual(response.status, 200)
            return json.loads(self.upstream_calls[-1]["body"])

        # 本轮最多生成 4 个，实际仅返回 2 个。换权和改写历史后仍有 3 个。
        self.assertEqual((await generate([1, 2], max_tokens=4))["max_tokens"], 4)
        await gate.seal(1)
        await gate.drain(1)
        await gate.install_version(1, 1)
        await gate.reopen(1)
        fresh = [{"role": "user", "content": "summary"}]
        last = await generate([3, 4, 5], messages=fresh, max_completion_tokens=20)
        self.assertEqual(last["max_tokens"], 3)
        self.assertNotIn("max_completion_tokens", last)
        await gate.seal(2)
        exhausted = await self.proxy_client.post(url, json=self._payload())
        self.assertEqual(exhausted.status, 400)
        self.assertIn("context_length_exceeded", await exhausted.text())
        self.assertEqual(len(self.upstream_calls), 2)
        self.assertEqual(self.on_response.await_count, 2)
        await gate.drain(1)
        await gate.finish_agent_session("session-0", 1)
        self.assertEqual((await self.proxy_client.post(url, json=self._payload())).status, 410)
        await gate.install_version(2, 2)
        await gate.reopen(2)
        self.assertEqual((await generate([1], session_id="another"))["max_tokens"], 5)

    async def test_session_budget_rejects_missing_or_excess_output_ids(self):
        self.session_server.request_gate = RequestGate(wait_timeout=2, session_max_generated_tokens=1)
        for sid, ids in (("missing", None), ("over", [1, 2])):
            reply = json.loads(_chat_response().body)
            reply["choices"][0]["output_ids"] = ids
            self.upstream_response = web.json_response(reply)
            response = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id=sid))
            self.assertEqual(response.status, 500)
            self.assertIn("token limit", await response.text())
            await self.session_server.request_gate.finish_agent_session(sid, 1)
        self.on_response.assert_not_awaited()

    async def test_request_waits_closed_and_returns_the_lease_id_after_publish(self):
        request = asyncio.create_task(self.proxy_client.post("/v1/chat/completions", json=self._payload()))
        await asyncio.sleep(0.05)
        self.assertEqual(self.upstream_calls, [])
        self.assertFalse(request.done())

        await self._publish(model_step=0)
        response = await asyncio.wait_for(request, timeout=2)

        self.assertEqual(response.status, 200)
        body = await response.json()
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(len(self.upstream_calls), 1)
        lease = self.on_response.await_args.kwargs["lease"]
        self.assertEqual(lease.model_step, 0)
        self.assertEqual(self.session_server.request_gate.snapshot()["active"], [])

    async def test_unsuccessful_terminal_poisons_the_gate(self):
        await self._publish()
        self.upstream_response = _chat_response(finish_reason="error")
        response = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(response.status, 200)

        gate = self.session_server.request_gate
        self.assertTrue(gate.snapshot()["failures"])
        await gate.seal(2)
        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            await gate.drain(timeout=1)

    async def test_known_context_rejection_settles_safely(self):
        await self._publish()
        self.upstream_response = web.json_response(
            {
                "object": "error",
                "type": "invalid_request_error",
                "code": 400,
                "message": "Input length (100) must be smaller than the model context length (50).",
            },
            status=400,
        )
        response = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(response.status, 400)

        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_invalid_tool_history_only_rejects_one_request(self):
        gate = RequestGate(wait_timeout=2, session_max_generated_tokens=5)
        self.session_server.request_gate = gate
        journal = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.session_server.observation_dir = str(journal)
        url = "/v1/chat/completions"
        payload = self._image_payload("native")
        function = {"name": "run_python", "arguments": '{"code": "print(1)}'}
        payload["messages"].extend(
            [
                {"role": "assistant", "tool_calls": [{"type": "function", "id": "t1", "function": function}]},
                {"role": "tool", "tool_call_id": "t1", "content": ""},
            ]
        )
        error = {
            "object": "error",
            "type": "invalid_request_error",
            "code": 400,
            "param": None,
            "message": "Tool call arguments contain invalid JSON at position 9 (line 1, column 10)",
        }
        self.upstream_response = web.json_response(error, status=400)
        rejected = await self.proxy_client.post(url, json=payload)
        self.assertEqual(rejected.status, 400)
        self.assertEqual(await rejected.json(), error)
        self.on_response.assert_not_awaited()
        self.assertEqual(gate.snapshot()["failures"], {})
        events = [json.loads(line) for file in journal.glob("*.jsonl") for line in file.read_text().splitlines()]
        data = next(event["data"] for event in events if event["event"] == "model_request")
        self.assertEqual(data["pre_generation_rejection"], "invalid_tool_arguments")
        self.assertTrue(data["backend_ended"])
        self.assertFalse(data["trace_committed"])

        await self._publish(model_step=1)
        reply = json.loads(_chat_response().body)
        reply["choices"][0]["output_ids"] = [1]
        self.upstream_response = web.json_response(reply)
        healthy = await self.proxy_client.post(url, json=self._payload(session_id="native"))
        self.assertEqual(healthy.status, 200)
        self.assertEqual(json.loads(self.upstream_calls[-1]["body"])["max_tokens"], 5)
        self.on_response.assert_awaited_once()
        await gate.finish_agent_session("native", 1)

    async def test_image_preprocessing_failure_allows_next_session_and_weight_update(self):
        gate = RequestGate(wait_timeout=2, session_max_generated_tokens=104 * 1024)
        self.session_server.request_gate = gate
        message = "Request preprocessing failed."
        cases = [
            ("/v1/messages", 400, {"type": "error", "error": {"type": "invalid_request_error", "message": message}}),
            (
                "/v1/chat/completions",
                400,
                {"object": "error", "type": "invalid_request_error", "code": 400, "message": message},
            ),
            (
                "/v1/chat/completions",
                500,
                "PIL.UnidentifiedImageError: cannot identify image file <_io.BytesIO object>",
            ),
        ]
        for idx, (path, status, body) in enumerate(cases):
            with self.subTest(path=path, status=status):
                sid = f"bad-image-{idx}"
                self.upstream_response = (
                    web.json_response(body, status=status)
                    if isinstance(body, dict)
                    else web.Response(text=body, status=status)
                )
                payload = self._image_payload(sid, anthropic=path == "/v1/messages")
                response = await self.proxy_client.post(path, json=payload)
                self.assertEqual(response.status, status)
                self.assertEqual(await response.read(), self.upstream_response.body)
                self.on_response.assert_not_awaited()
                await gate.finish_agent_session(sid, 1)
                self.assertEqual(gate.snapshot()["failures"], {})
                self.assertEqual(gate.snapshot()["active"], [])

        reply = json.loads(_chat_response().body)
        reply["choices"][0]["output_ids"] = [1]
        self.upstream_response = web.json_response(reply)
        healthy = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="healthy"))
        self.assertEqual(healthy.status, 200)
        self.on_response.assert_awaited_once()
        await gate.finish_agent_session("healthy", 1)
        await self._publish(model_step=1)

    async def test_image_rejection_after_prefix_reuse_preserves_session_budget(self):
        self.session_server.request_gate = RequestGate(wait_timeout=2, session_max_generated_tokens=5)
        self.session_server.multimodal_trace_image_token_id = 101
        self.session_server.store.find_multimodal_text_prefix = SimpleNamespace(
            remote=AsyncMock(return_value=("rendered ", [10, 11], 0, ""))
        )
        self.upstream_response = web.json_response(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "Request preprocessing failed."}},
            status=400,
        )
        response = await self.proxy_client.post("/v1/messages", json=self._image_payload("session-0", anthropic=True))
        self.assertEqual(response.status, 400)
        forwarded = json.loads(self.upstream_calls[-1]["body"])
        self.assertEqual(forwarded["messages"], [])
        self.assertEqual(len(forwarded["image_data"]), 1)
        self.on_response.assert_not_awaited()

        # 同一会话换权后移除坏图，仍可使用此前的全部剩余预算。
        await self._publish(model_step=1)
        reply = json.loads(_chat_response().body)
        reply["choices"][0]["output_ids"] = [1]
        self.upstream_response = web.json_response(reply)
        healthy = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(healthy.status, 200)
        self.assertEqual(json.loads(self.upstream_calls[-1]["body"])["max_tokens"], 5)
        self.on_response.assert_awaited_once()

    async def test_uncertain_errors_still_block_weight_update(self):
        bad_request = {"object": "error", "type": "invalid_request_error", "code": 400}
        rejected = {**bad_request, "message": "Request preprocessing failed."}
        tool_error = "Tool call arguments contain invalid JSON at position 9 (line 1, column 10)"
        image = self._image_payload("image")
        cases = [
            (self._payload(), rejected),
            (image, {**bad_request, "message": "Failed to parse output: " + tool_error}),
            (image, {**bad_request, "message": tool_error, "choices": []}),
            (image, {**bad_request, "message": tool_error, "usage": {"completion_tokens": 1}}),
            (image, {**bad_request, "message": tool_error + "\nInternal error"}),
            (image, {"object": "error", "type": "server_error", "code": 500, "message": tool_error}),
            (image, {**bad_request, "message": "Unknown generation failure"}),
            (image, {**rejected, "output_ids": [42]}),
            (image, {**rejected, "message": "Request preprocessing failed: image\nInternal error"}),
            (image, {"object": "error", "type": "server_error", "code": 500, "message": "CUDA out of memory"}),
        ]
        for payload, body in cases:
            with self.subTest(sid=payload["session_id"], body=body):
                gate = RequestGate(wait_timeout=2)
                self.session_server.request_gate = gate
                self.upstream_response = web.json_response(body, status=body["code"])
                response = await self.proxy_client.post("/v1/chat/completions", json=payload)
                self.assertEqual(response.status, body["code"])
                self.on_response.assert_not_awaited()
                with self.assertRaisesRegex(RuntimeError, "MODEL_UNSETTLED"):
                    await gate.finish_agent_session(payload["session_id"], 1)
                await gate.seal(1)
                with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
                    await gate.drain(timeout=1)

    async def test_cross_weight_update_rollout_rejects_untraced_or_streaming_generation(self):
        await self._publish()

        anthropic = await self.proxy_client.post("/v1/messages", json=self._payload(stream=True))
        streaming = await self.proxy_client.post("/v1/chat/completions", json=self._payload(stream=True))
        untraced = await self.proxy_client.post("/v1/chat/completions", json=self._payload(return_token_ids=False))

        self.assertEqual([anthropic.status, streaming.status, untraced.status], [400, 400, 400])
        self.assertEqual(self.upstream_calls, [])

    async def test_connection_timeout_before_send_does_not_hold_the_session(self):
        await self._publish()
        self.session_server.defer_forward_timeouts = True
        connect = TCPConnector.connect

        async def connect_with_timeout(connector, request, **kwargs):
            if request.url.port == self.upstream_server.port:
                raise asyncio.TimeoutError
            return await connect(connector, request, **kwargs)

        with patch.object(TCPConnector, "connect", connect_with_timeout):
            timed_out = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(timed_out.status, 504)
        self.assertEqual(self.upstream_calls, [])
        self.on_response.assert_not_awaited()
        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["pending_backend"], {})

        retry = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(retry.status, 200)

    async def test_unsupported_backend_keeps_sent_timeout_as_a_barrier_failure(self):
        await self._publish()
        self.session_server.request_timeout = 0.05
        self.upstream_gate = asyncio.Event()
        try:
            timed_out = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
            self.assertEqual(timed_out.status, 504)
            self.assertEqual(len(self.upstream_calls), 1)
            self.on_response.assert_not_awaited()
            gate = self.session_server.request_gate
            self.assertEqual(gate.snapshot()["pending_backend"], {})
            await gate.seal(2)
            with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
                await gate.drain(timeout=1)
        finally:
            self.upstream_gate.set()

    async def test_private_control_fields_are_stripped_from_the_wire_body(self):
        await self._publish()
        response = await self.proxy_client.post(
            "/v1/chat/completions",
            json=self._payload(_xt_request_id="forged", _xt_model_step=99),
        )
        self.assertEqual(response.status, 200)

        forwarded = json.loads(self.upstream_calls[0]["body"])
        self.assertNotIn("_xt_request_id", forwarded)
        self.assertNotIn("_xt_model_step", forwarded)
        self.assertNotIn("session_id", forwarded)

    async def test_concurrent_generation_in_one_session_is_rejected(self):
        await self._publish()
        self.upstream_gate = asyncio.Event()

        first = asyncio.create_task(self.proxy_client.post("/v1/chat/completions", json=self._payload()))
        for _ in range(100):
            if self.upstream_calls:
                break
            await asyncio.sleep(0.01)
        second = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(second.status, 500)

        self.upstream_gate.set()
        self.assertEqual((await asyncio.wait_for(first, timeout=2)).status, 200)
        self.assertEqual(self.session_server.request_gate.snapshot()["failures"], {})


if __name__ == "__main__":
    unittest.main()
