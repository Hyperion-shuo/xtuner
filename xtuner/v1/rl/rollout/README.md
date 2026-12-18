# SessionServer 文本前缀查询

普通文本轮次在请求准备和响应提交时调用 `RolloutTraceStore.search_text`。命中路径的节点保留在 Store，跨进程只传 `TextPrefix`。原始 `search`、显式续写和训练导出保留各自接口。

| 模式 | 用途 | 额外返回 |
|---|---|---|
| `prepare` | 拼接原始前缀和新增 token | 原始前缀 token IDs |
| `trace` | 切分专家路由 | 无 |
| `trace_mm` | 判断文本轮次能否成为后续图文请求的前缀 | 原始 token IDs、路径兼容性、专家布局和最后一个有效终点的消息及工具 |

所有模式都返回命中字符数、有效片段数、token 数和路由完整性。字符数用于截取渲染后的字符串，token 数用于切分路由。存在路由缺失时，推理端不能跳过前缀的路由计算。只释放父节点后，仍可能匹配到没有有效片段的文本路径。

回归见 `tests/rl/test_trace_store.py::TestTextPrefix`、`tests/rl/test_session_server_trace.py` 和 `tests/rl/test_session_server_multimodal.py::TestMultimodalTITO`。

## 续写路径与采样校验

上一轮已经生成共享停止符（如 `<|observation|>`）时，下一轮编码跳过这个标记，前缀树的节点文本仍保留完整增量。若增量没有新 token，由回答节点保存这段文本。这样拼接节点文本可以还原父路径，强制续写的提示标签仍为 `-100`。

有请求租约和转发输入的文本响应保存输入与原始输出 token 拼接序列的 SHA-256 摘要。导出沿路径增量计算摘要，逐一核对带摘要的请求，包括已屏蔽的祖先轮。若有差异，`export_session` 返回 `TRACE_INCOMPLETE`，单路径导出抛出 `ValueError`。没有摘要的旧请求无法单独核对。

回归见 `tests/rl/test_trace_sessions_v3.py::TestAssistantContinuation`。
