# SessionServer 文本前缀查询

普通文本轮次由 `on_request` 调用一次 `RolloutTraceStore.search_text`，命中路径的节点保留在 Store。返回的 `TextPrefix.token_ids_bytes` 按 int32 打包，调用方用 `unpack_token_ids` 还原原始 token。SessionServer 通过请求内的 `request_state` 传递已渲染的提示词、前缀摘要和输入增量。

同一请求持有租约且有准备结果时，`on_response` 复用这些信息，省去第二次旧提示词渲染和查树。缺少租约或准备结果时重新查树。两条路径都用一次 `commit_turn` 提交输入增量和回复。Store 先校验匹配字符数和 token 数，使用增量专家路由时还检查路由完整性，再检查两处写入冲突，全部通过才落树。长度检查无法识别等长替换，同一会话的写入仍须由 RequestGate 串行化。

| 模式 | 用途 | 额外返回 |
|---|---|---|
| `prepare` | 拼接原始前缀和新增 token | 打包的前缀 token IDs |
| `prepare_mm` | 在支持图文的服务上准备纯文本请求 | 打包的前缀 token IDs、路径兼容性、专家布局和最后一个有效终点的消息及工具 |
| `trace` | 重新查树以切分专家路由 | 无 |
| `trace_mm` | 重新查树以判断图文前缀兼容性 | 与 `prepare_mm` 相同 |

所有模式都返回命中字符数、有效片段数、token 数和路由完整性。字符数用于截取渲染后的字符串，token 数用于切分路由。存在路由缺失时，推理端不能跳过前缀的路由计算。只释放父节点后，仍可能匹配到没有有效片段的文本路径。

显式续写 `xt_continuation` 在准备与提交时分别用 `continuation_path` 核对父请求，再用 `commit_turn` 写入。模板渲染只规范化消息副本，父轮比对仍使用原始工具参数和空内容。若上一轮已生成 `<|observation|>`，下一轮输入增量会跳过重复停止符及其前导换行，Trie 的原始边仍保留模板文本。续写沿原始边还原父路径，推理继续使用已提交的 token IDs。

多条续写分支都保留完整的父轮前缀。默认 `mask_truncated_turns=False` 时，共享的父轮生成 token 只监督一次。工具回执和强制收尾提示的标签均为 `-100`。训练打包时每段独立做下一 token 位移，收尾提示的最后一位负责预测该分支的首个生成 token。

含图片的请求保留图文路径。原始 `search` 和训练导出 `export_session` 接口不变。训练日志 `train_rollout_*.jsonl` 的 `agent.request_ids` 记录当前分段的请求路径，缺少来源时为 `null`。

回归见 `tests/rl/test_trace_sessions_v3.py::TestAssistantContinuation`、`tests/rl/test_trace_store.py::TestTextPrefix`、`tests/rl/test_session_server_trace.py` 和 `tests/rl/test_session_server_multimodal.py::TestMultimodalTITO`。

## 按会话分片

新部署默认使用单个 Ray Actor。需要 4 个分片时，在启动训练和 Ray worker 之前设置以下环境变量。

```bash
export XTUNER_TRACE_STORE_SHARDS=4
```

训练进程在启动时调用 `get_store()`。分片 0 沿用原来的 Actor 名称，记录本次部署的分片数。新进程未指定分片数时跟随已有部署，显式指定不同的值会报错。设为 `1` 时使用原生 ActorHandle。进程会缓存句柄，变更分片数需要新建部署。清理路径使用 `get_existing_store()`，不会创建 Actor，也不会缓存未集齐的分片。

多分片按可用 CPU 节点轮转设置软亲和性。用 `crc32(str(session_id).encode("utf-8")) % 分片数` 选择 Actor。同一会话的查询、提交、`continuation_path` 续写、导出和释放落在同一棵树上。单条长会话仍由一个 Actor 处理。批量释放按分片并发执行，按输入顺序返回已释放的不同 ID，保留 ID 原始类型。

运行 `tests/rl/test_trace_store.py::TestShardedTraceStore` 检查创建、发现、重连与批量释放。`tests/rl/test_trace_sessions_v3.py::TestAssistantContinuation::test_shared_stop_continuation` 在单 Actor 和四分片下验证续写的树路径、采样 token、掩码与请求来源。
