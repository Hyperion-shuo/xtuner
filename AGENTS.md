# Sandbox Agent 维护入口

修改前确认所属模块、保留的不变量和要验证的公开行为。逻辑保持简洁、内聚，按主题提交；异常先复现，再修复。

| 修改主题                 | 契约与测试入口                                                                                                                                                                                                                                                                                                                                      |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 新增或扩展沙盒任务       | [任务接入契约](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)：声明优先；通用能力小幅扩展；动态流程覆写 run_task。TaskInput.data → 默认 Trial 调度 → Runtime 五原语；verify 与所需释放成功后再 decoder，Failure 结束业务并收尾。[公开行为测试](tests/rl/test_sandbox_runtime_v3.py)；`.dev_scripts/check_agent_boundaries.py` |
| 平台报文、错误与资源状态 | [Trial README](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md)；`sandbox/client.py`、`test_sandbox_runtime_v3.py`                                                                                                                                                                                                                               |
| 命令生命周期             | 同一 README；`jobs.py`、Runtime 公开行为测试                                                                                                                                                                                                                                                                                                        |
| 服务失败联动与评分屏障   | 同一 README；`sandbox/runtime.py`、服务 OOM 和 Session finish 测试                                                                                                                                                                                                                                                                                  |
| CLI、模板、worker wire   | [插件 README](plugins/mini_agent/README.md)；协议、Bridge、worker 测试                                                                                                                                                                                                                                                                              |
| 诊断、统计与增量产物     | [观测 README](xtuner/v1/rl/observability/README.md)；`test_rollout_observability.py`                                                                                                                                                                                                                                                                |

只读挂载按平台区分：DBox 用 `SandboxVolume(host_path="@project|@shared|@user", sub_path=...)`；HBox 只接受 `SandboxVolume(host_path="gpfs://gpfs1|gpfs2/<真实路径>")`，客户端把 `sub_path` 拼进 `host.path` 且请求体不发 `subPath`（HBox 会静默忽略该字段），路径须先 `resolve()` 掉 symlink。

创建和命令不重放；取消等待原任务收尾；工具停止、模型结算后才投放私有验证材料；真实 token/logprob/版本/路由不能用重建文本替代。内部不一致必须暴露，合法0分与基础设施失败分别处理。

运行 `.dev_scripts/check_agent_boundaries.py` 检查导入边界；共享协议用现有 `python -S` 测试验证。测试走公开 API 和真实项目路径，仅替换外部依赖。必要说明与测试保存在本仓库，独立设计仓库仅补充历史。

## 错误处理与中文注释

沿原任务的所有权组织错误处理：`find_error_<内容>` 读取已有结果和原异常，`cleanup_<对象>` 收回原 Task、进程树、沙箱或 SID 并交回等待期间的取消，`resolve_result_<对象>` 依据本层回执返回结果、已知 Failure 或上抛。简单判断直接写在原流程，不为三段命名拆浅层函数。

关键分支旁写一句简洁中文，说明**已拿到哪份回执，因此允许哪个出口**。本层计时器的 `expired()` 才能证明本层预算用尽；主进程退出码、子工具停止和模型回复各有来源。纯取消继续传播，取消与独立收尾故障一起保留，不能被可跳过的 Failure 覆盖。

修改前阅读 [Trial 的维护接缝与验证](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#维护接缝与验证) 或 [插件的协议契约与回归](plugins/mini_agent/README.md#协议契约与回归)，同步更新回执契约及公开行为测试。

## 精简与 Step-Down 线性流程

- **减法精简优先，切忌先拆碎**：先删死代码、合并重复逻辑、用冻结 dataclass 收口多字段比对、用提前返回消深嵌套，不为凑行数造浅层包装。例：用 `_AcquireSpec` 一行 `entry.spec != spec` 取代 20 行逐字段元组比对；把重复的二跳传输收敛为共用原语。
- **业务不可再减时，按 Step-Down Rule 线性排布**：高层入口写成一屏读完的线性主干，细节下沉到高内聚子步骤，文件内按调用顺序自顶向下排布、顺读不回跳。例：`run_task` 在上依次调用 `_start_services` → `_run_agent_stage` → `_run_verify_stage`，共用底层工具置于文末。

## 构建、文档与测试约定

- **配置与构建分离（`XXX = XXXConfig.build(...)`）**：模块实例统一由对应 `XXXConfig.build(...)` 创建——静态配置项声明在 `XXXConfig` 字段中，运行期动态参数或来自上层模块的共享配置通过 `build(...)` 入参传入，便于用户在实验 `config.py` 中声明式配置。
- **文档与约定同步**：新增功能或调整项目约定、接口契约时，同步更新本 `AGENTS.md` 及对应层级目录的 `README.md`，保持代码与文档一致。
- **单测规范（Good Tests）**：
  - **测公开行为，不测内部细节**：只通过公开 API 走真实代码路径；项目内模块尽量不 mock，仅对项目外依赖（网络、沙盒平台、第三方服务）做 mock。
  - **两级结构与中文注释**：按测试类别分 `Test*` 类，类 docstring 说明测试类别；文件顶部 docstring 按两级（一级 `TestClass`、二级 `test_*`）列出覆盖的行为测试；每个 `test_*` 开头加一行中文注释说明所测行为。
  - **精简用例与耗时控制**：只保留核心行为单测，面向内部实现的临时调试用例用完即删、不要提交；统计并打印各项单测耗时（如 `pytest --durations=0`），排查慢测瓶颈并及时优化。

### 文本前缀查询

SessionServer 的普通文本轮使用 [search_text 与 commit_turn](xtuner/v1/rl/rollout/README.md)。同一请求持有租约时复用准备阶段的前缀，写入前校验字符数、token 数和增量专家路由。保持原始 token 和图文兼容性，模板规范化只用于渲染，保留续写需要的原始工具参数。回归见 tests/rl/test_trace_store.py 和 tests/rl/test_session_server_trace.py。

### TraceStore 会话分片

新增按会话访问的 Store RPC 时，同步检查 [分片路由](xtuner/v1/rl/rollout/README.md#按会话分片) 和 `_SESSION_SHARD_METHODS`。普通请求、显式续写、训练导出与释放须定位到同一分片。默认单 Actor。回归见 `tests/rl/test_trace_store.py::TestShardedTraceStore` 和 `tests/rl/test_trace_sessions_v3.py::TestAssistantContinuation`。

### 文本续写

修改 mini_agent 的逐请求上限或 assistant 续写时，同步检查 [Bridge 协议](plugins/mini_agent/README.md)、TrialAgentLoop、RolloutConfig、SessionServer 和 TraceStore。保持默认关闭。运行 tests/plugins/mini_agent/test_bridge.py、tests/rl/test_trace_sessions_v3.py 和 tests/rl/test_session_server_multimodal.py。任务提示词由 Harness 提供。

续写沿已提交的 Trie 原始边定位父轮。共享停止符去重只影响新增输入，不能使用去重后的片段文本重建路径。训练轨迹按段记录有序的 `agent.request_ids`，回归见 `tests/rl/test_trajectory_logging.py`。

### Actor 陈旧度诊断

修改训练版本分桶时同步检查 [诊断口径](xtuner/v1/rl/trainer/README.md) 和 tests/rl/test_staleness_metrics.py。沿用 replay 阈值，每个 TP × SP 副本组只贡献一份统计。

### CISPO 训练指标

调整 [Dual Clip 统计](xtuner/v1/rl/trainer/README.md#cispo-dual-clip) 时运行 `tests/rl/test_dual_clip_metrics.py`。先累加各分块和各 rank 的有效 token 计数，再计算比例，每次优化器更新只写一个全局值。

多阶段 rollout IS 可声明 `supports_mask_observer=True` 并接收 `observe`。只在收到回调时上报 token 掩码、序列 veto 和平均 BKL，保留普通 IS 的回调行为。变更时按 [Actor 诊断](xtuner/v1/rl/trainer/README.md) 核对分子与分母。

训练配置可选 `exp_tracker="jsonl+tensorboard"`。新增更新指标时验证 `tests/rl/test_global_update_writer.py`，只从 rank 0 输出已归约的全局值。按实际 loss 统计陈旧度的上下文通过 `uses_loss_staleness` 选择接收 pack 序列年龄。

共卡末步无评估时默认直接卸载。调整 `sync_weights_on_final_step` 时，同时验证末轮请求屏障和保存后的换权分支，运行 `tests/rl/test_rl_trainer_checkpoint.py`。

启用 `GRPOLossConfig.track_session_retention` 时，按 [Actor 诊断](xtuner/v1/rl/trainer/README.md#会话与分组保留率) 合并实际策略掩码。修改后运行 `tests/rl/test_session_retention.py` 和 `tests/rl/test_dual_clip_metrics.py`。
