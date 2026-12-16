# Actor 陈旧度诊断

单任务 AsyncProduceStrategy、Binary KPOP mask 且无其他 veto 时可在 trainer 打开 `enable_staleness_metrics=True`，默认关闭。统计在 old policy 前向之后读取已聚合的 logprob 和过滤前后掩码，无额外模型前向。每个 TP × SP 组只计一次，跨 rank 累加分子与分母后生成 TensorBoard 标量。

- `staleness/{s}` 按每条训练序列最早的 response 版本分桶，输出 seq_count、token_count、mismatch_k3_kl、is_mean 和 kpop_mask_fraction。
- `token_staleness/{s}` 按各监督位置实际版本分桶，输出 token_share、mismatch_k3_kl 和 kpop_mask_fraction。
- `staleness/mixed_version_seq_fraction` 统计版本有效的序列中有多个监督版本的比例。忽略标签和 padding 不进入 token 统计。

年龄为训练步号减模型版本再减一。桶数使用 replay 的过期阈值，随 max_staleness 和 sync_weights_interval 更新。显式设置 max_token_staleness 时 token 桶数另取两种阈值的较小值。unknown、invalid、overflow 分别记录缺失、错误和超限。空桶只写计数和占比。

## CISPO Dual Clip

对使用 `ratio > clip_ratio_c` 屏蔽 token 的 CISPO，在 `GRPOLossConfig.policy_loss_cfg` 中显式设置 `clip_ratio_c` 和 `log_dual_clip_frac=True` 即可开启统计，默认关闭。优化器每次更新由 rank 0 写入一次 `train_policy/dual_clip_frac`，范围为 0–1。

分母与普通 clip 比例相同，统计 rollout IS 过滤后所有标签有效的 token。分子统计其中新旧训练策略概率比严格超过阈值的 token，包含正负优势。全局有效 token 数为零时记 0。该比例与 `clip_frac_high` 有重叠。
