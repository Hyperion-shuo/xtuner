# Actor 陈旧度诊断

单任务 AsyncProduceStrategy、Binary KPOP mask 单独使用或叠加 BKL 序列 veto 时可在 trainer 打开 `enable_staleness_metrics=True`，默认关闭。统计在 old policy 前向之后读取已聚合的 logprob 和过滤前后掩码，无额外模型前向。每个 TP × SP 组只计一次，跨 rank 累加分子与分母后生成 TensorBoard 标量。

- `staleness/{s}` 按每条训练序列最早的 response 版本分桶，输出 seq_count、token_count、mismatch_k3_kl、is_mean 和 kpop_mask_fraction。
- `token_staleness/{s}` 按各监督位置实际版本分桶，输出 token_share、mismatch_k3_kl 和 kpop_mask_fraction。
- `staleness/mixed_version_seq_fraction` 统计版本有效的序列中有多个监督版本的比例。忽略标签和 padding 不进入 token 统计。

年龄为训练步号减模型版本再减一。桶数使用 replay 的过期阈值，随 max_staleness 和 sync_weights_interval 更新。显式设置 max_token_staleness 时 token 桶数另取两种阈值的较小值。unknown、invalid、overflow 分别记录缺失、错误和超限。空桶只写计数和占比。

## CISPO Dual Clip

对使用 `ratio > clip_ratio_c` 屏蔽 token 的 CISPO，在 `GRPOLossConfig.policy_loss_cfg` 中显式设置 `clip_ratio_c` 和 `log_dual_clip_frac=True` 即可开启统计，默认关闭。优化器每次更新由 rank 0 写入一次 `train_policy/dual_clip_frac`，范围为 0–1。

分母与普通 clip 比例相同，统计 rollout IS 过滤后所有标签有效的 token。分子统计其中新旧训练策略概率比严格超过阈值的 token，包含正负优势。全局有效 token 数为零时记 0。该比例与 `clip_frac_high` 有重叠。

启用 BKL 时，rollout IS 类型声明 `supports_mask_observer=True`，收到非空 `observe` 时上报 `observe(old, rollout, mask, kept, token_kept=..., sequence_veto=..., sequence_kl=...)`。前四项和 token_kept 使用聚合后的 pack 布局。后两项按 pack 中序列顺序排列。尾部 padding 和无监督序列不计入分母。

- `kpop_mask_fraction` 始终只统计 KPOP 拒绝的 token。
- `staleness/{s}/bkl_veto_fraction` 统计 BKL 拒绝的序列占比。按序列最早版本分桶。
- `staleness/{s}/final_mask_fraction` 统计 KPOP 与 BKL 拒绝的监督 token 并集占比，计算时尚未执行策略损失。
- `rollout_is/mismatch/rollout_is_veto_bernoulli_{fraction,nonfinite_fraction,mean}` 汇总全部桶的序列拒绝率、无效序列率和有限序列均值。对应的 `max` 和 `threshold` 由 rollout IS 提供。`rollout_is/mismatch/rollout_is_final_masked_fraction` 按全局监督 token 总数归一化。

## 实际策略过滤与双写

启用 `enable_staleness_metrics` 后，`rollout_is/supervised_tokens` 是原始监督 token 数，`rollout_is/accepted_tokens` 是 rollout IS 后的有效数。每轮一次优化时，`train_policy/kept_tokens` 和 `train_policy/final_mask_fraction` 分别记录策略过滤后保留的 token 数和从原始监督位置算起的联合屏蔽率。CISPO 包含 ratio 超过上限的屏蔽，DPPO 包含 Binary TV 与非有限值的屏蔽。

DPPO 设置 `uses_loss_staleness=True`。每个 rank 为每条序列只保留一个最早版本对应的年龄，按 pack 顺序、SP 分片与标签同步切成 chunk。每次优化按实际 forward 的 current/rollout 计算 `staleness/{s}/dppo_masked_frac` 与 `dppo_div_mean`。分母为通过序列过滤的有效 token 数。空桶不输出。全局 `train_policy/dppo_*` 由 rank 0 输出一次，正负比例各自使用对应符号的分母，非有限值另计。DPPO 不输出 KPOP 或 CISPO clip 指标。

`exp_tracker="jsonl+tensorboard"` 在同一 exp_tracking 目录按相同步号写入两种格式。原 `jsonl` 和 `tensorboard` 单写入口保持不变。

## 共卡末步换权

`RLColocateTrainerConfig.sync_weights_on_final_step` 默认关闭。末步无评估时，训练完成直接卸载模型。需要验证完整换权的 smoke 可显式开启，末步落在 `sync_weights_interval` 时保留请求屏障、执行权重回传，再由训练器统一关闭资源。该选项不触发评估，也不增加训练步数。

## 会话与分组保留率

`GRPOLossConfig.track_session_retention` 默认关闭。用于按 0/1 二元奖励分组的 GRPO。Goedel 的 CISPO 同时启用 `log_dual_clip_frac`，DPPO 由自定义 loss 传入实际 TV 掩码。其他自定义 loss 若有额外屏蔽条件，需要在 `collect_retention` 传入最终掩码。

Actor 按 pack 内的样本顺序绑定分段索引，与标签一起按 SP 和 chunk 切分。每个分段只带回有效监督 token 数，padding 不计。Controller 先合并 SP 分片并去除 TP 副本，再按打包前的组和 session 合并所有分段。每个训练批次只写一次 `train_policy/`。

- `session_retained_ratio` 和 `session_fully_masked_ratio` 分别统计至少保留一个监督 token 和全部屏蔽的会话比例。
- `group_retained_ratio` 统计至少保留一个会话的组占比。`group_both_rewards_retained_ratio` 要求判对和判错两类都仍有监督 token。
- `positive_token_retained_ratio` 和 `negative_token_retained_ratio` 分别以判对和判错会话在 rollout IS 前的监督 token 为分母。分子要求标签有效、策略权重非零且通过策略掩码。没有该类监督 token 时不写该点。保留量不代表梯度大小。
