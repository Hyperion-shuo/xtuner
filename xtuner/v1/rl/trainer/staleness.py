"""Actor diagnostics for the oldest response version and each supervised token."""

import numpy as np
import torch
import torch.distributed as dist


def bkl_percentiles(values: list[float]) -> dict[str, float]:
    """Pool original sequence scores across workers before computing unweighted quantiles."""
    scores = np.asarray(values)
    finite = scores[np.isfinite(scores)]
    if not finite.size:
        return {}
    levels = [50, 90, 95, 99]
    return {
        f"rollout_is/mismatch/rollout_is_veto_bernoulli_p{level}": float(value)
        for level, value in zip(levels, np.percentile(finite, levels), strict=True)
    }


def bucket_counts(strategy, sync_interval: int) -> tuple[int, int]:
    """Replay expires ages >= threshold, so the threshold is the number of bins."""
    from xtuner.v1.rl.agent_loop_manager.produce_utils import calculate_stale_threshold

    seq = calculate_stale_threshold(strategy.max_staleness, sync_interval)
    limit = strategy.max_token_staleness
    return seq, seq if limit is None else min(seq, calculate_stale_threshold(limit, sync_interval))


class StalenessMetrics:
    """One actor step. Only one replica observes each gathered pack; all ranks reduce."""

    def __init__(self, counts: tuple[int, int], train_step: int, device, *, kpop=True, task_names=()):
        self.kpop = kpop
        # 所有 rank 使用同一任务顺序，空 rank 也参加同一次归约。
        self.task_index = {name: i for i, name in enumerate(task_names)}
        self.task_sums = torch.zeros((len(task_names), 8), dtype=torch.float64, device=device)
        self.bkl_scores: list[torch.Tensor] = []
        self.seq_bins, self.token_bins = counts
        self.version = train_step - 1
        # Columns: supervised, finite, K3 sum, IS sum, rejected, sequences, mixed.
        # Extra sequence columns: BKL count, vetoed, invalid, finite KL sum, union-masked tokens.
        self.sums = torch.zeros((sum(counts) + 6, 12), dtype=torch.float64, device=device)

    @torch.no_grad()
    def observe(
        self, samples, old, rollout, mask, kept, *, token_kept=None, sequence_veto=None, sequence_kl=None, tasks=None
    ):
        """Align response versions to the suffix of each independently shifted sample."""
        offset = 0
        token_bins = self.sums[self.seq_bins + 3 :]
        if token_kept is None:
            token_kept = kept
        for i, (length, response_len, steps) in enumerate(samples):
            span = slice(offset, offset + length)
            offset += length
            valid = mask.flatten()[span]
            if length == 0:
                continue
            # Response versions align to the suffix after removing the first label.
            ages = np.full(length, self.token_bins + 1, dtype=np.int64)
            response = ages[-response_len:]
            raw_ages = None
            bucket = self.seq_bins + 1
            if steps is None or len(steps) == 0:
                bucket = self.seq_bins
                ages.fill(self.token_bins)
            elif len(steps) == response_len and response_len <= length:
                versions = np.asarray(steps, dtype=np.int64)
                if versions.min() >= 0 and versions.max() <= self.version:
                    oldest = self.version - int(versions.min())
                    bucket = oldest if oldest < self.seq_bins else self.seq_bins + 2
                    np.subtract(self.version, versions, out=response)
                    if self.task_index:
                        raw_ages = response.copy()
                    response[response >= self.token_bins] = self.token_bins + 2
            d = old.flatten()[span].double() - rollout.flatten()[span].double()
            finite = valid & torch.isfinite(d)
            d = torch.where(finite, d, 0.0)
            rows = torch.stack(
                (
                    valid,
                    finite,
                    torch.expm1(d) - d,
                    d.clamp(-20, 20).exp() * finite,
                    valid & ~token_kept.flatten()[span].bool(),
                )
            )
            sums = rows.sum(dim=1)
            self.sums[bucket, :5] += sums
            has_tokens = valid.any()
            self.sums[bucket, 5] += has_tokens
            if sequence_veto is not None:
                # pack 尾部可能有独立的 padding 段，只遍历有版本记录的原始样本。
                kl = sequence_kl[i]
                finite_kl = torch.isfinite(kl)
                self.sums[bucket, 7:] += torch.stack(
                    (
                        has_tokens,
                        has_tokens & sequence_veto[i],
                        has_tokens & ~finite_kl,
                        torch.where(has_tokens & finite_kl, kl, 0.0).double(),
                        (valid & ~kept.flatten()[span].bool()).sum(),
                    )
                )
            if self.task_index:
                key = self.task_index[tasks[i]]
                task = self.task_sums[key]
                # BKL 前的有效监督位置。K3 需要两侧有限，熵只依赖训练侧。
                logp = old.flatten()[span].double()
                ok = valid & torch.isfinite(logp)
                task[:4] += torch.stack((sums[1], sums[2], ok.sum(), -logp.masked_fill(~ok, 0).sum()))
                if sequence_veto is not None:
                    task[4:6] += torch.stack((has_tokens, has_tokens & sequence_veto[i]))
                    self.bkl_scores.append(torch.where(has_tokens, kl, float("nan")))
                if raw_ages is not None:
                    # 只统计带版本的监督 token，溢出桶也保留实际年龄。
                    known = valid[-response_len:]
                    n = known.sum()
                    if (raw_ages == raw_ages[0]).all():
                        age_sum = n * int(raw_ages[0])
                    else:
                        age = torch.as_tensor(raw_ages, device=old.device)
                        age_sum = age.masked_fill(~known, 0).sum()
                    task[6:] += torch.stack((n, age_sum))
            # 单版本轨迹直接复用序列和，省去长序列的逐 token 拷贝和原子累加。
            if bucket < self.token_bins and (response == bucket).all():
                token_bins[bucket, :5] += sums
                continue
            age = torch.as_tensor(ages, device=old.device)
            if bucket < self.seq_bins:
                self.sums[bucket, 6] += (
                    age.masked_fill(~valid, -1).max() > age.masked_fill(~valid, self.token_bins + 3).min()
                )
            token_bins[:, :5].T.scatter_add_(1, age.expand_as(rows), rows)

    def scalars(self) -> dict[str, float]:
        """Sum numerators and denominators across DP before computing rates."""
        totals = self.sums.clone()
        if dist.is_initialized():
            dist.all_reduce(totals)
        seq_tensor, token_tensor = totals.split((self.seq_bins + 3, self.token_bins + 3))
        seq, token = seq_tensor.tolist(), token_tensor.tolist()
        result = {}
        total = sum(row[0] for row in token)
        for name, table in (("staleness", seq), ("token_staleness", token)):
            for idx, row in enumerate(table):
                n, finite, k3, ratio, rejected, count, _, bkl_n, vetoed, _, _, masked = row
                if idx >= len(table) - 3:
                    reason = ("unknown", "invalid", "overflow")[idx - len(table) + 3]
                    key = "seq_count" if name == "staleness" else "token_count"
                    result[f"{name}/{reason}/{key}"] = count if name == "staleness" else n
                    continue
                prefix = f"{name}/{idx}/"
                if name == "staleness":
                    result[prefix + "seq_count"] = count
                    result[prefix + "token_count"] = n
                    if bkl_n:
                        result[prefix + "bkl_veto_fraction"] = vetoed / bkl_n
                        result[prefix + "final_mask_fraction"] = masked / n
                    if finite:
                        result[prefix + "is_mean"] = ratio / finite
                else:
                    result[prefix + "token_share"] = n / total if total else 0.0
                if finite:
                    result[prefix + "mismatch_k3_kl"] = k3 / finite
                if n and self.kpop:
                    result[prefix + "kpop_mask_fraction"] = rejected / n
        if self.task_index:
            totals = self.task_sums.clone()
            if dist.is_initialized():
                dist.all_reduce(totals)
            for name, row in zip(self.task_index, totals.tolist(), strict=True):
                finite, k3, n, nll, seq_n, veto, known, age = row
                if n:
                    result[f"task_policy/entropy/{name}"] = nll / n
                if finite:
                    result[f"task_policy/k3_kl/{name}"] = k3 / finite
                if seq_n:
                    result[f"task_policy/bkl_veto_pct/{name}"] = 100 * veto / seq_n
                if known:
                    result[f"task_policy/staleness_mean/{name}"] = age / known
        sequences = sum(row[5] for row in seq[:-3])
        if sequences:
            result["staleness/mixed_version_seq_fraction"] = sum(row[6] for row in seq[:-3]) / sequences
        # 包长不等，必须先跨所有桶及 rank 累加序列数，再计算拒绝率。
        bkl_n, vetoed, invalid, kl_sum, masked = (sum(row[i] for row in seq) for i in range(7, 12))
        if self.kpop and total:
            result["train_policy/kpop_mask_fraction"] = sum(row[4] for row in seq) / total
        result["rollout_is/supervised_tokens"] = total
        result["rollout_is/accepted_tokens"] = total - sum(row[11] if row[7] else row[4] for row in seq)
        if bkl_n:
            prefix = "rollout_is/mismatch/rollout_is_veto_bernoulli_"
            result[prefix + "fraction"] = vetoed / bkl_n
            result[prefix + "nonfinite_fraction"] = invalid / bkl_n
            if bkl_n > invalid:
                result[prefix + "mean"] = kl_sum / (bkl_n - invalid)
            result["rollout_is/mismatch/rollout_is_final_masked_fraction"] = masked / total
        return result
