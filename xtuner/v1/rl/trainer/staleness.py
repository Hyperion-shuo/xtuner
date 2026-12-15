"""Actor diagnostics for the oldest response version and each supervised token."""

import numpy as np
import torch
import torch.distributed as dist


def bucket_counts(strategy, sync_interval: int) -> tuple[int, int]:
    """Replay expires ages >= threshold, so the threshold is the number of bins."""
    from xtuner.v1.rl.agent_loop_manager.produce_utils import calculate_stale_threshold

    seq = calculate_stale_threshold(strategy.max_staleness, sync_interval)
    limit = strategy.max_token_staleness
    return seq, seq if limit is None else min(seq, calculate_stale_threshold(limit, sync_interval))


class StalenessMetrics:
    """One actor step. Only one replica observes each gathered pack; all ranks reduce."""

    def __init__(self, counts: tuple[int, int], train_step: int, device):
        self.seq_bins, self.token_bins = counts
        self.version = train_step - 1
        # Columns: supervised, finite, K3 sum, IS sum, rejected, sequences, mixed.
        self.sums = torch.zeros((sum(counts) + 6, 7), dtype=torch.float64, device=device)

    @torch.no_grad()
    def observe(self, samples, old, rollout, mask, kept):
        """Align response versions to the suffix of each independently shifted sample."""
        offset = 0
        token_bins = self.sums[self.seq_bins + 3 :]
        for length, response_len, steps in samples:
            span = slice(offset, offset + length)
            offset += length
            valid = mask.flatten()[span]
            if length == 0:
                continue
            # Response versions align to the suffix after removing the first label.
            ages = np.full(length, self.token_bins + 1, dtype=np.int64)
            response = ages[-response_len:]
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
                    valid & ~kept.flatten()[span].bool(),
                )
            )
            sums = rows.sum(dim=1)
            self.sums[bucket, :5] += sums
            self.sums[bucket, 5] += valid.any()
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
            for idx, (n, finite, k3, ratio, rejected, count, _) in enumerate(table):
                if idx >= len(table) - 3:
                    reason = ("unknown", "invalid", "overflow")[idx - len(table) + 3]
                    key = "seq_count" if name == "staleness" else "token_count"
                    result[f"{name}/{reason}/{key}"] = count if name == "staleness" else n
                    continue
                prefix = f"{name}/{idx}/"
                if name == "staleness":
                    result[prefix + "seq_count"] = count
                    result[prefix + "token_count"] = n
                    if finite:
                        result[prefix + "is_mean"] = ratio / finite
                else:
                    result[prefix + "token_share"] = n / total if total else 0.0
                if finite:
                    result[prefix + "mismatch_k3_kl"] = k3 / finite
                if n:
                    result[prefix + "kpop_mask_fraction"] = rejected / n
        sequences = sum(row[5] for row in seq[:-3])
        if sequences:
            result["staleness/mixed_version_seq_fraction"] = sum(row[6] for row in seq[:-3]) / sequences
        return result
