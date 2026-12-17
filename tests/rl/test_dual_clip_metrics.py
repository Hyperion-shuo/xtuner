"""TestDualClipMetrics
test_chunked_mask：严格阈值、忽略标签、原有指标与梯度
test_distributed：不同 rank 的有效 token 数不等时按全局计数归约
"""

import pytest
import torch
import torch.distributed as dist

from xtuner.v1.rl.loss import GRPOLossConfig


def run_update(labels, *, enabled=True, threshold=3.0, expected=None):
    policy = dict(loss_type="mask_pg", cliprange_low=0.2, cliprange_high=0.28, clip_ratio_c=threshold)
    if enabled:
        policy["log_dual_clip_frac"] = True
    cfg = GRPOLossConfig(mode="chunk", chunk_size=2, policy_loss_cfg=policy)
    hidden = torch.zeros(1, 6, 2, requires_grad=True)
    ratios = torch.tensor([[4.0, 3.0, 5.0, 0.6, 1.0, 9.0]])
    data = dict(
        shifted_labels=torch.tensor([labels]),
        old_logprobs=hidden.detach().log_softmax(-1)[..., 0] - ratios.log(),
        advantages=torch.tensor([[1.0, -1.0, -1.0, 1.0, 1.0, 1.0]]),
    )
    ctx = cfg.build(data, device="cpu")
    if expected is not None:
        cfg.start_retention(2, "cpu")
        ctx.bind_retention((0, 1), (3, 2), 2, None)
    ctx.build_batches([ctx])
    loss, (_, info) = ctx.forward(hidden, torch.eye(2))
    loss.backward()
    if expected is not None:
        assert cfg.finish_retention() == expected
    return cfg.finalize_metrics(info.get(), "cpu"), loss.detach(), hidden.grad


def distributed_case(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        labels = [0, -100, -100, -100, -100, -100] if rank == 0 else [-100, 0, 0, 0, 0, -100]
        metrics, _, _ = run_update(labels)
        assert metrics["reduced_train_policy_dual_clip_frac"] == pytest.approx(2 / 5)
    finally:
        dist.destroy_process_group()


class TestDualClipMetrics:
    """验证 CISPO 屏蔽比例的训练步统计。"""

    def test_chunked_mask(self):
        # 正负优势各命中一次，等于阈值和被忽略的位置都不计入分子。
        labels = [0, 0, 0, 0, 0, -100]
        metrics, loss, grad = run_update(labels, expected=[1, 2])
        baseline, old_loss, old_grad = run_update(labels, enabled=False)
        assert metrics.pop("reduced_train_policy_dual_clip_frac") == pytest.approx(2 / 5)
        assert metrics == baseline
        assert metrics["reduced_train_policy_clip_frac_high"] == pytest.approx(3 / 5)
        torch.testing.assert_close(loss, old_loss, rtol=0, atol=0)
        torch.testing.assert_close(grad, old_grad, rtol=0, atol=0)
        assert run_update(labels, threshold=4.5)[0]["reduced_train_policy_dual_clip_frac"] == pytest.approx(1 / 5)
        assert run_update([-100] * 6)[0]["reduced_train_policy_dual_clip_frac"] == 0.0

    def test_distributed(self, tmp_path):
        # 两个 rank 分别命中 1/1 和 1/4，按全局 token 数计算。
        torch.multiprocessing.start_processes(
            distributed_case, args=(str(tmp_path / "store"),), nprocs=2, start_method="fork"
        )
