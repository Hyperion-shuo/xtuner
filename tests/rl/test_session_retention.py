"""TestSessionRetention
test_group_masks 在 DP、SP 与 TP 上合并分支，按 session 与 group 统计。
test_sp_split 对齐真实序列分片和末尾填充。
"""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.rl.loss import GRPOLossConfig
from xtuner.v1.rl.trainer.controller import _retention_metrics
from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan


def run_sp(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        cfg = GRPOLossConfig(policy_loss_cfg=dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2))
        data = dict(shifted_labels=torch.zeros(1, 5, dtype=torch.long), advantages=torch.ones(1, 5))
        ctx = cfg.build(data, sp_mesh=mesh, device="cpu")
        ctx.bind_retention((1, 0), (4, 1), 2, mesh)
        assert ctx.loss_kwargs.retention_indices.tolist() == ([[1, 1, 1]] if rank == 0 else [[1, 0, 2]])
        ctx.bind_retention((), (), 2, mesh)
        assert ctx.loss_kwargs.retention_indices.tolist() == [[2, 2, 2]]
    finally:
        dist.destroy_process_group()


class TestSessionRetention:
    """验证实际掩码从监督分段到完整会话的映射。"""

    def test_group_masks(self):
        # 第一组的一条正样本跨 DP 分成两段，第二组全被屏蔽，TP 副本不得重复计数。
        items = [SimpleNamespace(train_meta=SimpleNamespace(supervised_tokens=4)) for _ in range(5)]
        groups = [dict(rewards=[1, 0], cluster_indices=ids) for ids in ([0, 1, 0], [0, 1])]
        plan = PackPlan(ranks=(RankPlan((0, 1, 3), ()), RankPlan((2, 4), ())), metrics={})
        logs = [
            dict(retained_tokens=(rank, counts))
            for shards in (([0, 1, 0], [0, 2, 0]), ([2, 0], [2, 0]))
            for _ in range(2)
            for rank, counts in enumerate(shards)
        ]
        metrics = _retention_metrics(dict(rollout_items=items, reward_groups=groups), plan, logs)
        assert metrics == {
            "train_policy/session_retained_ratio": 0.5,
            "train_policy/session_fully_masked_ratio": 0.5,
            "train_policy/group_retained_ratio": 0.5,
            "train_policy/group_both_rewards_retained_ratio": 0.5,
            "train_policy/positive_token_retained_ratio": 4 / 12,
            "train_policy/negative_token_retained_ratio": 3 / 8,
        }

    def test_sp_split(self, tmp_path):
        # 分支跨越 SP 边界，最后一个位置是 padding。
        torch.multiprocessing.start_processes(run_sp, args=(str(tmp_path / "store"),), nprocs=2, start_method="fork")
