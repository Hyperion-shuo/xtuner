"""TestStalenessWriter
test_sequence_veto：按原始样本区分序列拒绝与 token 掩码。
test_packed_event：按重排后的 pack 及监督掩码写入实际 TensorBoard 事件。
"""

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from xtuner.v1._writer import get_writer
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.staleness import StalenessMetrics
from xtuner.v1.rl.trainer.train_batch import TrainBatch


class TestStalenessWriter:
    """覆盖真实打包、续写和事件回读。"""

    def test_packed_event(self, tmp_path):
        # 反向打包，插入的旧版本工具内容不参与 token 统计。
        states = []
        for uid, versions in enumerate(([3, 0, 3], [1])):
            response = [2] * len(versions)
            state = RolloutState(
                rollout_id=uid,
                group_id=uid,
                message=[{"role": "user", "content": "q"}],
                prompt_ids=[1, 1],
                response_ids=response,
                response_model_steps=versions,
            )
            labels = [-100, -100] + ([2, -100, 2] if uid == 0 else [2])
            state.set_training_fields(input_ids=[1, 1] + response, labels=labels, logprobs=[-1.0] * len(labels))
            states.append(state)
        batch = TrainBatch(
            states,
            RankPlan((0, 1), (((1, 0),),)),
            dict(
                rollout_idx=4, use_3d_position_ids=False, pack_loss_keys=["rollout_logprobs"], has_routed_experts=False
            ),
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=Qwen3Dense0P6BConfig(),
            teacher_loss_keys=[],
            distillation_config=None,
            track_versions=True,
        )
        pack = batch.materialize((1, 0))
        mask = pack.full_data["shifted_labels"].ne(-100)
        probs = pack.full_data["rollout_logprobs"]
        stats = StalenessMetrics((4, 4), batch.attrs["rollout_idx"], "cpu")
        stats.observe(batch.pack_versions(pack), probs, probs, mask, mask)
        batch.close()
        writer = get_writer(writer_type="tensorboard", log_dir=tmp_path)
        writer.add_scalars(tag_scalar_dict=stats.scalars(), global_step=4)
        writer.close()
        events = EventAccumulator(str(tmp_path)).Reload()
        assert events.Scalars("staleness/3/token_count")[0].value == 2
        assert events.Scalars("staleness/2/token_count")[0].value == 1
        assert events.Scalars("staleness/mixed_version_seq_fraction")[0].value == 0
        event = events.Scalars("token_staleness/0/token_share")[0]
        assert event.step == 4
        torch.testing.assert_close(event.value, 2 / 3)

    def test_sequence_veto(self):
        # 两条序列共享同一桶，第二条全部拒绝且含无效值，第一条只拒绝一个 token。
        stats = StalenessMetrics((3, 3), 1, "cpu")
        x = torch.zeros(1, 5)
        stats.observe(
            [(3, 3, [0] * 3), (2, 2, [0] * 2)],
            x,
            x,
            torch.ones_like(x, dtype=torch.bool),
            torch.tensor([[0, 1, 1, 0, 0]]),
            token_kept=torch.tensor([[0, 1, 1, 1, 1]]),
            sequence_veto=torch.tensor([False, True]),
            sequence_kl=torch.tensor([0.0, float("inf")]),
        )
        result = stats.scalars()
        assert result["staleness/0/bkl_veto_fraction"] == 0.5
        assert result["staleness/0/kpop_mask_fraction"] == 0.2
        assert result["token_staleness/0/kpop_mask_fraction"] == 0.2
        assert result["staleness/0/final_mask_fraction"] == 0.6
        assert result["rollout_is/mismatch/rollout_is_veto_bernoulli_nonfinite_fraction"] == 0.5
