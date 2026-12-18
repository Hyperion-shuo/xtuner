"""TestGlobalUpdateWriter
test_updates 核对两种算法的双写、rank 去重与按步输出。
test_single_writer 核对原单写行为。
"""

import json
from types import SimpleNamespace

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from xtuner.v1._writer import get_writer
from xtuner.v1.train.rl_trainer import BaseRLTrainer


class TestGlobalUpdateWriter:
    """回读真实 JSONL 与 TensorBoard 事件。"""

    @pytest.mark.parametrize("dppo", [False, True])
    def test_updates(self, tmp_path, dppo):
        # 两个 worker 的全局标量只写一次，第二个 worker 的局部指标仍独立记录。
        writer = get_writer(writer_type="jsonl+tensorboard", log_dir=tmp_path)
        trainer = SimpleNamespace(_exp_tracker=writer, _global_train_step=0, _display_all_workers_log=True)
        stats = (
            {"dppo_masked_frac": 0.1, "staleness/1/dppo_div_mean": 0.3}
            if dppo
            else {"reduced_train_policy_dual_clip_frac": 0.01}
        )
        rows = [{"train_metrics": [dict(stats, grad_norm=3.0), dict(stats, grad_norm=1.0)]} for _ in range(2)]
        BaseRLTrainer._log_mini_batch_metrics(trainer, rows)
        writer.add_scalar(tag="staleness/1/seq_count", scalar_value=3, global_step=1)
        writer.close()
        seen = {}
        for line in (tmp_path / "tracker.jsonl").read_text().splitlines():
            row = json.loads(line)
            step = row.pop("step")
            for key, value in row.items():
                assert (key, step) not in seen
                seen[key, step] = value
        events = EventAccumulator(str(tmp_path)).Reload()
        tb = [(tag, e.step, e.value) for tag in events.Tags()["scalars"] for e in events.Scalars(tag)]
        assert len(tb) == len(seen) == (9 if dppo else 7)
        assert {(k, i): v for k, i, v in tb} == pytest.approx(seen)
        assert (("train_policy/dppo_masked_frac", 2) in seen) == dppo
        assert (("train_policy/dual_clip_frac", 1) in seen) != dppo
        assert (("staleness/1/dppo_div_mean", 2) in seen) == dppo

    @pytest.mark.parametrize("mode", ["jsonl", "tensorboard"])
    def test_single_writer(self, tmp_path, mode):
        # 其他任务沿用单写时只生成指定格式。
        writer = get_writer(writer_type=mode, log_dir=tmp_path)
        writer.add_scalar(tag="x", scalar_value=1.0, global_step=1)
        writer.close()
        assert (tmp_path / "tracker.jsonl").exists() == (mode == "jsonl")
        assert bool(list(tmp_path.glob("events.out*"))) == (mode == "tensorboard")
