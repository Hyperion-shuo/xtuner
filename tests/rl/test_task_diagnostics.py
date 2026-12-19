"""Per-harness observations with packed sequences, duplicate TP shards and tool replies."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.rl.observability import Observation
from xtuner.v1.rl.observability.model import ModelRequest
from xtuner.v1.rl.trainer.controller import TrainingController, _retention_metrics
from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan
from xtuner.v1.rl.trainer.staleness import StalenessMetrics, bkl_percentiles


def test_tools_use_only_completed_pairs(tmp_path):
    observation = Observation(tmp_path, {"run_id": "run", "session_id": "s"}, "model")

    def record(i, value, missing=False):
        calls = [{"id": f"{i}-{n}", "function": {"name": "run", "arguments": str(n)}} for n in range(2)]
        assistant = {"role": "assistant", "content": "sensitive", "tool_calls": calls}
        history = [assistant] + [{"role": "tool", "tool_call_id": c["id"], "content": value} for c in reversed(calls)]
        with ModelRequest(observation) as metrics:
            metrics.admitted(str(i), 0)
            metrics.observe_tools(history[:-1] if missing else history, assistant)
            metrics.data["trace_committed"] = True

    record(1, "same")
    record(2, "same")
    record(3, "changed")
    record(4, "same", True)
    contents = next(tmp_path.glob("events.*.jsonl")).read_text()
    assert "sensitive" not in contents
    rows = [e["data"] for e in map(json.loads, contents.splitlines()) if e["event"] == "model_request"]
    assert all(row["tool_turn"] is True for row in rows)
    a, b, c, d = [row["previous_tool_turn"] for row in rows]
    assert a and a == b and a != c and d is None


def test_task_statistics_before_policy_filter():
    stats = StalenessMetrics((3, 3), 5, "cpu", task_names=("cc", "native", "empty"))
    old = torch.tensor([[-1.0, -7.0, -3.0, -2.0, -2.0, -9.0]])
    mask = torch.tensor([[True, False, True, True, True, False]])
    # First sequence is vetoed. Invalid positions and padding cannot contribute to entropy or age.
    stats.observe(
        [(3, 3, [4, 1, 0]), (2, 2, [3, 3])],
        old,
        torch.full_like(old, -2.0),
        mask,
        torch.tensor([[0, 0, 0, 1, 1, 0]]),
        tasks=["native", "cc"],
        sequence_veto=torch.tensor([True, False]),
        sequence_kl=torch.tensor([0.3, 0.0]),
    )
    r = stats.scalars()
    assert r["task_policy/staleness_mean/native"] == 2
    assert r["task_policy/staleness_mean/cc"] == 1
    assert r["task_policy/entropy/native"] == 2
    assert r["task_policy/k3_kl/native"] == pytest.approx(math.cosh(1) - 1)
    assert r["task_policy/bkl_veto_pct/native"] == 100
    assert r["task_policy/bkl_veto_pct/cc"] == 0
    assert torch.stack(stats.bkl_scores).tolist() == pytest.approx([0.3, 0.0])
    assert not any(k.endswith("/empty") for k in r)


def test_bkl_distribution_is_global_and_pre_veto():
    assert not bkl_percentiles([])
    assert not bkl_percentiles([math.nan, math.inf])
    values = bkl_percentiles([0.0001, 0.0002, 0.001, math.nan, math.inf])
    prefix = "rollout_is/mismatch/rollout_is_veto_bernoulli_"
    assert values[prefix + "p50"] == pytest.approx(0.0002)
    assert values[prefix + "p99"] == pytest.approx(0.000984)


def test_task_batch_after_masks():
    items = [SimpleNamespace(task_name=name) for name in ["cc", "cc", "cc", "native", "native"]]
    groups = [dict(rewards=[0.25, 0.75], cluster_indices=idx) for idx in ([0, 1, 0], [0, 1])]
    plan = PackPlan(ranks=(RankPlan((0, 1, 3), ()), RankPlan((2, 4), ())), metrics={})
    logs = [
        dict(retained_tokens=(rank, counts))
        for shards in (([0, 1, 1], [0, 2, 0]), ([2, 0], [2, 0]))
        for _ in range(2)
        for rank, counts in enumerate(shards)
    ]
    result = _retention_metrics(dict(rollout_items=items, reward_groups=groups), plan, logs, ("cc", "native", "empty"))
    assert result["task_batch/token_pct/cc"] == 87.5
    assert result["task_policy/group_variation_retained_pct/cc"] == 100
    assert result["task_policy/group_variation_retained_pct/native"] == 0
    assert "task_policy/group_variation_retained_pct/empty" not in result


def test_group_share_without_policy_masks():
    task_names = ("cc", "native", "empty")
    items = [
        SimpleNamespace(
            task_name=n,
            train_meta=SimpleNamespace(prompt_length=1, supervised_tokens=2),
            extra_fields={},
            num_tokens=3,
        )
        for n in ("cc", "cc", "native")
    ]
    prepared = dict(
        rollout_items=items,
        reward_groups=[dict(cluster_indices=[0, 0]), dict(cluster_indices=[0])],
        cluster_rewards=[0.5, 1.0],
        distillation_reward_observations=[],
    )
    result = TrainingController([])._build_trainer_log_info(
        prepared, PackPlan(ranks=(), metrics={}), [], [1.0, 1.0, 1.0], task_names=task_names
    )
    assert result["task_batch/group_pct/cc"] == 50
    assert result["task_batch/group_pct/empty"] == 0
    assert "task_batch/token_pct/cc" not in result


def test_text_actions_require_tool_result():
    for content, valid in [("Invalid action.", False), ("<python_output>done</python_output>", True)]:
        request = ModelRequest(Observation(None, {"run_id": "run"}, "model"))
        request.observe_tools(
            [{"role": "assistant", "content": "<python>pass</python>"}, {"role": "user", "content": content}],
            {},
            ("<python_output>",),
        )
        assert bool(request.data.get("previous_text_turn")) == valid
