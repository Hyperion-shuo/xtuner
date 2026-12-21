"""Public Trie writes and observed exports preserve real sampling provenance.

- TestAssistantContinuation
  - test_continuation 验证准备结果复用与回退时的父请求匹配、工具参数、真实输入、掩码和跨版本轨迹。
  - test_shared_stop_continuation 验证停止符去重后的续写前缀和两条分支打包后的监督位置。
"""

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import ray
from mini_agent import Failure

from xtuner.v1.rl.rollout.trace_store import (
    RolloutTraceStore,
    ShardedTraceStoreHandle,
    TokenizedSegment,
    slice_delta_after_prefix,
)


@pytest.fixture(scope="module")
def cpu_ray():
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-traces-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()


@pytest.fixture
def store(cpu_ray, request):
    count = getattr(request, "param", 1)
    actors = [RolloutTraceStore.remote(shard_count=count) for _ in range(count)]
    yield actors[0] if count == 1 else ShardedTraceStoreHandle(actors)
    for actor in actors:
        ray.kill(actor, no_restart=True)


def segment(text, tokens, rid, step, *, assistant=False, logprobs=None, expert=None):
    return TokenizedSegment(
        text=text,
        token_ids=tokens,
        labels=list(tokens) if assistant else [-100] * len(tokens),
        logprobs=logprobs or [0.0] * len(tokens),
        request_id=rid,
        model_step=step,
        expert_key=expert,
        routed_experts_shared=True,
    )


def write_turn(store, sid, prefix, segments, messages, *, tools=None, finish="stop"):
    """Write actual input deltas and a terminal through the baseline public API."""
    segments[-1].messages = messages
    segments[-1].tools = tools
    segments[-1].finish_reason = finish
    for item in segments:
        prefix += item.text
        ray.get(store.insert.remote(sid, prefix, item))


def test_linear_export_preserves_tokens_logprobs_versions_experts_and_terminal(store):
    experts = [ray.put(np.array([i], dtype=np.int64)) for i in range(4)]
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}]
    write_turn(
        store,
        "s",
        "",
        [
            segment("P", [11, 12], "r0", 0, expert=experts[0]),
            segment("A", [21], "r0", 0, assistant=True, logprobs=[-0.3], expert=experts[1]),
        ],
        messages,
    )
    write_turn(
        store,
        "s",
        "PA",
        [
            segment("T", [13], "r1", 1, expert=experts[2]),
            segment("B", [22, 23], "r1", 1, assistant=True, logprobs=[-0.4, -0.5], expert=experts[3]),
        ],
        [*messages, {"role": "tool", "content": "result"}, {"role": "assistant", "content": "b"}],
        finish="length",
    )
    result = ray.get(store.export_session.remote("s", ["r0", "r1"], require_routed_experts=True))
    assert not isinstance(result, Failure), result
    assert len(result) == 1
    trace = result[0]
    assert trace["input_ids"] == [11, 12, 21, 13, 22, 23]
    assert trace["labels"] == [-100, -100, 21, -100, 22, 23]
    assert trace["logprobs"] == [0, 0, -0.3, 0, -0.4, -0.5]
    assert trace["prompt_ids"] == [11, 12]
    assert trace["response_ids"] == [21, 13, 22, 23]
    assert trace["response_model_steps"] == [0, 1, 1, 1]
    assert trace["request_ids"] == ["r0", "r1"]
    assert trace["routed_experts"] == experts
    assert trace["routed_experts_shared"] is True
    assert trace["finish_reason"] == "length"
    with_stats, stats = ray.get(
        store.export_session.remote("s", ["r0", "r1"], require_routed_experts=True, return_stats=True)
    )
    assert with_stats == result
    assert stats == {
        "observed_generated_tokens": 3,
        "supervised_tokens": 3,
        "dropped_generated_tokens": 0,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
        "rollback_dropped_request_ids": [],
        "unpromoted_ancestor_request_ids": [],
    }
    assert ray.get(store.keys.remote("s")) == ["P", "PA", "PAT", "PATB"]
    prefix, cached = ray.get(store.search.remote("s", "PATBmore", filter_none=True))
    assert prefix == "PATB"
    assert [token for node in cached for token in node.value.token_ids] == trace["input_ids"]
    ray.get(store.release_sessions.remote(["s"]))
    assert ray.get(store.list_sessions.remote()) == []
    assert [value.tolist() for value in ray.get(experts)] == [[0], [1], [2], [3]]


def test_repeated_full_text_is_rejected_without_overwriting_the_original(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "same"}]
    write_turn(
        store, "s", "", [segment("P", [11], "first", 0), segment("A", [21], "first", 0, assistant=True)], messages
    )
    with pytest.raises(ValueError, match="Conflicting trace write.*first.*second"):
        write_turn(store, "s", "P", [segment("A", [51], "second", 1, assistant=True)], messages)
    original = ray.get(store.export_training_trace.remote("s", "PA", expected_request_ids=["first"]))
    assert original["response_ids"] == [21]
    assert original["response_model_steps"] == [0]
    assert ray.get(store.export_partial_training_trace.remote("s"))["response_ids"] == [21]
    assert len(ray.get(store.export_session.remote("s", ["first"]))) == 1
    missing = ray.get(store.export_session.remote("s", ["first", "second"]))
    assert isinstance(missing, Failure) and missing.code == "TRACE_INCOMPLETE"


@pytest.mark.parametrize(
    "corruption",
    [
        "request_id",
        "model_step",
        "prompt_request_id",
        "prompt_model_step",
        "terminal_messages",
        "terminal_finish",
        "mixed_experts",
        "assistant_head",
    ],
)
def test_committed_errors_propagate_instead_of_becoming_incomplete_samples(store, corruption):
    first = segment("P", [11], "r0", 0)
    response = segment("A", [21], "r0", 0, assistant=True)
    if corruption == "request_id":
        response.request_id = None
    elif corruption == "model_step":
        response.model_step = None
    elif corruption == "prompt_request_id":
        first.request_id = None
    elif corruption == "prompt_model_step":
        first.model_step = None
    elif corruption == "mixed_experts":
        first.expert_key = ray.put(np.array([0]))
    elif corruption == "assistant_head":
        first.labels = [11]
    write_turn(
        store,
        "s",
        "",
        [first, response],
        None
        if corruption == "terminal_messages"
        else [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
        finish=None if corruption == "terminal_finish" else "stop",
    )
    with pytest.raises((ValueError, RuntimeError), match="provenance|routed_experts|not a prompt"):
        ray.get(store.export_session.remote("s", ["r0"]))


@pytest.mark.parametrize("required", [False, True])
def test_export_requires_real_routes_only_when_requested(store, required):
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "r0", 0), segment("A", [21], "r0", 0, assistant=True)],
        [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
    )
    result = ray.get(store.export_session.remote("s", ["r0"], require_routed_experts=required))
    if required:
        assert isinstance(result, Failure) and result.code == "TRACE_INCOMPLETE"
    else:
        assert result[0]["routed_experts"] is None


def test_branch_export_claims_shared_ancestor_loss_once_and_trims_unobserved_leaf(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}]
    write_turn(
        store, "s", "", [segment("P", [11], "root", 0), segment("A", [21], "root", 0, assistant=True)], messages
    )
    for rid, tail, token in (("left", "L", 22), ("right", "R", 24)):
        write_turn(
            store,
            "s",
            "PA",
            [segment(tail, [13], rid, 1), segment("B", [token], rid, 1, assistant=True)],
            [*messages, {"role": "tool", "content": tail}, {"role": "assistant", "content": rid}],
        )
    traces, stats = ray.get(store.export_session.remote("s", ["root", "left", "right"], return_stats=True))
    assert len(traces) == 2
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 24]
    assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 3
    assert stats["dropped_generated_tokens"] == 0
    masked, counts = ray.get(store.export_session.remote("s", masked_request_ids=["root"], return_stats=True))
    assert counts["masked_request_tokens"] == counts["dropped_generated_tokens"] == 1
    assert counts["supervised_tokens"] == 2
    for part in masked:
        original = next(t for t in traces if t["request_ids"] == part["request_ids"])
        assert part == {**original, "labels": [-100, -100, -100, original["input_ids"][-1]]}
    assert isinstance(ray.get(store.export_session.remote("s", masked_request_ids=["unknown"])), Failure)
    trimmed = ray.get(store.export_session.remote("s", ["root", "left"]))
    assert len(trimmed) == 1
    assert trimmed[0]["request_ids"] == ["root", "left"]
    assert trimmed[0]["labels"] == [-100, 21, -100, 22]
    assert len(ray.get(store.export_session.remote("s", None))) == 2
    for observed in ([], ["root", "missing"], ["root", "root"], ["left"]):
        failure = ray.get(store.export_session.remote("s", observed))
        assert isinstance(failure, Failure) and failure.code == "TRACE_INCOMPLETE"
        assert ray.get(store.export_session.remote("s", observed, return_stats=True)) == failure


def test_rollback_is_opt_in_and_does_not_add_format_masks_to_retained_branches(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad", 0), segment("bad", [21], "bad", 0, assistant=True)],
        [task, {"role": "assistant", "content": "no tool call", "extra": {"interrupt_type": "FormatError"}}],
    )
    write_turn(
        store,
        "s",
        "P",
        [segment("feedback", [13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "format feedback"}, {"role": "assistant", "content": "ok"}],
    )
    retained = ray.get(store.export_session.remote("s", ["bad", "retry"]))
    assert sorted(label for trace in retained for label in trace["labels"] if label != -100) == [21, 22]
    rolled_back = ray.get(store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True))
    assert len(rolled_back) == 1
    # The real path reuses bad's prompt, so its owner remains in provenance.
    assert rolled_back[0]["request_ids"] == ["bad", "retry"]
    assert rolled_back[0]["labels"] == [-100, -100, 22]
    _, stats = ray.get(
        store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True, return_stats=True)
    )
    assert stats["rollback_dropped_request_ids"] == ["bad"]
    assert stats["rollback_dropped_tokens"] == 1
    assert stats["unpromoted_ancestor_tokens"] == 0
    again = ray.get(store.export_session.remote("s", ["bad", "retry"]))
    assert sorted(label for trace in again for label in trace["labels"] if label != -100) == [21, 22]


def test_rollback_records_retracted_request_when_a_retained_leaf_covers_its_response(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad", 0), segment("A", [21], "bad", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad"}],
    )
    # Message selection withdraws the old terminal while the rendered path reuses it.
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [12], "retry", 1), segment("B", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    observed = ["bad", "retry"]
    traces, stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True))
    assert traces[0]["labels"] == [-100, 21, -100, 22]
    assert stats == {
        "observed_generated_tokens": 2,
        "supervised_tokens": 2,
        "dropped_generated_tokens": 0,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
        "rollback_dropped_request_ids": ["bad"],
        "unpromoted_ancestor_request_ids": [],
    }


def test_rollback_preserves_ambiguous_siblings(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad1", 0), segment("A", [21], "bad1", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad1"}],
    )
    # This branch borrows only bad1's prompt. Claiming by request ID would
    # incorrectly mask bad1's unique response after a longer branch exports.
    write_turn(
        store,
        "s",
        "P",
        [segment("B", [23], "bad2", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad2"}],
    )
    write_turn(
        store,
        "s",
        "P",
        [segment("feedback", [13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    traces = ray.get(store.export_session.remote("s", ["bad1", "bad2", "retry"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 23]


@pytest.mark.parametrize("different", ["tools", "history"])
def test_rollback_preserves_different_tools_or_history(store, different):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "old", 0), segment("A", [21], "old", 0, assistant=True)],
        [task, {"role": "assistant", "content": "old"}],
    )
    history = [{"role": "user", "content": "different"}] if different == "history" else [task]
    write_turn(
        store,
        "s",
        "",
        [segment("Q", [12], "new", 1), segment("B", [22], "new", 1, assistant=True)],
        [*history, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "new"}],
        tools=[{"name": "changed"}] if different == "tools" else None,
    )
    traces = ray.get(store.export_session.remote("s", ["old", "new"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22]


def test_rollback_does_not_promote_an_original_internal_request_to_a_leaf(store):
    task = {"role": "user", "content": "task"}
    messages = [task, {"role": "assistant", "content": "root"}]
    write_turn(
        store, "s", "", [segment("P", [11], "root", 0), segment("A", [21, 24], "root", 0, assistant=True)], messages
    )
    child_history = [*messages, {"role": "tool", "content": "result"}]
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [13], "child", 0), segment("bad", [22, 25, 26], "child", 0, assistant=True)],
        [*child_history, {"role": "assistant", "content": "bad"}],
    )
    # The changed rendered prefix is an independent branch; the transcript
    # uniquely replaces the child's terminal assistant response.
    write_turn(
        store,
        "s",
        "",
        [segment("Q", [14], "retry", 1), segment("ok", [23], "retry", 1, assistant=True)],
        [*child_history, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    observed = ["root", "child", "retry"]
    traces, stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True))
    assert len(traces) == 1
    assert traces[0]["request_ids"] == ["retry"]
    assert traces[0]["labels"] == [-100, 23]
    assert stats == {
        "observed_generated_tokens": 6,
        "supervised_tokens": 1,
        "dropped_generated_tokens": 5,
        "rollback_dropped_tokens": 3,
        "unpromoted_ancestor_tokens": 2,
        "rollback_dropped_request_ids": ["child"],
        "unpromoted_ancestor_request_ids": ["root"],
    }
    assert stats["supervised_tokens"] + stats["rollback_dropped_tokens"] + stats["unpromoted_ancestor_tokens"] == 6

    unfiltered, unfiltered_stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=False, return_stats=True)
    )
    assert len(unfiltered) == 2
    assert unfiltered_stats["observed_generated_tokens"] == unfiltered_stats["supervised_tokens"] == 6
    assert unfiltered_stats["dropped_generated_tokens"] == 0


def test_zero_token_response_keeps_prompt_out_of_generated_counts(store):
    # SessionServer can commit an empty response's termination on the input delta.
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11, 12], "empty", 0)],
        [{"role": "user", "content": "task"}, {"role": "assistant", "content": ""}],
        finish="length",
    )
    traces, stats = ray.get(store.export_session.remote("s", ["empty"], return_stats=True))
    assert traces[0]["input_ids"] == [11, 12]
    assert traces[0]["labels"] == [-100, -100]
    assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 0
    assert stats["dropped_generated_tokens"] == 0
    assert stats["unpromoted_ancestor_request_ids"] == stats["rollback_dropped_request_ids"] == []


def test_rollback_can_leave_no_original_leaf_and_still_accounts_for_all_tokens(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "retry", 0), segment("A", [21], "retry", 0, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [12], "bad", 1), segment("B", [22, 23], "bad", 1, assistant=True)],
        [task, {"role": "assistant", "content": "bad"}],
    )
    # The explicit observation order can differ from the write order.
    observed = ["bad", "retry"]
    traces, stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True)) == []
    assert stats == {
        "observed_generated_tokens": 3,
        "supervised_tokens": 0,
        "dropped_generated_tokens": 3,
        "rollback_dropped_tokens": 2,
        "unpromoted_ancestor_tokens": 1,
        "rollback_dropped_request_ids": ["bad"],
        "unpromoted_ancestor_request_ids": ["retry"],
    }


def test_legacy_strict_and_partial_exports_share_the_same_trie(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "reply"}]
    write_turn(
        store, "s", "", [segment("P", [11], "first", 0), segment("A", [21], "first", 0, assistant=True)], messages
    )
    write_turn(store, "s", "P", [segment("B", [51], "second", 1, assistant=True)], messages)
    first = ray.get(store.export_training_trace.remote("s", "PA", expected_request_ids=["first"]))
    assert first["response_ids"] == [21]
    assert ray.get(store.export_partial_training_trace.remote("s"))["response_ids"] == [51]
    second = ray.get(store.export_training_trace.remote("s", "PB", expected_request_ids=["first", "second"]))
    assert second["request_ids"] == ["first", "second"]
    assert second["response_model_steps"] == [1]
    assert ray.get(store.keys.remote("s")) == ["P", "PA", "PB"]


class TestAssistantContinuation:
    """验证同一会话内的原始采样、输入掩码和跨版本路由。"""

    @pytest.mark.parametrize("store", [1, 4], indirect=True)
    def test_shared_stop_continuation(self, store) -> None:
        # 工具停止符已由模型生成，下一轮只编码回执，但树边仍保留模板的换行和停止符。
        from xtuner.v1.data_proto.rl_data import RolloutState
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments
        from xtuner.v1.rl.distillation import DistillationTrainerAdapter
        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch

        stop = "<|observation|>"
        history = [{"role": "assistant", "content": "call"}, {"role": "tool", "content": "result"}]
        call = segment("call", [2, 154829], "tool", 0, assistant=True)
        call.shared_stop_text = stop
        write_turn(store, "s", "", [segment("P", [1], "tool", 0), call], history[:1])
        prompt = "Pcall\n" + stop + "result"
        prefix = ray.get(store.search_text.remote("s", prompt, "prepare"))
        delta = slice_delta_after_prefix(prompt, prefix.matched_chars, prefix.shared_stop_text)
        assert delta == "result"
        ray.get(store.insert.remote("s", prompt, segment(delta, [3], "parent", 0)))
        cut = segment("\x00parent:truncated/", [4, 5], "parent", 0, assistant=True)
        parent = [*history, {"role": "assistant", "reasoning_content": "cut", "content": ""}]
        write_turn(store, "s", prompt, [cut], parent, finish="length")

        key, ids, _ = ray.get(store.continuation_path.remote("s", "parent", history, None))
        assert ids == [1, 2, 154829, 3, 4, 5]
        assert key == prompt + cut.text
        suffix = segment("\x00child:suffix/", [6], "child", 1)
        reply = segment("output/", [7], "child", 1, assistant=True)
        write_turn(store, "s", key, [suffix, reply], [*history, {"role": "assistant", "content": "done"}])
        (trace,) = ray.get(store.export_session.remote("s", ["tool", "parent", "child"]))
        assert trace["request_ids"] == ["tool", "parent", "child"]
        assert trace["input_ids"] == ids + [6, 7]
        assert trace["labels"] == [-100, 2, 154829, -100, 4, 5, -100, 7]

        # 两次续写使用相同提示，保留两条完整前缀，仅首个导出段监督共同祖先。
        branch = segment("\x00other:suffix/", [6], "other", 1)
        answer = segment("output/", [8], "other", 1, assistant=True)
        write_turn(store, "s", key, [branch, answer], [*history, {"role": "assistant", "content": "other"}])
        traces, stats = ray.get(
            store.export_session.remote("s", ["tool", "parent", "child", "other"], return_stats=True)
        )
        assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 6
        assert [t["input_ids"] for t in traces] == [ids + [6, 7], ids + [6, 8]]

        source = RolloutState(session_id=7, rollout_id=0, group_id=1, message=[])
        parts = materialize_training_segments(source, traces, score=1.0, terminal="Complete", pack=16)
        assert isinstance(parts, list)
        batch = TrainBatch(
            parts,
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            dict(rollout_idx=2, use_3d_position_ids=False, pack_loss_keys=[], has_routed_experts=False),
            DistillationTrainerAdapter(None),
            pack_max_length=16,
            model_cfg=SimpleNamespace(n_routed_experts=0),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0, 1.0])
        pack = batch.materialize((0, 1)).full_data
        # 每段独立预测下一 token。回执和提示无监督，提示末位预测首个真实回复。尾部填充两位。
        assert pack["seq_ctx"].input_ids.tolist() == [(ids + [6]) * 2 + [0, 0]]
        expected = [2, 154829, -100, 4, 5, -100, 7] + [-100] * 6 + [8, -100, -100]
        assert pack["shifted_labels"].tolist() == [expected]
        assert pack["advantages"].tolist() == [[float(label != -100) for label in expected]]

    @pytest.mark.parametrize("finish,output", [("stop", [11, 12]), ("length", [13]), ("stop", [])])
    @pytest.mark.parametrize("prepared", [False, True])
    def test_continuation(self, store, finish, output, prepared):
        # 共享路径不能通过模板解码重建，跨 SID、未提交和不匹配父请求均失败。
        import asyncio

        from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
        from xtuner.v1.rl.rollout.request_gate import RequestLease
        from xtuner.v1.rl.rollout.session_server import FMT_OPENAI, SessionServer

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                if text == "P":
                    return [1, 2, 3, 4]
                assert text == "close" and not add_special_tokens
                return [9, 10]

            def apply_chat_template(self, history, **kwargs):
                assert history == canonicalize_messages_for_chat_template(messages) and kwargs["add_generation_prompt"]
                return "P"

        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Tokenizer()
        server.store = store
        server.stop_word = "<end>"
        server.enable_return_routed_experts = True
        server.supports_routed_experts_start_len = True
        messages = [{"role": "user", "content": "prove"}, {"role": "assistant", "content": "ok"}]
        if prepared:
            # 模板把工具参数解析成对象，续写回执须保留调用方的原始字符串与空 content。
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "t", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"pwd"}'}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "t", "content": "/workspace"},
                ]
            )
        parent = [*messages, {"role": "assistant", "reasoning_content": "truncated", "content": ""}]
        body = dict(session_id="s", messages=messages, xt_continuation=dict(parent_id="r", suffix="close"))

        async def scenario():
            with pytest.raises(ValueError):
                await server.on_request(body, FMT_OPENAI)
            server.allow_assistant_continuation = True
            initial = dict(session_id="s", messages=messages)
            state = {} if prepared else None
            first = await server.on_request(initial, FMT_OPENAI, request_state=state)
            assert first["input_ids"] == [1, 2, 3, 4]
            sampled = [5, 6, 7, 8]
            await server.on_response(
                {
                    "choices": [
                        dict(
                            message=parent[-1],
                            finish_reason="length",
                            output_ids=sampled,
                            output_token_logprobs=[[-0.5, i] for i in sampled],
                            routed_experts=np.array([0] * 3 + [1] * 4).reshape(7, 1, 1),
                        )
                    ]
                },
                FMT_OPENAI,
                initial,
                forwarded_input_ids=first["input_ids"],
                prepared=state["prepared"] if prepared else None,
                lease=RequestLease("r", "s", 0, 3),
            )
            for bad in [
                dict(session_id="other"),
                dict(messages=[]),
                dict(xt_continuation=dict(parent_id="none", suffix="close")),
            ]:
                with pytest.raises(ValueError):
                    await server.on_request({**body, **bad}, FMT_OPENAI)
            # 用户正文中的字面停止符必须保留，仅清理助手尾部的回显。
            echoed = [{"role": "user", "content": "prove<end>"}]
            with pytest.raises(ValueError):
                await server.on_request({**body, "messages": [*echoed, messages[1]]}, FMT_OPENAI)
            echoed = [messages[0], {"role": "assistant", "content": "ok<end>"}, *messages[2:]]
            request = await server.on_request({**body, "messages": echoed}, FMT_OPENAI)
            assert echoed[1]["content"] == "ok<end>"
            assert request["input_ids"] == list(range(1, 11))
            assert "xt_continuation" not in request and request["routed_experts_start_len"] == 7
            reply = {
                "choices": [
                    dict(
                        message=dict(role="assistant", content=""),
                        finish_reason=finish,
                        output_ids=output,
                        output_token_logprobs=[[-0.25, i] for i in output],
                        routed_experts=np.full((2 + len(output), 1, 1), 2),
                    )
                ]
            }
            # 即使长度相同，父轮最后一个采样 token 改变也必须在写入前拒绝。
            changed = request["input_ids"].copy()
            changed[7] += 1
            with pytest.raises(ValueError, match="Continuation input changed"):
                await server.on_response(
                    reply,
                    FMT_OPENAI,
                    body,
                    lease=RequestLease("bad", "s", 1, 4),
                    forwarded_input_ids=changed,
                    routed_experts_start_len=7,
                )
            await server.on_response(
                reply,
                FMT_OPENAI,
                body,
                lease=RequestLease("a", "s", 1, 4),
                forwarded_input_ids=request["input_ids"],
                routed_experts_start_len=7,
            )

        asyncio.run(scenario())
        (trace,) = ray.get(store.export_session.remote("s", ["r", "a"], require_routed_experts=True))
        assert trace["input_ids"] == list(range(1, 11)) + output
        assert trace["labels"] == [-100] * 4 + [5, 6, 7, 8, -100, -100] + output
        assert trace["response_model_steps"] == [3] * 4 + [4] * (2 + len(output))
        assert trace["logprobs"][4:8] == [-0.5] * 4
        if output:
            assert trace["logprobs"][-len(output) :] == [-0.25] * len(output)
        assert np.concatenate(ray.get(trace["routed_experts"])).flatten().tolist() == [0] * 4 + [1] * 4 + [2] * (
            2 + len(output)
        )


class TestMaskTruncatedTurns:
    """截断轮标签掩码（mask_truncated_turns 默认 False，可显式开启）与四项账本统计行为。"""

    def test_opt_in_masks_truncated_turns_and_default_preserves_labels(self, store):
        # 行为：mask_truncated_turns 开启将 length 轮掩码为 -100 且保留 finish_reason="length"；默认保留 length 轮监督。
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "trunc", 0), segment("A", [21, 22], "trunc", 0, assistant=True)],
            [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        masked_traces, masked_stats = ray.get(
            store.export_session.remote("s", ["trunc"], mask_truncated_turns=True, return_stats=True)
        )
        assert masked_traces[0]["labels"] == [-100, -100, -100]
        assert masked_traces[0]["finish_reason"] == "length"
        assert masked_stats == {
            "observed_generated_tokens": 2,
            "supervised_tokens": 0,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

        unmasked_traces, unmasked_stats = ray.get(store.export_session.remote("s", ["trunc"], return_stats=True))
        assert unmasked_traces[0]["labels"] == [-100, 21, 22]
        assert unmasked_traces[0]["finish_reason"] == "length"
        assert unmasked_stats["supervised_tokens"] == 2
        assert "truncated_masked_tokens" not in unmasked_stats
        _, both = ray.get(
            store.export_session.remote(
                "s", masked_request_ids=["trunc"], mask_truncated_turns=True, return_stats=True
            )
        )
        assert both["truncated_masked_tokens"] == 0 and both["masked_request_tokens"] == 2
        assert unmasked_stats["dropped_generated_tokens"] == 0

    def test_root_changed_retry_keeps_valid_leaf_and_zeros_truncated_leaf(self, store):
        # 行为：根 prompt 改写导致回滚无法撤回截断叶时，截断叶在导出与分段物化后 supervised_tokens 为 0，重试叶保留监督。
        from xtuner.v1.data_proto.rl_data import RolloutState
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments

        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "trunc", 0), segment("A", [21, 22], "trunc", 0, assistant=True)],
            [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        # Root prompt changed so rollback cannot retract `trunc`.
        write_turn(
            store,
            "s",
            "",
            [segment("Q", [12], "retry", 1), segment("B", [23], "retry", 1, assistant=True)],
            [{"role": "user", "content": "task v2"}, {"role": "assistant", "content": "ok"}],
            finish="stop",
        )
        traces, stats = ray.get(
            store.export_session.remote(
                "s",
                ["trunc", "retry"],
                enable_last_assistant_rollback=True,
                mask_truncated_turns=True,
                return_stats=True,
            )
        )
        assert len(traces) == 2
        by_rid = {trace["request_ids"][-1]: trace for trace in traces}
        assert by_rid["trunc"]["labels"] == [-100, -100, -100]
        assert by_rid["retry"]["labels"] == [-100, 23]
        assert stats == {
            "observed_generated_tokens": 3,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

        source = RolloutState(group_id=1, rollout_id=0, session_id=7, message=[])
        segments = materialize_training_segments(source, traces, score=1.0, terminal="Submitted", pack=64)
        assert isinstance(segments, list) and len(segments) == 2
        by_seg = {part.extra_fields["request_ids"][-1]: part for part in segments}
        assert by_seg["trunc"].train_meta.supervised_tokens == 0
        assert by_seg["retry"].train_meta.supervised_tokens == 1

    def test_keeps_earlier_stop_turn_on_truncated_leaf(self, store):
        # 行为：单条多轮叶中仅末轮为 length 时，早期 stop 轮监督保留、仅末轮掩码为 -100。
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "step1"}]
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "t1", 0), segment("A", [21, 22], "t1", 0, assistant=True)],
            messages,
            finish="stop",
        )
        write_turn(
            store,
            "s",
            "PA",
            [segment("T", [12], "t2", 1), segment("B", [23, 24, 25], "t2", 1, assistant=True)],
            [*messages, {"role": "tool", "content": "out"}, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        traces, stats = ray.get(
            store.export_session.remote("s", ["t1", "t2"], mask_truncated_turns=True, return_stats=True)
        )
        assert len(traces) == 1
        assert traces[0]["labels"] == [-100, 21, 22, -100, -100, -100, -100]
        assert stats == {
            "observed_generated_tokens": 5,
            "supervised_tokens": 2,
            "dropped_generated_tokens": 3,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 3,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_does_not_double_count_rolled_back_truncated_leaf(self, store):
        # 行为：被回滚撤回且未覆盖的 length 叶仅记入 rollback_dropped_tokens，不重复记入 truncated_masked_tokens。
        task = {"role": "user", "content": "task"}
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "bad", 0), segment("A", [21, 22], "bad", 0, assistant=True)],
            [task, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        write_turn(
            store,
            "s",
            "P",
            [segment("F", [12], "retry", 1), segment("B", [23], "retry", 1, assistant=True)],
            [task, {"role": "user", "content": "retry"}, {"role": "assistant", "content": "ok"}],
            finish="stop",
        )
        traces, stats = ray.get(
            store.export_session.remote(
                "s",
                ["bad", "retry"],
                enable_last_assistant_rollback=True,
                mask_truncated_turns=True,
                return_stats=True,
            )
        )
        assert len(traces) == 1
        assert traces[0]["request_ids"] == ["bad", "retry"]
        assert traces[0]["labels"] == [-100, -100, 23]
        assert stats == {
            "observed_generated_tokens": 3,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 2,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 0,
            "rollback_dropped_request_ids": ["bad"],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_counts_shared_truncated_ancestor_once(self, store):
        # 行为：多条保留叶共享同一个 length 截断祖先节点时，两条路径均掩码且 truncated_masked_tokens 只记一次。
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}]
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "root", 0), segment("A", [21, 22], "root", 0, assistant=True)],
            messages,
            finish="length",
        )
        for rid, tail, tok in (("left", "L", 23), ("right", "R", 24)):
            write_turn(
                store,
                "s",
                "PA",
                [segment(tail, [12], rid, 1), segment("B", [tok], rid, 1, assistant=True)],
                [*messages, {"role": "user", "content": tail}, {"role": "assistant", "content": rid}],
                finish="stop",
            )
        traces, stats = ray.get(
            store.export_session.remote("s", ["root", "left", "right"], mask_truncated_turns=True, return_stats=True)
        )
        assert len(traces) == 2
        assert all(trace["finish_reason"] == "stop" for trace in traces)
        assert all(trace["labels"][:4] == [-100, -100, -100, -100] for trace in traces)
        assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [23, 24]
        assert stats == {
            "observed_generated_tokens": 4,
            "supervised_tokens": 2,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }
