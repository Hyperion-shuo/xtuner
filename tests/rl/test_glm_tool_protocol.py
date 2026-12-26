"""GLM 工具协议检测和 Science Trial 训练准入。"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from mini_agent import Failure

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.rl.advantage import RLOOEstimator
from xtuner.v1.rl.agent_loop.agent_loop import apply_glm_tool_protocol
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import TrialAgentLoop, materialize_training_segments
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore, TokenizedSegment
from xtuner.v1.rl.tool_protocol import GLMToolDetector, ToolTurn, previous_tool_results
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


OPEN, CLOSE, KEY, END_KEY, VALUE, END_VALUE, THINK, END_THINK = range(8)
AGENT, PROMPT, TEXT, WRITE, CONTENT, FREE = range(8, 14)
EDIT, OLD, NEW = range(14, 17)
SHELL, COMMAND, LS, PWD, API, BODY, A, B = range(17, 25)
SHELL_TOOLS = [{"name": "shell", "parameters": {"required": ["command"]}}]
TOOLS = [
    {"function": {"name": "Agent", "parameters": {"required": ["prompt"]}}},
    {"function": {"name": "Write", "parameters": {"required": ["content"]}}},
    {"name": "Free", "input_schema": {"required": ["flag"], "properties": {"flag": {"default": True}}}},
]


class Tokenizer:
    unk_token_id = 999
    vocab = [
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<think>",
        "</think>",
        "Agent",
        "prompt",
        "x",
        "Write",
        "content",
        "Free",
        "Edit",
        "old_string",
        "new_string",
        "shell",
        "command",
        "ls",
        "pwd",
        "api_fetch",
        "body",
        "A",
        "B",
    ]

    def apply_chat_template(self, messages, **kwargs):
        return "P" if kwargs.get("add_generation_prompt") else "P" + messages[-1]["content"]

    def encode(self, text, **kwargs):
        return [TEXT, TEXT]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.index(token) for token in tokens]

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[token] for token in ids)


def inspect(tokens, truncated=False, tools=TOOLS):
    turn = ToolTurn.from_tools(1, len(tokens) + 1, "request", tools, truncated)
    return GLMToolDetector(Tokenizer()).inspect([TEXT, *tokens], [turn])


def make_trace(
    response_tokens, *, prompt_tokens=None, tools=TOOLS, truncated=False, request_id="request", result_matches=()
):
    prompt = [TEXT] if prompt_tokens is None else list(prompt_tokens)
    ids = [*prompt, *response_tokens]
    return dict(
        input_ids=ids,
        labels=[-100] * len(prompt) + list(response_tokens),
        logprobs=[0.0] * len(ids),
        prompt_ids=prompt,
        response_ids=list(response_tokens),
        response_model_steps=[0] * len(response_tokens),
        request_ids=[request_id],
        routed_experts=None,
        finish_reason="length" if truncated else "stop",
        tool_turns=[
            ToolTurn.from_tools(len(prompt), len(ids), request_id, tools, truncated, result_matches=result_matches)
        ],
    )


def trainer_log_info(parts):
    controller = TrainingController(workers=[])
    pack_plan = PackPlan(ranks=(), metrics={})
    prepared = {
        "rollout_items": parts,
        "reward_groups": [],
        "batch_attr": {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        "cluster_rewards": [1.0],
        "distillation_reward_observations": [],
    }
    return controller._build_trainer_log_info(prepared, pack_plan, [], [1.0])


class TestToolEvidence:
    """区分采样前已知的禁止动作与采样后观察到的错误。"""

    def test_prefix_and_observation(self):
        # 同一前缀的正确与错误续写有相同的禁止闭合位置。
        bad = inspect([OPEN, AGENT, CLOSE])
        good = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE])
        assert bad.errors == [(1, 4, "missing_required", "request")]
        assert not good.errors
        assert bad.forbidden == [(3, 4)]
        assert good.forbidden == [(3, 9)]

    def test_shared_turns(self):
        # 同一真实前缀被两个叶子复用时，只处理有监督权的那一份。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        store.insert("sid", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="r0", model_step=0))
        for path, request in [("PA", "r0"), ("PAB", "r1"), ("PAC", "r2")]:
            ids = [OPEN, AGENT, CLOSE]
            store.insert(
                "sid",
                path,
                TokenizedSegment(
                    text=path[-1],
                    token_ids=ids,
                    labels=ids,
                    request_id=request,
                    model_step=0,
                    tools=TOOLS,
                    messages=[],
                    finish_reason="stop",
                ),
            )
        assert all("tool_turns" not in trace for trace in store.export_session("sid"))
        traces = store.export_session("sid", include_tool_turns=True)
        detector = GLMToolDetector(Tokenizer())
        errors = [
            error for trace in traces for error in detector.inspect(trace["input_ids"], trace["tool_turns"]).errors
        ]
        assert sorted(errors) == [
            (1, 4, "missing_required", "r0"),
            (4, 7, "missing_required", "r1"),
            (4, 7, "missing_required", "r2"),
        ]

    def test_mask_truncated_turns_interaction(self):
        # 默认 mask_truncated_turns=True 屏蔽 length 轮且不导出其 ToolTurn；显式 False 时保留监督并导出 truncated=True 的 ToolTurn。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        stop_ids = [OPEN, AGENT, CLOSE]
        trunc_ids = [OPEN, WRITE, KEY, CONTENT, END_KEY, VALUE, TEXT]
        store.insert("sid", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="r0", model_step=0))
        store.insert(
            "sid",
            "PA",
            TokenizedSegment(
                text="A",
                token_ids=stop_ids,
                labels=stop_ids,
                request_id="r0",
                model_step=0,
                tools=TOOLS,
                messages=[{"role": "assistant", "content": "a"}],
                finish_reason="stop",
            ),
        )
        store.insert("sid", "PAU", TokenizedSegment(text="U", token_ids=[TEXT], request_id="r1", model_step=1))
        store.insert(
            "sid",
            "PAUB",
            TokenizedSegment(
                text="B",
                token_ids=trunc_ids,
                labels=trunc_ids,
                request_id="r1",
                model_step=1,
                tools=TOOLS,
                messages=[{"role": "assistant", "content": "b"}],
                finish_reason="length",
            ),
        )
        detector = GLMToolDetector(Tokenizer())

        masked_traces, masked_stats = store.export_session(
            "sid", ["r0", "r1"], mask_truncated_turns=True, include_tool_turns=True, return_stats=True
        )
        assert len(masked_traces) == 1
        assert masked_traces[0]["labels"] == [-100, *stop_ids, -100, *([-100] * len(trunc_ids))]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in masked_traces[0]["tool_turns"]] == [
            ("r0", 1, 4, False),
        ]
        assert masked_stats["truncated_masked_tokens"] == len(trunc_ids)
        assert detector.inspect(masked_traces[0]["input_ids"], masked_traces[0]["tool_turns"]).errors == [
            (1, 4, "missing_required", "r0"),
        ]

        unmasked_traces, unmasked_stats = store.export_session(
            "sid", ["r0", "r1"], mask_truncated_turns=False, include_tool_turns=True, return_stats=True
        )
        assert unmasked_traces[0]["labels"] == [-100, *stop_ids, -100, *trunc_ids]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in unmasked_traces[0]["tool_turns"]] == [
            ("r0", 1, 4, False),
            ("r1", 5, 12, True),
        ]
        assert unmasked_stats["truncated_masked_tokens"] == 0
        assert detector.inspect(unmasked_traces[0]["input_ids"], unmasked_traces[0]["tool_turns"]).errors == [
            (1, 4, "missing_required", "r0"),
            (11, 12, "truncated_argument", "r1"),
        ]

    def test_partial_arguments(self):
        # 已填写一项参数时，剩下的必填项仍禁止提前闭合。
        tools = [{"name": "Agent", "input_schema": {"required": ["prompt", "content"]}}]
        audit = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE], tools=tools)
        assert audit.errors == [(1, 10, "missing_required", "request")]
        assert audit.forbidden == [(3, 10)]

    def test_thinking_defaults_and_uncertainty(self):
        # 跳过思考示例、带默认值的参数和无法确认的工具定义。
        assert not inspect([THINK, OPEN, AGENT, CLOSE, END_THINK]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).forbidden
        assert not inspect([OPEN, FREE, CLOSE]).errors
        assert not inspect([OPEN, AGENT, CLOSE], tools=[]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).errors
        assert not inspect([OPEN, AGENT], truncated=True).errors

    def test_mixed_text_and_calls(self):
        # 跳过思考内的示例，正文和调用间的文本不打断后续检测。
        call = [OPEN, AGENT, CLOSE]
        single = inspect([TEXT, *call])
        assert single.errors == [(2, 5, "missing_required", "request")]
        assert single.forbidden == [(4, 5)]
        mixed = inspect([THINK, *call, END_THINK, TEXT, *call, *call, TEXT, *call])
        assert mixed.errors == [(start, start + 3, "missing_required", "request") for start in (7, 10, 14)]
        assert mixed.forbidden == [(9, 10), (12, 13), (16, 17)]

    def test_incomplete_name(self):
        # 轮末按完整名称判断学生错误，教师闭合判断仍只看当前位置之前的前缀。
        assert inspect([OPEN, AGENT]).errors == [(1, 3, "malformed_tool_call", "request")]
        unknown = inspect([OPEN, AGENT, TEXT])
        assert not unknown.errors
        assert unknown.forbidden == [(3, 4)]
        assert not inspect([OPEN, *([TEXT] * 65), CLOSE]).errors

    def test_missing_name(self):
        # 空工具名带参数仍属结构错误，遇到下一块时恢复扫描。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect([OPEN, *pair, CLOSE, OPEN, OPEN, AGENT, CLOSE])
        assert audit.errors == [
            (1, 9, "malformed_tool_call", "request"),
            (9, 10, "malformed_tool_call", "request"),
            (10, 13, "missing_required", "request"),
        ]
        assert audit.forbidden == [(12, 13)]
        assert inspect([OPEN, *pair]).errors == [(1, 8, "malformed_tool_call", "request")]
        assert not inspect([OPEN, *pair], truncated=True).errors

    @pytest.mark.parametrize("tools", [[TOOLS[1], TOOLS[1]], [{"name": "Write", "input_schema": {"oneOf": [{}, {}]}}]])
    def test_uncertain_schema(self, tools):
        # 声明不唯一或约束有条件时跳过必填与禁止闭合判断，保留独立的结构和字段检查。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect(
            [OPEN, WRITE, *pair, *pair, CLOSE, OPEN, WRITE, CLOSE, OPEN, WRITE, END_KEY, CLOSE], tools=tools
        )
        assert audit.errors == [
            (9, 15, "duplicate_identical_value", "request"),
            (19, 23, "malformed_tool_call", "request"),
        ]
        assert not audit.forbidden
        assert not inspect([OPEN, AGENT, *pair, *pair, CLOSE], tools=tools).errors
        truncated = inspect([OPEN, WRITE, *pair[:-1]], truncated=True, tools=tools)
        assert truncated.errors == [(7, 8, "truncated_argument", "request")]

    def test_local_error_spans(self):
        # 相同重复只标记后续参数，截断只标记未闭合值，保留后续调用。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect([OPEN, WRITE, *pair, *pair, CLOSE, OPEN, FREE, CLOSE])
        assert audit.errors == [(9, 15, "duplicate_identical_value", "request")]
        truncated = inspect([OPEN, WRITE, *pair[:-1]], truncated=True)
        assert truncated.errors == [(7, 8, "truncated_argument", "request")]
        malformed = inspect([OPEN, WRITE, END_KEY, CLOSE, OPEN, FREE, CLOSE])
        assert malformed.errors == [(1, 5, "malformed_tool_call", "request")]

    def test_identical_valid_calls_are_not_duplicate_fields(self):
        # A repeated valid action can be a poll. Only a repeated key inside a call is a protocol error.
        pair = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        call = [OPEN, SHELL, *pair, CLOSE]
        assert not inspect(call * 2, tools=SHELL_TOOLS).errors
        assert inspect([OPEN, SHELL, *pair, *pair, CLOSE], tools=SHELL_TOOLS).errors == [
            (9, 15, "duplicate_identical_value", "request")
        ]

    def test_duplicate_and_edit(self):
        # 必填键冲突优先于尾空覆盖，声明有歧义时保留尾空与无变化编辑检查。
        first = [KEY, CONTENT, END_KEY, VALUE, A, END_VALUE]
        second = [KEY, CONTENT, END_KEY, VALUE, END_VALUE]
        tokens = [OPEN, WRITE, *first, *second, CLOSE]
        assert inspect(tokens).errors == [
            (3, 9, "duplicate_conflicting_value", "request"),
            (9, 14, "duplicate_conflicting_value", "request"),
        ]
        assert inspect(tokens, tools=[TOOLS[1]] * 2).errors == [(9, 14, "duplicate_empty_value", "request")]
        tools = [{"name": "Edit", "input_schema": {"required": ["old_string", "new_string"]}}]
        old = [KEY, OLD, END_KEY, VALUE, TEXT, END_VALUE]
        new = [KEY, NEW, END_KEY, VALUE, TEXT, END_VALUE]
        assert inspect([OPEN, EDIT, *old, *new, CLOSE], tools=tools).errors == [(1, 16, "noop_edit", "request")]
        new[4] = CONTENT
        assert not inspect([OPEN, EDIT, *old, *new, CLOSE], tools=tools).errors
        new[4] = TEXT
        conditional = [{"name": "Edit", "input_schema": {"$ref": "#/$defs/Edit"}}]
        audit = inspect([OPEN, EDIT, *old, *new, CLOSE], tools=conditional)
        assert audit.errors == [(1, 16, "noop_edit", "request")]
        assert not audit.forbidden

    def test_duplicate_conflicting_required_argument(self):
        # 单次调用内必填键有异值就标记全部参数对，缺其他必填键时优先标记整块。
        tools = [{"name": "shell", "parameters": {"required": ["command"]}}]
        empty = [KEY, COMMAND, END_KEY, VALUE, END_VALUE]
        ls = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        pwd = [KEY, COMMAND, END_KEY, VALUE, PWD, END_VALUE]
        for first, second in ((empty, ls), (ls, empty), (ls, pwd)):
            tokens = [OPEN, SHELL, *first, *second, CLOSE]
            assert inspect(tokens, tools=tools).errors == [
                (3, 3 + len(first), "duplicate_conflicting_value", "request"),
                (3 + len(first), len(tokens), "duplicate_conflicting_value", "request"),
            ]
            assert not inspect([OPEN, SHELL, *first, CLOSE, OPEN, SHELL, *second, CLOSE], tools=tools).errors

        body_a = [KEY, BODY, END_KEY, VALUE, A, END_VALUE]
        body_b = [KEY, BODY, END_KEY, VALUE, B, END_VALUE]
        tokens = [OPEN, API, *body_a, *body_b, *body_a, CLOSE]
        tools = [{"name": "api_fetch", "input_schema": {"required": ["body"]}}]
        assert inspect(tokens, tools=tools).errors == [
            (3, 9, "duplicate_conflicting_value", "request"),
            (9, 15, "duplicate_conflicting_value", "request"),
            (15, 21, "duplicate_conflicting_value", "request"),
        ]
        tools[0]["input_schema"]["required"].append("url")
        assert inspect(tokens, tools=tools).errors == [(1, 22, "missing_required", "request")]

    def test_uncertain_duplicate_argument(self):
        # 可选、带默认值或声明有歧义时，异值不扩大屏蔽，同值仍只标记后续对。
        first = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        second = [KEY, COMMAND, END_KEY, VALUE, PWD, END_VALUE]
        required = {"required": ["command"]}
        for tools in (
            [{"name": "shell", "parameters": {}}],
            [{"name": "shell", "parameters": {**required, "properties": {"command": {"default": ""}}}}],
            [{"name": "shell", "parameters": {**required, "oneOf": []}}],
            [{"name": "shell", "parameters": required}] * 2,
        ):
            assert not inspect([OPEN, SHELL, *first, *second, *first, CLOSE], tools=tools).errors
            assert inspect([OPEN, SHELL, *first, *first, CLOSE], tools=tools).errors == [
                (9, 15, "duplicate_identical_value", "request")
            ]


class TestCommonLayerToolMasking:
    """验证 RL 公共层屏蔽坐标对齐、二次 staleness 掩码叠加、指标汇总与全坏片段边界。"""

    def test_mask_requires_detector(self):
        # 即使没有分段，缺少检测器也应先报配置错误，不能退化为普通轨迹失败。
        with pytest.raises(ValueError, match="mask_glm_tool_errors=True requires tool_detector"):
            materialize_training_segments(
                RolloutState(message=[], session_id=1),
                [],
                score=1.0,
                terminal="Complete",
                pack=16,
                tool_detector=None,
                mask_glm_tool_errors=True,
            )

    def test_reject_zero_start(self):
        # 空 prompt 使工具轮从 0 开始，首个目标没有对应的预测行，审计时也必须拒绝。
        with pytest.raises(ValueError, match="Invalid GLM tool turn span"):
            materialize_training_segments(
                RolloutState(message=[], session_id=1),
                [make_trace([OPEN, AGENT, CLOSE], prompt_tokens=[])],
                score=1.0,
                terminal="Complete",
                pack=16,
                tool_detector=GLMToolDetector(Tokenizer()),
            )

    def test_error_outside_response_suffix(self):
        # 缩短回复后缀使调用起点落在后缀外，不能静默漏掉该监督位。
        trace = make_trace([OPEN, AGENT, CLOSE])
        trace["response_ids"] = [AGENT, CLOSE]
        trace["response_model_steps"] = [0, 0]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1), [trace], score=1.0, terminal="Complete", pack=16
        )
        assert isinstance(parts, list)
        part = parts[0]
        with pytest.raises(ValueError, match="GLM tool error position 1 falls outside response suffix"):
            apply_glm_tool_protocol(
                part, tool_turns=trace["tool_turns"], tool_detector=GLMToolDetector(Tokenizer()), mask_errors=True
            )
        assert part.labels == [-100, OPEN, AGENT, CLOSE]
        assert "glm_tool_audit" not in part.extra_fields
        assert "glm_tool_protocol_stats" not in part.extra_fields

    def test_audit_only_and_controller_stats(self):
        # 文本 + 缺参 Agent + 合法 Free 共 7 个监督位。
        # 仅审计时记录 Agent 的 3 个错误位，控制器报告实际屏蔽数和比例均为 0。
        response = [TEXT, OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [make_trace(response, prompt_tokens=[TEXT, TEXT])],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=False,
        )
        assert isinstance(parts, list)
        part = parts[0]
        assert part.labels == [-100, -100, *response]
        assert part.train_meta.supervised_tokens == 7
        assert part.extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 7,
            "student_error_tokens": 3,
            "masked_error_tokens": 0,
            "error_tokens_by_reason": {"missing_required": 3},
        }
        log_info = trainer_log_info(parts)
        assert log_info["tool_protocol/student_error_tokens"] == 3.0
        assert log_info["tool_protocol/masked_error_tokens"] == 0.0
        assert log_info["tool_protocol/masked_error_ratio"] == 0.0

        part.extra_fields["glm_tool_protocol_stats"] = []
        with pytest.raises(TypeError, match="Expected dict for glm_tool_protocol_stats, got list"):
            trainer_log_info(parts)
        part.extra_fields["glm_tool_protocol_stats"] = {}
        with pytest.raises(KeyError, match="audited_tokens"):
            trainer_log_info(parts)

    def test_existing_label_holes(self):
        # Agent 和 Free 的名称已是 -100。6 个回复位只审计 4 个，
        # 其中缺参 Agent 的两个控制符需要新屏蔽，Free 的两个控制符保留。
        trace = make_trace([OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE])
        trace["labels"][2] = trace["labels"][5] = -100
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        assert parts[0].labels == [-100, -100, -100, -100, OPEN, -100, CLOSE]
        assert parts[0].extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 4,
            "student_error_tokens": 2,
            "masked_error_tokens": 2,
            "error_tokens_by_reason": {"missing_required": 2},
        }

    def test_mask_conflicting_required_argument(self):
        # shell(command="", command="ls") 的两个参数对分别占 5 和 6 个 token。
        # 必填键异值冲突时屏蔽全部 11 个位置，仅保留调用边界和工具名。
        tools = [{"name": "shell", "parameters": {"required": ["command"]}}]
        empty = [KEY, COMMAND, END_KEY, VALUE, END_VALUE]
        ls = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        response = [OPEN, SHELL, *empty, *ls, CLOSE]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [make_trace(response, prompt_tokens=[TEXT], tools=tools)],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        part = parts[0]
        assert part.labels == [-100, OPEN, SHELL, *([-100] * 11), CLOSE]
        assert part.train_meta.supervised_tokens == 3
        assert part.extra_fields["glm_tool_protocol_stats"]["error_tokens_by_reason"] == {
            "duplicate_conflicting_value": 11
        }

    def test_materialize_mask_alignment_staleness_and_controller_metrics(self):
        # 先屏蔽缺参 Agent 的 3 个位置，再按过期策略去掉 Free 的起始符。
        # 剩余监督量从 7 降至 4 再到 3，工具统计保留首次屏蔽的快照。
        response = [TEXT, OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE]
        trace = make_trace(response, prompt_tokens=[TEXT, TEXT])
        source = RolloutState(message=[], session_id=1)
        segments = materialize_training_segments(
            source,
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(segments, list) and len(segments) == 1
        part = segments[0]
        assert part.train_meta is not None
        assert part.train_meta.prompt_length == 2
        assert part.train_meta.supervised_tokens == 4
        assert part.labels == [-100, -100, TEXT, -100, -100, -100, OPEN, FREE, CLOSE]
        assert part.extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 7,
            "student_error_tokens": 3,
            "masked_error_tokens": 3,
            "error_tokens_by_reason": {"missing_required": 3},
        }
        part.validate_training()

        # 经 TrainBatch.materialize 验证 shifted_labels 坐标对齐：[3, 6) 映射为 shifted [2, 5)。
        model = Qwen3Dense4BConfig()
        batch = TrainBatch(
            [part],
            RankPlan((0,), ()),
            {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
            DistillationTrainerAdapter(None),
            pack_max_length=10,
            model_cfg=model,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        materialized = batch.materialize((0,)).full_data
        assert materialized["shifted_labels"].tolist() == [
            [-100, TEXT, -100, -100, -100, OPEN, FREE, CLOSE, -100, -100]
        ]

        # 叠加二次 apply_response_mask（模拟 token_stale_threshold）保留原有工具错误空洞且不改变 prompt_length。
        stale_keep = [True, True, True, True, False, True, True]
        part.apply_response_mask(stale_keep)
        assert part.labels == [-100, -100, TEXT, -100, -100, -100, -100, FREE, CLOSE]
        assert part.train_meta.prompt_length == 2
        assert part.train_meta.supervised_tokens == 3
        part.validate_training()

        # 控制器仅在存在统计时输出 tool_protocol/*，未开启时不输出新 key。
        log_info = trainer_log_info([part])
        assert log_info["tool_protocol/audited_tokens"] == 7.0
        assert log_info["tool_protocol/student_error_tokens"] == 3.0
        assert log_info["tool_protocol/student_error_ratio"] == pytest.approx(3.0 / 7.0)
        assert log_info["tool_protocol/masked_error_tokens"] == 3.0
        assert log_info["tool_protocol/masked_error_ratio"] == pytest.approx(3.0 / 7.0)
        assert log_info["tool_protocol/error_tokens/missing_required"] == 3.0

        plain = materialize_training_segments(
            RolloutState(message=[], session_id=2), [trace], score=1.0, terminal="Complete", pack=16
        )
        assert isinstance(plain, list)
        assert "glm_tool_protocol_stats" not in plain[0].extra_fields
        plain_log = trainer_log_info(plain)
        assert not any(key.startswith("tool_protocol/") for key in plain_log)

    def test_all_masked_segment_recovery_and_retention(self):
        # 全坏片段在 recovery 恢复路径不误报 TRACE_INCOMPLETE，由 _retain_trainable_trials 按无监督位剔除。
        detector = GLMToolDetector(Tokenizer())
        bad_trace = make_trace([OPEN, AGENT, CLOSE])
        good_trace = make_trace([OPEN, FREE, CLOSE])
        failure = Failure("AGENT_TIMEOUT", "harness", "timed out")
        bad_parts = materialize_training_segments(
            RolloutState(message=[], session_id=10, rollout_id=10),
            [bad_trace],
            score=0.0,
            terminal="AgentTimeout",
            pack=16,
            timeout_failure=failure,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(bad_parts, list) and len(bad_parts) == 1
        assert bad_parts[0].train_meta is not None
        assert bad_parts[0].train_meta.supervised_tokens == 0
        assert bad_parts[0].extra_fields["glm_tool_protocol_stats"]["masked_error_tokens"] == 3

        good_parts = materialize_training_segments(
            RolloutState(message=[], session_id=11, rollout_id=11),
            [good_trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(good_parts, list) and len(good_parts) == 1

        loop = TrialAgentLoop.__new__(TrialAgentLoop)
        retained = asyncio.run(loop._retain_trainable_trials([bad_parts[0], good_parts[0]]))
        assert [item.session_id for item in retained] == [11]

        only_bad = materialize_training_segments(
            RolloutState(message=[], session_id=12, rollout_id=12),
            [bad_trace],
            score=0.0,
            terminal="AgentTimeout",
            pack=16,
            timeout_failure=failure,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(only_bad, list)
        filtered = asyncio.run(loop._retain_trainable_trials(only_bad))
        assert len(filtered) == 1 and filtered[0].status == Status.FILTERED


@pytest.mark.parametrize("mask_tool", [False, True])
@pytest.mark.parametrize("mask_reasoning", [False, True])
def test_trial_reasoning_and_glm_masks_compose(mask_tool, mask_reasoning):
    from xtuner.v1.rl.repetition import ReasoningRepetitionConfig

    class CombinedTokenizer(Tokenizer):
        vocab = [*Tokenizer.vocab, " Hmm"]

        def get_vocab(self):
            return {word: idx for idx, word in enumerate(self.vocab)}

    tokenizer = CombinedTokenizer()
    hmm = tokenizer.get_vocab()[" Hmm"]
    response = [THINK, *([hmm] * 8), END_THINK, OPEN, AGENT, CLOSE, TEXT]
    parts = materialize_training_segments(
        RolloutState(message=[], session_id=1),
        [make_trace(response)],
        score=-1.0,
        terminal="Complete",
        pack=32,
        tool_detector=GLMToolDetector(tokenizer),
        mask_glm_tool_errors=mask_tool,
    )
    assert isinstance(parts, list)
    part = parts[0]
    config = ReasoningRepetitionConfig(mode="mask" if mask_reasoning else "audit", words="all")
    stats = config.build(tokenizer).apply(part)
    assert stats["candidate_tokens"] == 7
    assert stats["masked_tokens"] == (7 if mask_reasoning else 0)
    assert part.extra_fields["glm_tool_protocol_stats"]["student_error_tokens"] == 3
    assert part.input_ids == [TEXT, *response]
    assert part.response_ids == response
    assert part.reward == {"score": -1.0}
    tail = [-100 if mask_reasoning else hmm] * 7
    tool = [-100] * 3 if mask_tool else [OPEN, AGENT, CLOSE]
    expected = [-100, THINK, hmm, *tail, END_THINK, *tool, TEXT]
    assert part.labels == expected
    assert part.train_meta.supervised_tokens == sum(label != -100 for label in expected)
    # 负优势不撤销工具格式和推理复读掩码，也不叠加整轮截断掩码。
    part.extra_fields["truncated_turn_spans"] = [(1, len(expected))]
    stats = TrainingController._apply_advantage_masks(parts, [-0.5])
    assert stats["truncated_turns/masked_tokens"] == 0
    assert part.labels == expected


SHELL_CALL = [OPEN, SHELL, KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE, CLOSE]


def repeat_parts(traces, *, mode="mask", sid=1, score=0.25):
    parts = materialize_training_segments(
        RolloutState(message=[], session_id=sid),
        traces,
        score=score,
        terminal="Complete",
        pack=256,
        tool_detector=GLMToolDetector(Tokenizer()),
        audit_glm_tool_errors=False,
        repeated_tool_call_mode=mode,
    )
    assert isinstance(parts, list)
    return parts


@pytest.mark.parametrize("advantage,mode", [(0.1, "mask"), (0.0, "mask"), (-0.1, "mask"), (0.1, "audit")])
def test_repeat_only_masks_third_and_later_calls(advantage, mode):
    response = SHELL_CALL * 2 + [TEXT] + SHELL_CALL * 2 + [TEXT]
    parts = repeat_parts(
        [make_trace(response, tools=SHELL_TOOLS, result_matches=(False, False, True, True))], mode=mode, score=-0.25
    )
    (part,) = parts
    original_logprobs = list(part.logprobs)
    stats = TrainingController._apply_advantage_masks(parts, [advantage])
    mask = advantage > 0 and mode == "mask"
    tail = [-100] * (2 * len(SHELL_CALL)) if mask else SHELL_CALL * 2
    assert part.labels == [-100, *SHELL_CALL, *SHELL_CALL, TEXT, *tail, TEXT]
    assert part.input_ids == [TEXT, *response] and part.response_ids == response
    assert part.logprobs == original_logprobs and part.reward == {"score": -0.25}
    assert "glm_tool_protocol_stats" not in part.extra_fields
    assert stats["repeated_tool_calls/candidates"] == 2
    assert stats["repeated_tool_calls/positive_advantage"] == 2 * (advantage > 0)
    assert stats["repeated_tool_calls/masked_tokens"] == len(tail) * mask
    assert part.train_meta.supervised_tokens == len(response) - len(tail) * mask


@pytest.mark.parametrize(
    "interrupt", [[OPEN, SHELL, CLOSE], [OPEN, AGENT, CLOSE], [*SHELL_CALL[:-3], PWD, END_VALUE, CLOSE]]
)
def test_changed_or_invalid_call_breaks_streak(interrupt):
    response = [THINK, *SHELL_CALL, END_THINK, *SHELL_CALL, *SHELL_CALL, *interrupt, *SHELL_CALL]
    parts = repeat_parts([make_trace(response, tools=SHELL_TOOLS, result_matches=(False, False, True, True))])
    stats = TrainingController._apply_advantage_masks(parts, [0.5])
    assert stats["repeated_tool_calls/candidates"] == 0
    assert parts[0].labels == [-100, *response]


def test_no_followup_results_never_mask_a_repeated_call():
    response = SHELL_CALL * 3
    parts = repeat_parts([make_trace(response, tools=SHELL_TOOLS)])
    stats = TrainingController._apply_advantage_masks(parts, [0.5])
    assert stats["repeated_tool_calls/candidates"] == 0
    assert parts[0].labels == [-100, *response]


def test_parameter_order_is_irrelevant_but_a_turn_without_calls_breaks_the_streak():
    a = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
    b = [KEY, BODY, END_KEY, VALUE, A, END_VALUE]
    call = [OPEN, SHELL, *a, *b, CLOSE]
    flipped = [OPEN, SHELL, *b, *a, CLOSE]
    response = call * 2 + [TEXT] + flipped + call + flipped
    trace = make_trace(response, tools=SHELL_TOOLS)
    gap = 1 + len(call) * 2
    trace["tool_turns"] = [
        ToolTurn.from_tools(1, gap, "r0", SHELL_TOOLS, False),
        ToolTurn.from_tools(gap, gap + 1, "r1", SHELL_TOOLS, False),
        ToolTurn.from_tools(gap + 1, len(response) + 1, "r2", SHELL_TOOLS, False, result_matches=(False, False, True)),
    ]
    parts = repeat_parts([trace])
    stats = TrainingController._apply_advantage_masks(parts, [0.25])
    assert stats["repeated_tool_calls/candidates"] == 1
    assert parts[0].labels == [-100, *call, *call, TEXT, *flipped, *call] + [-100] * len(flipped)


def test_nonfinal_truncation_preserves_tool_results_and_existing_label_holes():
    trace = make_trace([TEXT, TEXT, LS, PWD, TEXT, TEXT], tools=[])
    trace["truncated_turn_spans"] = [(1, 3)]
    trace["labels"][3:5] = [-100, -100]
    parts = repeat_parts([trace], mode="off")
    part = parts[0]
    part.apply_response_mask([True, False, True, True, True, True])
    stats = TrainingController._apply_advantage_masks(parts, [0.01])
    assert stats == {
        "truncated_turns/candidates": 1,
        "truncated_turns/positive_advantage": 1,
        "truncated_turns/masked_tokens": 1,
    }
    assert part.labels == [-100, -100, -100, -100, -100, TEXT, TEXT]
    assert part.train_meta.supervised_tokens == 2 and part.train_meta.prompt_length == 1
    part.validate_training()


@pytest.mark.parametrize("counts", [(1, 1, 1), (2, 1), (1, 2), (2, 3), (3, 3)])
@pytest.mark.parametrize("mode", ["mask", "audit"])
def test_repetition_resets_at_every_assistant_turn(counts, mode):
    trace = make_trace(SHELL_CALL * sum(counts), tools=SHELL_TOOLS)
    turns = []
    start = 1
    expected = [-100]
    for i, count in enumerate(counts):
        end = start + count * len(SHELL_CALL)
        turns.append(
            ToolTurn.from_tools(
                start, end, str(i), SHELL_TOOLS, False, result_matches=tuple(j >= 2 for j in range(count))
            )
        )
        keep = min(2, count) if mode == "mask" else count
        expected.extend(SHELL_CALL * keep + [-100] * ((count - keep) * len(SHELL_CALL)))
        start = end
    trace["tool_turns"] = turns
    parts = repeat_parts([trace], mode=mode)
    stats = TrainingController._apply_advantage_masks(parts, [0.5])
    candidates = sum(max(0, count - 2) for count in counts)
    assert stats["repeated_tool_calls/candidates"] == candidates
    assert stats["repeated_tool_calls/masked_tokens"] == (expected.count(-100) - 1)
    assert parts[0].labels == expected


def test_repeat_does_not_cross_branches_or_count_shared_turn_twice():
    store = RolloutTraceStore.__ray_metadata__.modified_class()
    store.insert("sid", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="r0", model_step=0))
    # r0 是共享轮，r1 和 r2 分叉，r3 截断。每轮仅调用一次，无重复候选。
    for index, path in enumerate(["PA", "PAB", "PAC", "PACD"]):
        store.insert(
            "sid",
            path,
            TokenizedSegment(
                text=path[-1],
                token_ids=SHELL_CALL,
                labels=SHELL_CALL,
                request_id=f"r{index}",
                model_step=0,
                tools=SHELL_TOOLS,
                messages=[],
                finish_reason="length" if index == 3 else "stop",
            ),
        )
    traces = store.export_session(
        "sid", ["r0", "r1", "r2", "r3"], include_tool_turns=True, mask_truncated_turns="positive_advantage"
    )
    parts = repeat_parts(traces)
    deep, shallow = parts
    assert all(not part.extra_fields["repeated_tool_calls"]["spans"] for part in parts)
    stats = TrainingController._apply_advantage_masks(parts, [0.1, 0.1])
    assert stats["truncated_turns/masked_tokens"] == len(SHELL_CALL)
    assert stats["repeated_tool_calls/masked_tokens"] == 0
    assert deep.labels == [-100] + SHELL_CALL * 2 + [-100] * len(SHELL_CALL)
    assert shallow.labels == [-100] * (1 + len(SHELL_CALL)) + SHELL_CALL
    assert deep.train_meta.supervised_tokens == 2 * len(SHELL_CALL)
    assert shallow.train_meta.supervised_tokens == len(SHELL_CALL)


def test_fit_masks_before_ray_put_with_one_rloo_per_session():
    def sample(sid, reward):
        trace = make_trace(SHELL_CALL * 3 + [TEXT], tools=SHELL_TOOLS, result_matches=(False, False, True))
        return repeat_parts([trace], sid=sid, score=reward)[0]

    group = [sample(1, 0.25), sample(2, 0.5), sample(3, 0.75), sample(3, 0.75)]
    group[-1].extra_fields["truncated_turn_spans"] = [(1, len(group[-1].input_ids))]
    worker = MagicMock()
    worker.get_data_replicate_size.remote.return_value = 1
    worker.get_worker_cfg.remote.return_value = None
    worker.actor_fit.remote.return_value = {}
    estimator = RLOOEstimator()
    controller = TrainingController(workers=[worker], advantage_estimator=estimator)
    plan = PackPlan(ranks=(RankPlan((3, 2, 1, 0), ()),), metrics={})
    snapshots = []

    def send(states):
        snapshots.extend((state.train_meta.supervised_tokens, list(state.labels)) for state in states)

    with (
        patch.object(controller, "_build_pack_plan", return_value=plan),
        patch.object(estimator, "compute", wraps=estimator.compute) as compute,
        patch("ray.put", side_effect=send),
        patch("ray.get", side_effect=lambda obj, **kwargs: obj),
    ):
        _, stats = controller.fit([group], pack_max_length=256, rollout_idx=0)
    compute.assert_called_once()
    assert compute.call_args.args[0].tolist() == [0.25, 0.5, 0.75]
    worker.set_advantages.remote.assert_called_once_with([0.375, 0.375, 0.0, -0.375])
    width = len(SHELL_CALL)
    assert [n for n, labels in snapshots] == [0, 2 * width + 1, 3 * width + 1, 3 * width + 1]
    assert snapshots[1][1] == [-100, *SHELL_CALL, *SHELL_CALL] + [-100] * width + [TEXT]
    assert stats["repeated_tool_calls/masked_tokens"] == width
    assert stats["truncated_turns/masked_tokens"] == 3 * width + 1

    # 走 worker 的 TrainBatch 转换，确认移位、拼接和 padding 后仍只有应保留的位置有监督。
    batch = TrainBatch(
        group,
        RankPlan((0, 1, 2, 3), ()),
        {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
        DistillationTrainerAdapter(None),
        pack_max_length=128,
        model_cfg=Qwen3Dense4BConfig(),
        teacher_loss_keys=[],
        distillation_config=None,
    )
    batch.set_advantages([-0.375, 0.0, 0.375, 0.375])
    shifted = batch.materialize((0, 1, 2, 3)).full_data["shifted_labels"].tolist()[0]
    expected = [label for _, labels in reversed(snapshots) for label in labels[1:]]
    assert shifted == expected + [-100] * (128 - len(expected))


def result_exchange(outputs, anthropic=False):
    calls = [
        dict(id=f"c{i}", type="function", function=dict(name="shell", arguments={"command": "ls"}))
        for i in range(len(outputs))
    ]
    assistant = dict(role="assistant", tool_calls=calls)
    if anthropic:
        blocks = [dict(type="tool_use", id=c["id"], name="shell", input={"command": "ls"}) for c in calls]
        replies = [
            dict(type="tool_result", tool_use_id=c["id"], content=out) for c, out in zip(calls, outputs, strict=True)
        ]
        messages = [dict(role="assistant", content=blocks), dict(role="user", content=replies[::-1])]
    else:
        replies = [dict(role="tool", tool_call_id=c["id"], content=out) for c, out in zip(calls, outputs, strict=True)]
        messages = [assistant, *replies[::-1]]
    return assistant, messages, replies


@pytest.mark.parametrize("anthropic", [True, False])
@pytest.mark.parametrize(
    "outputs,masked", [("xxx", [2]), ("xxy", []), ("xyx", []), ("xyyy", [3]), ("xxxyyy", [2, 5]), ("xxxx", [2, 3])]
)
def test_same_turn_requires_three_matching_results_in_call_order(anthropic, outputs, masked):
    assistant, messages, _ = result_exchange(outputs, anthropic)
    receipt = previous_tool_results(messages, anthropic=anthropic)
    assert receipt is not None
    store = RolloutTraceStore.__ray_metadata__.modified_class()
    store.insert("s", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="a", model_step=0))
    ids = SHELL_CALL * len(outputs)
    store.insert(
        "s",
        "PA",
        TokenizedSegment(
            text="A",
            token_ids=ids,
            labels=ids,
            request_id="a",
            model_step=0,
            tools=SHELL_TOOLS,
            messages=[assistant],
            finish_reason="stop",
        ),
    )
    store.insert(
        "s",
        "PAB",
        TokenizedSegment(
            text="B",
            token_ids=[TEXT],
            labels=[TEXT],
            request_id="b",
            model_step=0,
            messages=[dict(role="assistant", content="done")],
            finish_reason="stop",
            previous_tool_results=receipt,
        ),
    )
    parts = repeat_parts(store.export_session("s", include_tool_turns=True))
    stats = TrainingController._apply_advantage_masks(parts, [1.0])
    expected = [
        token for i in range(len(outputs)) for token in ([-100] * len(SHELL_CALL) if i in masked else SHELL_CALL)
    ]
    assert parts[0].labels == [-100, *expected, TEXT]
    assert stats["repeated_tool_calls/masked_tokens"] == len(masked) * len(SHELL_CALL)
    # 被排除的后续请求不能提供回执。
    first_only = repeat_parts(store.export_session("s", ["a"], include_tool_turns=True))
    assert not first_only[0].extra_fields["repeated_tool_calls"]["spans"]


@pytest.mark.parametrize("anthropic", [True, False])
@pytest.mark.parametrize(
    "change", ["error", "missing", "duplicate", "foreign", "missing_content", "duplicate_call", "image"]
)
def test_ambiguous_or_changed_result_retains_labels(anthropic, change):
    _, messages, replies = result_exchange("xxx", anthropic)
    key = "tool_use_id" if anthropic else "tool_call_id"
    if change == "error":
        replies[-1]["is_error"] = True
    elif change == "missing":
        (messages[-1]["content"] if anthropic else messages).pop()
    elif change == "duplicate":
        replies[-1][key] = replies[0][key]
    elif change == "duplicate_call":
        messages[0]["content" if anthropic else "tool_calls"][-1]["id"] = "c0"
    elif change == "foreign":
        replies[-1][key] = "other"
    elif change == "missing_content":
        replies[-1].pop("content")
    else:
        for i, reply in enumerate(replies):
            reply["content"] = [{"type": "image", "source": {"data": str(i)}}]
    receipt = previous_tool_results(messages, anthropic=anthropic)
    assert receipt is None or not any(receipt.matches)


def test_call_count_mismatch_preserves_all_labels():
    response = SHELL_CALL * 4
    parts = repeat_parts([make_trace(response, tools=SHELL_TOOLS, result_matches=(False, False, True))])
    stats = TrainingController._apply_advantage_masks(parts, [0.5])
    assert stats["repeated_tool_calls/candidates"] == 0 and parts[0].labels == [-100, *response]


@pytest.mark.parametrize("anthropic", [True, False])
def test_changed_arguments_do_not_compare_results(anthropic):
    _, messages, _ = result_exchange("xxx", anthropic)
    if anthropic:
        messages[0]["content"][1]["input"]["command"] = "pwd"
    else:
        messages[0]["tool_calls"][1]["function"]["arguments"] = '{"command":"pwd"}'
    assert previous_tool_results(messages, anthropic=anthropic) is None


@pytest.mark.parametrize("conflict", ["reused_ids", "two_branches"])
def test_conflicting_result_provenance_preserves_supervision(conflict):
    assistant, messages, _ = result_exchange("xxx")
    receipt = previous_tool_results(messages, anthropic=False)
    assert receipt is not None
    store = RolloutTraceStore.__ray_metadata__.modified_class()
    store.insert("s", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="a", model_step=0))
    for path, rid, is_owner in [("PA", "a", True), ("PAB", "b", False), ("PAC", "c", conflict == "reused_ids")]:
        ids = SHELL_CALL * 3 if is_owner else [TEXT]
        store.insert(
            "s",
            path,
            TokenizedSegment(
                text=path[-1],
                token_ids=ids,
                labels=ids,
                request_id=rid,
                model_step=0,
                tools=SHELL_TOOLS,
                messages=[assistant if is_owner else dict(role="assistant", content="done")],
                finish_reason="stop",
                previous_tool_results=None if is_owner else receipt,
            ),
        )
    parts = repeat_parts(store.export_session("s", include_tool_turns=True))
    stats = TrainingController._apply_advantage_masks(parts, [0.5] * len(parts))
    assert stats["repeated_tool_calls/candidates"] == stats["repeated_tool_calls/masked_tokens"] == 0
