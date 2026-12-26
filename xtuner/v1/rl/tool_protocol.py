"""GLM tool evidence in unshifted, half-open trace coordinates."""

import json
from dataclasses import dataclass, field
from typing import Any


_TAGS = ("<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")
_MAX_NAME_TOKENS = 64


@dataclass(frozen=True)
class ToolResults:
    """Only IDs and equality bits for the previous assistant turn, never the tool payloads."""

    call_ids: tuple[str, ...]
    # True at i when results i-2, i-1 and i are identical in generation order.
    matches: tuple[bool, ...]


def ordered_call_ids(calls: list) -> tuple[str, ...]:
    if not isinstance(calls, list) or len(calls) < 3:
        return ()
    ids = tuple(c.get("id") if isinstance(c, dict) else None for c in calls)
    if not all(isinstance(cid, str) and cid for cid in ids) or len(set(ids)) != len(ids):
        return ()
    return ids


def _wire_signature(call: dict, anthropic: bool) -> tuple[str, dict] | None:
    """Cheap prefilter for candidate calls. The original GLM token spans are checked separately."""
    fn = call if anthropic else call.get("function")
    if not isinstance(fn, dict) or not isinstance(name := fn.get("name"), str) or not name:
        return None
    arguments = fn.get("input" if anthropic else "arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return None
    return (name, arguments) if isinstance(arguments, dict) else None


def previous_tool_results(messages: list[dict], *, anthropic: bool) -> ToolResults | None:
    """Pair the last complete batch of raw tool results by ID, including error status."""
    # Anthropic 适配器可能丢掉 is_error。读取原始请求末尾的回执，不修改模板输入。
    i = len(messages)
    results = []
    while i and messages[i - 1].get("role") == ("user" if anthropic else "tool"):
        i -= 1
        message = messages[i]
        if anthropic:
            blocks = message.get("content")
            if not isinstance(blocks, list):
                return None
            results.extend(b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result")
        else:
            results.append(message)
    if len(results) < 3 or not i or messages[i - 1].get("role") != "assistant":
        return None
    assistant = messages[i - 1]
    if anthropic:
        blocks = assistant.get("content")
        if not isinstance(blocks, list):
            return None
        calls = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
    else:
        calls = assistant.get("tool_calls") or []
    ids = ordered_call_ids(calls)
    if len(ids) != len(results):
        return None
    # 先匹配工具名和参数。普通工具轮不需要比较可能很大的工具输出。
    signatures = [_wire_signature(call, anthropic) for call in calls]
    candidates = [
        j >= 2 and signature is not None and signature == signatures[j - 1] == signatures[j - 2]
        for j, signature in enumerate(signatures)
    ]
    if not any(candidates):
        return None
    id_key = "tool_use_id" if anthropic else "tool_call_id"
    by_id = {}
    for result in results:
        cid = result.get(id_key)
        if not isinstance(cid, str) or cid in by_id or result.get("content") is None:
            return None
        # 浅引用原始内容。状态、异常和结构化内容都参与比较，只忽略回执标识。
        by_id[cid] = {k: v for k, v in result.items() if k not in (id_key, "id")}
    if by_id.keys() != set(ids):
        return None
    ordered = [by_id[cid] for cid in ids]
    matches = tuple(candidates[j] and value == ordered[j - 1] == ordered[j - 2] for j, value in enumerate(ordered))
    return ToolResults(ids, matches)


@dataclass(frozen=True)
class ToolTurn:
    start: int
    end: int
    request_id: str
    declared_tools: frozenset[str]
    required: dict[str, frozenset[str]]
    truncated: bool
    result_matches: tuple[bool, ...] = ()

    @classmethod
    def from_tools(
        cls,
        start: int,
        end: int,
        request_id: str,
        tools: list,
        truncated: bool,
        *,
        result_matches: tuple[bool, ...] = (),
    ) -> "ToolTurn":
        """Keep declared names even when their requirements are ambiguous."""
        required: dict[str, frozenset[str]] = {}
        seen = set()
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            spec = tool.get("function", tool)
            if not isinstance(spec, dict) or not isinstance(name := spec.get("name"), str) or not name:
                continue
            if name in seen:
                required.pop(name, None)
                continue
            seen.add(name)
            schema = spec.get("parameters", spec.get("input_schema"))
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                continue
            if any(key in schema for key in ("$ref", "oneOf", "anyOf", "allOf", "if", "dependentRequired")):
                continue
            keys = schema.get("required", [])
            properties = schema.get("properties", {})
            if not isinstance(properties, dict) or not isinstance(keys, list):
                continue
            if not all(isinstance(key, str) and isinstance(properties.get(key, {}), dict) for key in keys):
                continue
            required[name] = frozenset(key for key in keys if "default" not in properties.get(key, {}))
        return cls(start, end, request_id, frozenset(seen), required, truncated, result_matches)


@dataclass
class ToolAudit:
    close_id: int
    length: int
    turns: list[tuple[int, int]] = field(default_factory=list)
    errors: list[tuple[int, int, str, str]] = field(default_factory=list)
    forbidden: list[tuple[int, int]] = field(default_factory=list)

    def forbid_close(self, position: int) -> None:
        if self.forbidden and self.forbidden[-1][1] == position:
            self.forbidden[-1] = (self.forbidden[-1][0], position + 1)
        else:
            self.forbidden.append((position, position + 1))


class GLMToolDetector:
    """Read raw control IDs, without re-tokenizing the assistant's text."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        tags = tokenizer.convert_tokens_to_ids(list(_TAGS))
        if len(set(tags)) != len(_TAGS) or any(tag in (None, tokenizer.unk_token_id) for tag in tags):
            raise ValueError("GLM tool auditing requires six distinct tool control IDs")
        self.open, self.close, self.key, self.end_key, self.value, self.end_value = tags
        self.tags = set(tags)
        self.think, self.end_think = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
        if len(self.tags | {self.think, self.end_think}) != 8 or any(
            tag in (None, tokenizer.unk_token_id) for tag in (self.think, self.end_think)
        ):
            raise ValueError("GLM tool auditing requires dedicated thinking control IDs")

    def inspect(
        self, ids: list[int], turns: list[ToolTurn], *, repeated_spans: list[tuple[int, int]] | None = None
    ) -> ToolAudit:
        audit = ToolAudit(self.close, len(ids))
        previous = 0
        for turn in turns:
            if not previous <= turn.start < turn.end <= len(ids):
                raise ValueError("Tool turn outside the trace or overlapping another turn")
            previous = turn.end
            if turn.declared_tools:
                audit.turns.append((turn.start, turn.end))
                self._scan(ids, turn, audit, repeated_spans)
        return audit

    def _scan(
        self, ids: list[int], turn: ToolTurn, audit: ToolAudit, repeated_spans: list[tuple[int, int]] | None
    ) -> None:
        # 每次模型回复单独计数。即使多轮共用一个训练分段，也不能让上轮调用影响本轮。
        previous = None
        streak = 0
        call_count = 0
        if not any(turn.result_matches):
            repeated_spans = None
        first_span = len(repeated_spans) if repeated_spans is not None else 0
        thinking = turn.start > 0 and ids[turn.start - 1] == self.think
        state = "outside"
        start = key_start = value_start = 0
        name = key = ""
        fields: dict[str, list[tuple[int, int, int]]] = {}
        for pos in range(turn.start, turn.end):
            token = ids[pos]
            if state == "outside":
                if token == self.think:
                    thinking = True
                elif token == self.end_think:
                    thinking = False
                elif not thinking and token == self.open:
                    call_count += 1
                    start, state, name, fields = pos, "name", "", {}
                continue

            required = turn.required.get(name)
            missing = required is not None and not required.issubset(fields)
            if (
                required is not None
                and state != "malformed"
                and (missing or state in ("key", "before_value", "value"))
            ):
                audit.forbid_close(pos)

            if state == "name" and token not in self.tags:
                if pos - start > _MAX_NAME_TOKENS:
                    previous = None
                    state = "outside"
                else:
                    name = self.tokenizer.decode(ids[start + 1 : pos + 1], skip_special_tokens=False).strip()
            elif token == self.open:
                call_count += 1
                if not name or name in turn.declared_tools:
                    audit.errors.append((start, pos, "malformed_tool_call", turn.request_id))
                start, state, name, fields = pos, "name", "", {}
                previous = None
            elif token == self.close:
                signature = None
                if not name or name in turn.declared_tools:
                    if not name or state not in ("name", "between"):
                        audit.errors.append((start, pos + 1, "malformed_tool_call", turn.request_id))
                    elif missing:
                        audit.errors.append((start, pos + 1, "missing_required", turn.request_id))
                    else:
                        errors_before = len(audit.errors)
                        self._check_fields(ids, start, pos + 1, name, fields, turn, audit)
                        # 只有完整、已声明且参数唯一的调用可参与判重。保留字符串值内的空白和大小写。
                        if (
                            repeated_spans is not None
                            and len(audit.errors) == errors_before
                            and all(len(pairs) == 1 for pairs in fields.values())
                        ):
                            args = tuple(
                                (
                                    key,
                                    self.tokenizer.decode(
                                        ids[left:right], skip_special_tokens=False, clean_up_tokenization_spaces=False
                                    ),
                                )
                                for key, pairs in sorted(fields.items())
                                for _, left, right in pairs
                            )
                            signature = (name, args)
                if repeated_spans is not None and signature is not None:
                    streak = streak + 1 if signature == previous else 1
                    if streak >= 3 and call_count <= len(turn.result_matches) and turn.result_matches[call_count - 1]:
                        repeated_spans.append((start, pos + 1))
                previous = signature
                state = "outside"
            elif token == self.key and name and state in ("name", "between"):
                key_start, state = pos, "key"
            elif token == self.end_key and state == "key":
                key = self.tokenizer.decode(ids[key_start + 1 : pos], skip_special_tokens=False).strip()
                state = "before_value" if key else "malformed"
            elif token == self.value and state == "before_value":
                value_start, state = pos + 1, "value"
            elif token == self.end_value and state == "value":
                fields.setdefault(key, []).append((key_start, value_start, pos))
                state = "between"
            elif token in self.tags:
                state = "malformed"

        # 原始调用块与客户端收到的结构化调用数量不符时，不能按下标归属，整轮保留。
        if repeated_spans is not None and call_count != len(turn.result_matches):
            del repeated_spans[first_span:]
        if state != "outside" and (not name or name in turn.declared_tools):
            if not turn.truncated:
                audit.errors.append((start, turn.end, "malformed_tool_call", turn.request_id))
            elif state == "value" and value_start < turn.end:
                audit.errors.append((value_start, turn.end, "truncated_argument", turn.request_id))

    def _check_fields(
        self,
        ids: list[int],
        start: int,
        end: int,
        name: str,
        fields: dict[str, list[tuple[int, int, int]]],
        turn: ToolTurn,
        audit: ToolAudit,
    ) -> None:
        request_id = turn.request_id
        if name == "Edit" and len(fields.get("old_string", [])) == len(fields.get("new_string", [])) == 1:
            old, new = fields["old_string"][0], fields["new_string"][0]
            if ids[old[1] : old[2]] == ids[new[1] : new[2]]:
                audit.errors.append((start, end, "noop_edit", request_id))
                return
        for key, pairs in fields.items():
            if len(pairs) < 2:
                continue
            first = ids[pairs[0][1] : pairs[0][2]]
            if all(ids[left:right] == first for _, left, right in pairs[1:]):
                for begin, _, right in pairs[1:]:
                    audit.errors.append((begin, right + 1, "duplicate_identical_value", request_id))
            elif key in turn.required.get(name, ()):
                # 同一必填键的异值可能被末值覆盖，不能将执行结果归给首对。
                for begin, _, right in pairs:
                    audit.errors.append((begin, right + 1, "duplicate_conflicting_value", request_id))
            elif (
                len(pairs) == 2
                and (name, key) in (("Write", "content"), ("Edit", "old_string"))
                and pairs[1][1] == pairs[1][2]
                and self.tokenizer.decode(first, skip_special_tokens=False).strip()
            ):
                audit.errors.append((pairs[1][0], pairs[1][2] + 1, "duplicate_empty_value", request_id))
