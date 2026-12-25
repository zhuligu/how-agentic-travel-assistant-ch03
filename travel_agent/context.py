"""第 3 章核心：从完整历史生成一次实际提交给模型的输入。

对应关系：C_t = Encode(Select(S_t, q_t, B_t))
- S_t：messages 保存的完整历史 + archive/ 保存的可回查原文（系统状态）
- Select：split_turns 分轮、保护必选内容、从近到远选留旧轮次、compact 压缩长正文
- Encode：estimate 用同一套参考分词器核算消息模板与工具定义开销
- B_t：max_tokens - reserve_tokens，为输出与下一次工具返回预留余量

本模块只负责「选什么」和「怎样表示」；行动循环与工具登记表均不因它改变。
"""

import copy
import hashlib
import json
import math
import re

from .registry import error

# 聊天模板展开的额外开销：角色标记、消息边界、工具定义包装。
# 这些常量只用于让估算更贴近「模板展开也占 token」这一事实，不代表任何真实分词器。
MESSAGE_OVERHEAD = 4
TOOL_OVERHEAD = 6

_TOKEN_RE = re.compile(
    r"\\."                                # JSON 转义序列（\n \" \\ 等）视为一个单元
    r"|[\u4e00-\u9fff\u3400-\u4dbf]"      # 汉字：一字一 token
    r"|[A-Za-z]+[0-9]*"                  # 英文词
    r"|[0-9]+"                            # 数字串
    r"|\s+"                               # 连续空白
    r"|.",                                # 标点与其他符号
    re.S,
)


class InputTooLong(ValueError):
    """必选内容已超预算：停止提交，而不是静默删掉本轮依据。"""


class ContextStructureError(ValueError):
    """历史消息结构不合法：工具请求与结果未成对，或系统消息位置错误。"""


class ReferenceTokenizer:
    """确定性参考分词器（零第三方依赖）。

    仅用于内部控制与组装前后的横向比较，不等同于远端模型的精确计费。
    中文按字、英文与数字按约 4 字符/token、空白与标点单独计量，
    因此 JSON 排版、消息角色与序列化格式的差异都会反映在计数上。
    """

    def tokenize(self, text):
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        return _TOKEN_RE.findall(text)

    def count(self, text):
        total = 0
        for piece in self.tokenize(text):
            if "\u4e00" <= piece[0] <= "\u9fff" or "\u3400" <= piece[0] <= "\u4dbf":
                total += 1
            elif piece[0].isspace():
                total += max(1, math.ceil(len(piece) / 4))
            elif piece[0].isalnum():
                total += max(1, math.ceil(len(piece) / 4))
            else:
                total += 1
        return total


# ---------------------------------------------------------------- 任务状态

class TaskState:
    """已确认的当前约束；只有用户明确确认入口可以调用 confirm。

    旧要求不改写、不删除，继续留在完整历史 messages 中备查。
    """

    FIELDS = {
        "walk_km_per_day": "每日步行上限（公里）",
        "budget_cny": "总预算（元）",
        "return_before": "第二天返回龙翔桥取行李的截止时间",
    }

    def __init__(self, initial=None):
        self.values = {}
        self.changes = []
        for field, (value, source) in (initial or {}).items():
            self.confirm(field, value, source)

    def confirm(self, field, value, source):
        if field not in self.FIELDS:
            raise ValueError(f"未知的状态字段：{field}")
        if not isinstance(source, str) or not source:
            raise ValueError("状态更新必须带明确的确认来源")
        old = self.values.get(field, {}).get("value")
        self.values[field] = {"value": value, "source": source}
        self.changes.append({"field": field, "from": old, "to": value, "source": source})

    def message(self):
        """作为一条 user 消息插入稳定前缀之后、当前轮之前。"""
        lines = ["以下是用户已明确确认的当前约束，同一字段以此替代较早要求；未列出的要求仍按原任务。"]
        for field, item in self.values.items():
            lines.append(f"- {self.FIELDS[field]}：{item['value']}（来源：{item['source']}）")
        return {"role": "user", "content": "\n".join(lines)}

    def to_dict(self):
        return {"values": copy.deepcopy(self.values), "changes": copy.deepcopy(self.changes),
                "fields": dict(self.FIELDS)}


# ---------------------------------------------------------------- 结构校验

def split_turns(messages):
    """按用户消息分轮；一轮中的工具请求和结果不得被拆开。

    pending 集合追踪尚未收到结果的调用标识：
    - 轮次切换时 pending 必须为空；
    - tool 消息必须命中 pending；
    - 非 tool 消息出现时 pending 必须为空；
    - 结束时 pending 必须为空。
    """
    system, turns, pending = [], [], set()
    for message in messages:
        if not isinstance(message, dict) or "role" not in message:
            raise ContextStructureError("消息必须是带 role 的对象")
        role = message["role"]
        if role == "system":
            if turns:
                raise ContextStructureError("系统消息应位于开头")
            system.append(message)
            continue
        if role == "user":
            if pending:
                raise ContextStructureError("上一轮仍有未配对的工具请求")
            turns.append([])
        if not turns:
            raise ContextStructureError("交互必须从用户消息开始")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ContextStructureError("工具结果没有对应的请求")
            pending.remove(call_id)
        else:
            if pending:
                raise ContextStructureError("工具请求尚未取得全部结果")
            calls = message.get("tool_calls") or []
            ids = [call.get("id") for call in calls]
            if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
                raise ContextStructureError("调用标识缺失或重复")
            pending.update(ids)
        turns[-1].append(message)
    if pending:
        raise ContextStructureError("工具请求尚未取得全部结果")
    return system, turns


# ---------------------------------------------------------------- 归档回读

class Archive:
    """以正文 SHA-256 为标识保存长工具结果，供 read_archive 按标识取回。

    归档保存的是「当时拿到过的那份内容」，与重新调用工具取最新资料
    在核查时扮演不同角色。
    """

    KEY_RE = re.compile(r"^[0-9a-f]{64}$")

    def __init__(self, directory):
        from pathlib import Path
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def hash_text(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def save(self, content):
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        key = self.hash_text(content)
        path = self.directory / (key + ".txt")
        if not path.exists():
            path.write_text(content, encoding="utf-8")
        return key

    def read(self, key):
        if not isinstance(key, str) or not self.KEY_RE.match(key):
            return error("归档标识必须是 64 位十六进制字符串", "invalid_archive_key")
        path = self.directory / (key + ".txt")
        if not path.is_file():
            return error("归档文件不存在，无法回读原文", "archive_not_found", key=key)
        content = path.read_text(encoding="utf-8")
        if self.hash_text(content) != key:
            return error("归档正文与标识不一致，原文可能已被改动", "archive_changed", key=key)
        return {"ok": True, "key": key, "text": content, "chars": len(content),
                "note": "这是当时保存的原文快照，不是重新查询得到的最新资料"}

    def listing(self):
        return [
            {"key": path.stem, "chars": len(path.read_text(encoding="utf-8"))}
            for path in sorted(self.directory.glob("*.txt"))
        ]

    def register(self, registry):
        """把回读能力登记进第 2 章的统一工具表，不改动循环。"""
        schema = {
            "type": "object",
            "properties": {"key": {"type": "string", "minLength": 64, "maxLength": 64,
                                     "pattern": r"^[0-9a-f]{64}$"}},
            "required": ["key"],
            "additionalProperties": False,
        }
        registry.add(
            "read_archive",
            "按归档标识回读先前工具返回的完整原文（内容哈希校验，非重新查询）。",
            schema, self.read,
            summary="按归档标识回读被压缩的长工具正文",
        )


# ---------------------------------------------------------------- 输入组装

class ContextBuilder:
    """按预算从完整历史中生成一次输入视图 view 与诊断 diagnostics。

    顺序刻意固定为：系统指导 → 选留的旧轮次 → 任务状态 → 当前轮。
    稳定内容在前、动态内容在后，为跨请求的前缀复用创造条件；
    工具定义由 registry.definitions() 按固定登记顺序提供，JSON 序列化格式确定。
    """

    def __init__(self, state, archive, max_tokens=64000, reserve_tokens=6000,
                 compact_threshold=500, preview_chars=200, tokenizer=None):
        if max_tokens <= 0 or not 0 <= reserve_tokens < max_tokens:
            raise ValueError("预留量必须小于总预算且均为正数")
        if compact_threshold <= 0 or preview_chars <= 0 or preview_chars > compact_threshold:
            raise ValueError("压缩阈值与预览长度不合法")
        self.state = state
        self.archive = archive
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens
        self.limit = max_tokens - reserve_tokens
        self.compact_threshold = compact_threshold
        self.preview_chars = preview_chars
        self.tokenizer = tokenizer or ReferenceTokenizer()
        self.last_diagnostics = {}

    def estimate(self, messages, tools):
        """统一口径估算总规模：序列化文本 + 每条消息的角色/边界标记 + 工具定义包装。"""
        text = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
        return (self.tokenizer.count(text)
                + MESSAGE_OVERHEAD * len(messages)
                + TOOL_OVERHEAD * len(tools))

    def tools_tokens(self, tools):
        return self.tokenizer.count(json.dumps(tools, ensure_ascii=False)) + TOOL_OVERHEAD * len(tools)

    def compact(self, turn):
        """只替换超长 tool 正文，保留角色、tool_call_id 与调用关联。"""
        result = copy.deepcopy(turn)
        archived = []
        for message in result:
            content = message.get("content")
            if message["role"] == "tool" and isinstance(content, str) and len(content) > self.compact_threshold:
                key = self.archive.save(content)
                archived.append(key)
                message["content"] = json.dumps({
                    "archived": True,
                    "preview": content[:self.preview_chars],
                    "archive_key": key,
                    "read_with": "read_archive",
                    "chars": len(content),
                    "note": "预览只保留原文开头，关键条件可能在被截去的部分；需要细节请回读原文",
                }, ensure_ascii=False)
        return result, archived

    def build(self, messages, tools):
        system, turns = split_turns(messages)
        if not turns:
            raise ContextStructureError("缺少当前用户任务")
        state = [self.state.message()] if self.state.values else []
        current = turns[-1]
        required = system + state + current
        required_tokens = self.estimate(required, tools)
        if required_tokens > self.limit:
            raise InputTooLong(
                f"当前任务、约束与新结果已超预算（{required_tokens} > {self.limit}），停止提交。"
            )

        selected, archived_keys, compacted, kept_turns = [], [], 0, 0
        for turn in reversed(turns[:-1]):
            candidate, keys = self.compact(turn)
            trial = system + candidate + selected + state + current
            if self.estimate(trial, tools) > self.limit:
                break
            selected = candidate + selected  # 选择从近到远，输出保持原顺序
            kept_turns += 1
            archived_keys.extend(keys)
            compacted += len(keys)

        view = copy.deepcopy(system + selected + state + current)
        diagnostics = {
            "estimated_tokens": self.estimate(view, tools),
            "required_tokens": required_tokens,
            "tools_tokens": self.tools_tokens(tools),
            "input_limit": self.limit,
            "reserve_tokens": self.reserve_tokens,
            "max_input_tokens": self.max_tokens,
            "history_messages": len(messages),
            "input_messages": len(view),
            "history_turns": len(turns),
            "selected_turns": kept_turns,
            "dropped_turns": len(turns) - 1 - kept_turns,
            "compacted": compacted,
            "archive_keys": sorted(set(archived_keys)),
            "state_fields": list(self.state.values.keys()),
            "state_message_inserted": bool(state),
            "prefix_order": "system → 旧轮次 → 任务状态 → 当前轮",
            "tokenizer": "内置参考分词器（仅供内部控制与横向比较，非计费账单）",
        }
        self.last_diagnostics = diagnostics
        return view, diagnostics


def parse_usage(usage):
    """解析服务返回的用量，区分「命中量为 0」与「服务未返回命中字段」。"""
    if not isinstance(usage, dict):
        return {"available": False, "hit": 0, "input": 0, "ratio": None,
                "source": None, "note": "服务未返回用量字段"}
    hit = None
    source = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        hit, source = details.get("cached_tokens"), "prompt_tokens_details.cached_tokens"
    elif "prompt_cache_hit_tokens" in usage:
        hit, source = usage.get("prompt_cache_hit_tokens"), "prompt_cache_hit_tokens"
    total = (usage.get("prompt_tokens") or usage.get("input_tokens")
             or usage.get("total_tokens") or 0)
    if hit is None:
        return {"available": False, "hit": 0, "input": total, "ratio": None,
                "source": None, "note": "服务未返回缓存命中字段，缺少可判断的数据"}
    try:
        hit, total = int(hit), int(total)
    except (TypeError, ValueError):
        return {"available": False, "hit": 0, "input": 0, "ratio": None,
                "source": source, "note": "用量字段格式无法解析"}
    return {"available": True, "hit": hit, "input": total,
            "ratio": round(hit / total, 4) if total > 0 else None,
            "source": source,
            "note": ("本次确实未命中缓存" if hit == 0 else "本次输入中有部分 token 复用了缓存")}


def common_prefix_tokens(tokenizer, left, right):
    """两段序列化输入的共同前缀 token 数（用于第 3.5 节的前缀布局对照）。"""
    a = tokenizer.tokenize(json.dumps(left, ensure_ascii=False))
    b = tokenizer.tokenize(json.dumps(right, ensure_ascii=False))
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
