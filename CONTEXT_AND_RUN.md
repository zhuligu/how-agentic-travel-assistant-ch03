# 上下文组装器与一次真实运行记录

> 源码：`travel_agent/context.py`（《How Agentic》第 3 章「理解上下文」核心）
> 运行：`runs/20261225-134023-007059`
> 环境：`deepseek-flash`，输入预算 64000 / 预留 6000（上限 58000），未启用 MCP / Skill / 地图 / 按需发现插件
> 本文所有 token 数均为**内置参考分词器估算**，用于内部控制与横向比较；真实用量以 `usage.jsonl` 为准

---

## 1. context.py 的设计

### 1.1 定位

上下文 = 模型在本次调用中能够直接利用的全部输入。系统状态（完整历史、归档原文）与本轮输入是两件事：

```
C_t = Encode(Select(S_t, q_t, B_t))
```

- `S_t`：`messages` 完整历史 + `archive/` 可回查原文
- `Select`：分轮、保护必选内容、从近到远选留旧轮次、压缩长工具正文
- `Encode`：`estimate` 统一核算消息模板与工具定义开销
- `B_t`：`max_tokens - reserve_tokens`，为输出与下一次工具返回预留余量

**行动循环不改**：`agent_loop` 与第 2 章完全一致，上下文管理只落在「调用模型之前」这一步。

### 1.2 ReferenceTokenizer

零第三方依赖的确定性参考分词器。正则按「JSON 转义序列 / 汉字 / 英文词 / 数字串 / 空白 / 标点」切分，汉字一字一 token，英文与数字约 4 字符一 token。

```python
MESSAGE_OVERHEAD = 4   # 角色标记与消息边界
TOOL_OVERHEAD = 6      # 工具定义包装

def estimate(self, messages, tools):
    text = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
    return (self.tokenizer.count(text)
            + MESSAGE_OVERHEAD * len(messages)
            + TOOL_OVERHEAD * len(tools))
```

因此 JSON 排版、消息角色、工具定义数量都会反映在计数上。**它不是远端模型的分词器**，只是内部控制的同一把尺子。

### 1.3 TaskState

```python
FIELDS = {"walk_km_per_day": "每日步行上限（公里）",
          "budget_cny": "总预算（元）",
          "return_before": "第二天返回龙翔桥取行李的截止时间"}

def confirm(self, field, value, source): ...   # 只有用户明确确认入口可调用
def message(self): ...                        # 作为一条 user 消息插入稳定前缀之后
```

旧要求不改写、不删除，留在完整 `messages` 中备查；`changes` 记录每次字段变更的旧值、新值与来源。
只有 `/walk` `/budget` `/return` 三个命令能触发 `confirm`，普通自然语言消息照常进入历史但不会自动提取状态字段。

### 1.4 split_turns

按 `user` 消息分轮，`pending` 集合追踪尚未收到结果的调用标识，四条硬校验：

| 情况 | 行为 |
| --- | --- |
| 轮次切换时 `pending` 非空 | 抛 `ContextStructureError("上一轮仍有未配对的工具请求")` |
| `tool` 消息的 `tool_call_id` 不在 `pending` | 抛「工具结果没有对应的请求」 |
| 非 tool 消息出现时 `pending` 非空 | 抛「工具请求尚未取得全部结果」 |
| 结束时 `pending` 非空 / 调用标识重复或缺失 | 抛结构错误 |

系统消息必须在开头，交互必须从用户消息开始。返回 `(system, turns)`。

### 1.5 Archive

以正文 UTF-8 的 SHA-256（64 位十六进制）为标识：

```python
def save(self, content): ...   # 已存在则不重复写
def read(self, key): ...       # 校验标识格式、文件存在、正文哈希一致
def listing(self): ...        # 供前端列出归档
def register(self, registry): ...  # 登记 read_archive 工具（key 必须匹配 ^[0-9a-f]{64}$）
```

`read` 返回结构化结果：原文 / `chars` / 说明「这是当时保存的原文快照，不是重新查询得到的最新资料」；
异常区分 `invalid_archive_key` / `archive_not_found` / `archive_changed`。

### 1.6 ContextBuilder

`build(messages, tools)` 流程：

1. `split_turns` 分轮；`state.message()` 仅当状态非空时生成。
2. **必选** = `system + state + 当前轮`。`estimate(required, tools) > limit` → 抛 `InputTooLong`，**停止提交，不删本轮依据**。
3. 旧轮次**从近到远**遍历，`compact` 后试装：`estimate(system + candidate + selected + state + current, tools)`，放不下就 `break`。
4. `view = system + selected + state + current`，顺序固定：稳定系统指导与工具定义在前，动态任务状态与最新问题在后。

`compact` 只替换超长（> 500 字符）的 `tool` 正文，保留 `role` 与 `tool_call_id`：

```python
{"archived": True,
 "preview": content[:200],
 "archive_key": key,
 "read_with": "read_archive",
 "chars": len(content),
 "note": "预览只保留原文开头，关键条件可能在被截去的部分；需要细节请回读原文"}
```

`diagnostics` 字段：`estimated_tokens`、`required_tokens`、`tools_tokens`、`input_limit`、`reserve_tokens`、
`history_messages`、`input_messages`、`history_turns`、`selected_turns`、`dropped_turns`、
`compacted`、`archive_keys`、`state_fields`、`state_message_inserted`、`prefix_order`、`tokenizer`。

> `state_message_inserted=True` 时会额外插入一条 user 消息，因此 `input_messages` 可能比 `history_messages` 多 1。

### 1.7 用量与前缀工具

- `parse_usage(usage)`：兼容 `prompt_tokens_details.cached_tokens`（OpenAI 风格）与 `prompt_cache_hit_tokens`（DeepSeek 风格）；**区分「命中量为 0」与「服务未返回命中字段」**（后者 `available=False`，缺少可判断的数据）。
- `common_prefix_tokens(tokenizer, left, right)`：按参考分词器逐 token 比对共同前缀，用于实验 3-4。

---

## 2. 接入行动循环与运行留痕

`travel_agent/harness.py` 的 `model_step`：

```python
tools = registry.definitions()
view, diagnostics = builder.build(current, tools)
requests.jsonl  <- {"seq": n, "messages": view, "tools": tools, "diagnostics": ...}
response = complete(view, cfg, tools=tools)
usage.jsonl     <- {"seq": n, "usage": response["usage"], "cache": parse_usage(...)}
return checked_reply(response["message"])
```

`checked_reply` 校验角色与 `tool_calls` 标识唯一性；`agent_loop` 只看到「一条 assistant 消息」，完全不知道 view 与 messages 的区别。

| 文件 | 内容 |
| --- | --- |
| `messages.json` | 完整会话历史（含被移出输入的旧正文） |
| `requests.jsonl` | **每次实际发往模型**的 view + 工具定义 + 诊断 |
| `usage.jsonl` | 服务返回的真实用量与缓存命中解析 |
| `state.json` | 已确认状态与变更来源 |
| `diagnostics.json` | 最后一次 build 的诊断 |
| `answers.json` | 每轮用户要求、命令与最终回复 |
| `archive/` | 长工具正文，按 SHA-256 标识回读 |
| `itinerary.md` / `answer.md` / `trace.json` | 行程、最终回复、执行轨迹 |

---

## 3. 运行记录 `20261225-134023-007059`

### 3.1 概况

| 项 | 值 |
| --- | --- |
| 模型 | `deepseek-flash` |
| 输入预算 / 预留 / 上限 | 64000 / 6000 / 58000 token |
| 工具登记表 | 5 项（`search_web`、`read_document`、`read_plan`、`save_plan`、`read_archive`） |
| 模型调用 / 工具调用 / 实际请求 | 13 / 14 / 13 |
| 用户轮次 | 2（初始任务 + `/walk 5`） |
| 工具调用分布 | `read_plan` 5、`search_web` 4、`save_plan` 3、`read_document` 2 |
| 完整历史消息 | 最后一次 build 时 29 条；最终 messages.json 30 条（system 1 / user 2 / assistant 13 / tool 14） |
| 最后一次输入 | 30 条消息、42135 / 58000 token、必选 29458、工具定义 1069 |
| 压缩 | 5 处，归档 5 份；选留轮次 1、退出轮次 0 |
| 最终行程 | 5260 字符，版本 `756904de2d4bd38d` |
| 执行结果 | 无异常中止 |

### 3.2 逐请求诊断与真实用量

| 请求 | 输入消息 | 估算 token | 压缩处 | 选留/退出轮次 | 实际输入 | 缓存命中 | 命中率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 1881 | 0 | 0 / 0 | 1186 | 1024 | 86.3% |
| 2 | 6 | 2732 | 0 | 0 / 0 | 1615 | 1152 | 71.3% |
| 3 | 9 | 9764 | 0 | 0 / 0 | 6332 | 2432 | 38.4% |
| 4 | 12 | 17156 | 0 | 0 / 0 | 11278 | 6528 | 57.9% |
| 5 | 14 | 18874 | 0 | 0 / 0 | 12360 | 12160 | 98.4% |
| 6 | 16 | 23091 | 0 | 0 / 0 | 15244 | 12416 | 81.5% |
| 7 | 18 | 27220 | 0 | 0 / 0 | 18203 | 15232 | 83.7% |
| **8** | 20 | **14550** | **5** | 1 / 0 | 9220 | **896** | **9.7%** |
| 9 | 22 | 19815 | 5 | 1 / 0 | 12970 | 9984 | 77.0% |
| 10 | 24 | 26318 | 5 | 1 / 0 | 17498 | 13184 | 75.4% |
| 11 | 26 | 31433 | 5 | 1 / 0 | 21215 | 17536 | 82.7% |
| 12 | 28 | 37021 | 5 | 1 / 0 | 25073 | 24832 | 99.0% |
| 13 | 30 | 42135 | 5 | 1 / 0 | 28793 | 25088 | 87.1% |

请求 7 → 8：`/walk 5` 让第一轮变成旧轮次，5 处长工具正文被压缩，估算从 27220 降到 14550（省约 12670 token），此后 8~13 每次都是这 5 处。

### 3.3 五处压缩明细

压缩阈值 500 字符、预览 200 字符。原文合计 17563 字符 → 输入中合计 2127 字符（约省 88%）。

| # | tool_call_id | 工具 / 查询 | 原文字符 | 输入中字符 | 归档 key（前 16 位） |
| --- | --- | --- | --- | --- | --- |
| 1 | `call_00_wt4fCYW0d9E0FLm55VXh8161` | `search_web` 西湖风景名胜区 官方 断桥 白堤 孤山 | 3466 | 428 | `1d0176449ab8c677` |
| 2 | `call_01_AhofBBhdrLV6nYqxlNxs6937` | `search_web` 浙江省博物馆 之江馆区 开放时间 预约 官网 | 2282 | 424 | `017098d186fe287a` |
| 3 | `call_00_12YBd2KJgQFO0FC4cSdk7940` | `search_web` 灵隐寺 飞来峰 门票 预约 官方 香花券 | 3735 | 424 | `3041cf528c9083f6` |
| 4 | `call_01_YInRgMt8iMyZE9ESAVfj0063` | `search_web` 杭州地铁 票价 计价 起步价 官方 乘车 | 3612 | 428 | `04f7aae1d589826a` |
| 5 | `call_00_yYXaWVIcOXqan6HMP29x4707` | `read_plan` → `itinerary.md`（版本 `16db2f8c904639c7`） | 4468 | 423 | `69902f1bac294614` |

五段预览都在第 200 字符处**硬截断在 JSON 中途**，连一条完整搜索结果都没保住：

- #1 截在 `"content": "# 杭州西湖六大`，丢掉第 2、3 条结果与「周边美食 / 交通方式」。
- #2 截在 URL 中途，丢掉「免预约群体凭证件入馆 / 团队须提前预约 / 云上浙博小程序」等**关键预约条件**。
- #3 截在 URL 中途，丢掉门票人群适配与老人儿童路线建议。
- #4 截在 `"content": "# 杭州地铁怎么收费的`，丢掉**全部票价规则**与旅游票细则。
- #5 截在 `说明：B.md 明`，丢掉 12 条来源链接与「未逐页核验全文」备注。

完整原文与预览的并排对照见 `compression_review.html`。

### 3.4 任务状态与连续修改

`state.json` 最终值：

| 字段 | 值 | 来源 |
| --- | --- | --- |
| `walk_km_per_day` | 5 | `/walk 5` |
| `budget_cny` | 2000 | 初始用户确认 |
| `return_before` | 17:00 | 初始用户确认 |

`changes` 共 4 条（3 次初始 confirm + 1 次命令更新）。`/walk 5` 生成的 user 消息要求模型「先读取已有 itinerary.md，按当前已确认的约束调整方案，保存并回读核对」；
模型据此把首版行程改成「步行上限 5 公里版」，最终版本 `756904de2d4bd38d`，并在回复中说明「搜索次数已达 4 次上限，本次调整未新增检索」，把各段步行距离、公交站点等标为估算或未核实项。

### 3.5 缓存命中曲线

命中量从 1024 逐步增长到 25088（请求 12 达 99.0%），说明**稳定内容前置 + 工具定义顺序确定**确实让前缀复用随历史增长。

但请求 8 出现明显断崖：命中率从 83.7% 骤降到 **9.7%**（命中 896 / 输入 9220）。原因是压缩把旧轮次的长正文换成预览，**改变了此前一直复用的前缀**，服务端缓存失效一次；从请求 9 起新的前缀重新稳定，命中率回到 75%~99%。这正是本章需要权衡的地方：压缩省了输入 token，但会打断前缀复用，两者收益要一起看。

### 3.6 `read_archive` 调用次数：0

模型没有回读归档，而是靠当前轮重新 `read_plan` 取得最新版行程（版本 `756904de2d4bd38d`）。
压缩没有造成依据缺失，也印证了归档是「当时保存的原文快照」而非最新资料。若后续需要核对浙博预约细则或地铁票价，就必须用 `archive_key` 回读，或重新查询。

---

## 4. 观察与结论

1. **组装器与循环解耦**：`agent_loop` 未改，上下文管理只占「调用模型之前」一步；`requests.jsonl` 与 `messages.json` 可逐轮核对究竟什么进了模型输入。
2. **必选内容受保护**：本次 `selected_turns=1`、`dropped_turns=0`，旧轮次没有被整轮丢弃，只压缩长正文；`state_message_inserted=True` 说明当前约束始终在输入里。
3. **压缩有代价**：省下约 12670 token 估算量，但请求 8 的缓存命中率跌到 9.7%；输入规模与缓存复用要一起评估。
4. **预览是安全网，不是完整依据**：200 字符硬截断可能切掉关键条件，所以 `note` 明确提示「需要细节请回读」，且 `read_archive` 按哈希校验保证取回的是当时的原文。
5. **预算决策**：真实模型的长资料让「当前轮必选内容」一度达到 25585 token，超过原 28000/3000 的上限。按本章原则不能删本轮依据，因此把默认预算提高到 64000/6000，而不是截断结果；紧预算下仍明确抛 `InputTooLong`。
6. **本地估算 ≠ 服务端账单**：表中估算 token 与 `usage.jsonl` 的实际输入量并不相等（例如请求 13 估算 42135、实际输入 28793），预算口径只用于内部控制与横向比较。
