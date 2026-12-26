# 旅行规划助手 · 第 3 章「理解上下文」

《How Agentic》上篇第 3 章的可运行复现：沿用第 2 章的行动循环与工具登记表，
在**每次调用模型之前**接入上下文组装器，把完整历史筛选压缩成本轮真正提交的输入：

`C_t = Encode(Select(S_t, q_t, B_t))`

整套实现保持零第三方依赖，系统状态、当前有效要求、本轮实际输入三者分离，`agent_loop` 从前章至今未改动。

## 快速开始

```bash
pip install -r requirements.txt       # 无必需依赖，可跳过
cp .env.example .env                  # 填写 BOOK_BASE_URL / BOOK_API_KEY / BOOK_MODEL
python -X utf8 main.py --server --port 8766
```

打开 http://127.0.0.1:8766 。未配置 `.env` 也能运行「本地演示」与三项实验（不调用远端模型）。

命令行方式：

```bash
python -X utf8 main.py --demo                        # 本地脚本模型跑通完整工具链
python -X utf8 main.py --budget 22000 --reserve 3000 # 收紧输入预算观察旧轮次退出
python -X utf8 main.py --practice input              # 不连模型，查看一次最小组装输入
python -X utf8 main.py --practice state              # 查看已确认状态与更新来源
python -X utf8 main.py --practice budget             # 对比两种预算下的选留与压缩
python -X utf8 main.py --practice recover            # 查看归档回读与原文校验
python tests/run_selftest.py                         # 24 项单元测试 + 5 项静态扫描
```

## 本章新增了什么

| 组件 | 位置 | 作用 |
| --- | --- | --- |
| `TaskState` | `travel_agent/context.py` | 保存已确认约束及更新来源，旧要求仍留在完整历史 |
| `split_turns` | `travel_agent/context.py` | 按用户消息分轮，`pending` 集合校验工具请求与结果成对完整 |
| `Archive` | `travel_agent/context.py` | 以内容哈希为标识保存长工具正文，登记 `read_archive` 供回读 |
| `ContextBuilder` | `travel_agent/context.py` | `estimate` / `compact` / `build`，按预算从近到远选留旧轮次，必选超预算抛 `InputTooLong` |
| `parse_usage` / `common_prefix_tokens` | `travel_agent/context.py` | 解析缓存命中字段（区分命中量为 0 与未返回字段），统计跨请求共同前缀 |
| `model()` 组装步骤 | `travel_agent/harness.py` | 先 `build(messages, tools)` 再 `complete`，循环本身不变 |

交互命令（只有这些明确入口会改写已确认状态）：

```text
/walk 5        每日步行上限改为 5 公里
/budget 1200    预算改为 1200 元
/return 16:00   第二天返回龙翔桥的截止时间改为 16:00
```

普通自然语言消息照常进入历史，但程序不会自动从中提取状态字段。

## 运行留痕

每次运行生成 `runs/<时间戳>/`：

- `messages.json` —— 完整会话历史，含被移出输入的旧正文与原始工具结果
- `requests.jsonl` —— **每次实际发往模型**的 `view`、工具定义与 `diagnostics`
- `usage.jsonl` —— 模型服务返回的真实用量（含缓存命中字段时一并解析）
- `state.json` —— 已确认状态与更新来源
- `diagnostics.json` —— 逐次请求的估算 token、选留/退出轮次与压缩处数
- `archive/` —— 长工具正文归档，按 SHA-256 标识回读
- `itinerary.md` / `answer.md` / `trace.json`

预算估算使用内置参考分词器，把消息模板与工具定义一并计入，用于内部控制与横向比较；**精确用量以 `usage.jsonl` 为准**。压缩会改变旧前缀，导致一次缓存命中率下跌，这两笔账要一起看。

## 前端能力

- 输入预算与预留空间可调，实时看 `estimated_tokens` / 消息数变化，点「只组装输入」不调用模型即可预览 `view`
- 完整历史 `messages.json` 与本轮 `view` 并排对照，标出被压缩为预览的工具结果
- 任务状态面板、`/walk` 等命令入口、归档列表与 `read_archive` 回读
- 逐次请求视图与工具调用、服务端用量与缓存命中率对照
- 实验台：3-1 文本长度与 token 长度、3-2 两种预算的压缩与恢复、3-4 共同前缀与变化位置

## 安全边界

不静默丢弃必选依据（超预算直接抛 `InputTooLong`）；旧要求不改写历史，只以独立状态消息告知模型当前约束；
外部资料只留在工具结果中，不混入系统消息；归档回读复核哈希，且归档是当时保存的快照而非重新查询的最新资料；
命中量为 0 与未返回命中字段严格区分；密钥只在服务端 `.env` 读取，前端与请求留痕均不接触。

完整代码按第 2 章的零第三方依赖风格实现，不执行真实订票或预约。
