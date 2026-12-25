#!/usr/bin/env python3
"""旅行规划助手（第 3 章：理解上下文）命令行入口。

示例：
    python -X utf8 main.py --server --port 8766          # HTML 交互界面
    python -X utf8 main.py --demo --followups "/walk 5,/return 16:00"
    python -X utf8 main.py --budget 12000               # 收紧输入预算
    python -X utf8 main.py --practice input             # 不连模型，查看一次组装输入
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travel_agent.harness import (DEFAULT_STATE, TASK, config_report, run_once)  # noqa: E402


def practice(kind, max_tokens=None, reserve_tokens=None):
    """四项本地练习：不调用远端模型，直观观察输入组装的内部行为。"""
    from datetime import datetime
    from travel_agent.context import (Archive, ContextBuilder, TaskState,
                                     common_prefix_tokens, parse_usage)
    from travel_agent.harness import apply_command
    from travel_agent.registry import ToolRegistry

    budget = max_tokens or 28000
    reserve = reserve_tokens or 3000
    out = ROOT / "runs" / ("practice-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    out.mkdir(parents=True, exist_ok=True)
    archive = Archive(out / "archive")
    archive.register(ToolRegistry())
    tools = [{"type": "function", "function": {
        "name": "read_archive", "description": "按归档标识回读完整原文",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"]}}}]
    long_text = ("景区公告：取消期限为出发前 48 小时，适用人群含老年人优惠；"
                "遇暴雨可改期，但需在 24 小时内提交申请；团队票不含讲解服务。") * 12
    state = TaskState(DEFAULT_STATE)
    builder = ContextBuilder(state, archive, max_tokens=budget, reserve_tokens=reserve)
    history = [
        {"role": "system", "content": "你是旅行规划助手，注明未确认的信息。"},
        {"role": "user", "content": "任务：安排杭州两日游，并保存行程"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "read_document", "arguments": '{"name":"B.md"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": long_text},
        {"role": "assistant", "content": "已记录公告条款"},
        {"role": "user", "content": "再根据预算调整一下"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {
                "name": "read_plan", "arguments": '{"name":"itinerary.md"}'}}]},
        {"role": "tool", "tool_call_id": "c2",
         "content": json.dumps({"ok": True, "text": "行程草案", "version": "abc"}, ensure_ascii=False)},
    ]
    (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    if kind == "state":
        prompt, info = apply_command(state, "/walk 5")
        history.append({"role": "user", "content": prompt})
        (out / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
        print("[state]", json.dumps(info, ensure_ascii=False))
    elif kind == "budget":
        builder = ContextBuilder(state, archive, max_tokens=1400, reserve_tokens=300)
    elif kind == "recover":
        builder = ContextBuilder(state, archive, max_tokens=28000, reserve_tokens=3000)

    view, diag = builder.build(history, tools)
    (out / "request.json").write_text(json.dumps({"messages": view, "tools": tools},
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "state.json").write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    (out / "diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print("[%s] history=%d view=%d est=%d limit=%d compacted=%d selected=%d dropped=%d"
          % (kind, diag["history_messages"], diag["input_messages"], diag["estimated_tokens"],
             diag["input_limit"], diag["compacted"], diag["selected_turns"], diag["dropped_turns"]))
    if kind == "recover":
        keys = archive.listing()
        print("[recover] archive files =", len(keys))
        if keys:
            read = archive.read(keys[0]["key"])
            print("[recover] read ok =", read.get("ok"), "| chars =", read.get("chars"))
        print("[recover] usage parse =", parse_usage(
            {"prompt_tokens": 1652, "prompt_tokens_details": {"cached_tokens": 1408}}))
        stable = {"messages": [{"role": "user", "content": "稳定材料"}]}
        print("[recover] common prefix (identical) =",
              common_prefix_tokens(builder.tokenizer, stable, stable))
    print("[output]", out)
    return 0


def main():
    parser = argparse.ArgumentParser(description="旅行规划助手 v3.0.0（理解上下文）")
    parser.add_argument("--task", default=TASK, help="用户任务描述")
    parser.add_argument("--docs", default=None, help="资料目录，默认项目 documents/")
    parser.add_argument("--mcp", action="store_true", help="通过 MCP stdio 服务读取资料")
    parser.add_argument("--skill", action="store_true", help="启用 Skill 按需加载")
    parser.add_argument("--maps", action="store_true", help="接入高德 MCP 地图服务")
    parser.add_argument("--discovery", action="store_true", help="启用工具按需发现")
    parser.add_argument("--demo", action="store_true", help="使用本地演示模型跑通真实工具链")
    parser.add_argument("--budget", type=int, default=None, help="输入预算上限（token 估算口径）")
    parser.add_argument("--reserve", type=int, default=None, help="为输出与后续工具返回预留的空间")
    parser.add_argument("--followups", default="", help='连续修改命令，逗号分隔，如 "/walk 5,/return 16:00"')
    parser.add_argument("--fault", choices=["drop_response_after_write", "fail_before_write"],
                        default=None, help="向行程保存注入教学故障")
    parser.add_argument("--practice", choices=["input", "state", "budget", "recover"],
                        default=None, help="运行不连模型的本地练习")
    parser.add_argument("--server", action="store_true", help="启动本地 Web 界面")
    parser.add_argument("--port", type=int, default=8766, help="Web 服务端口，默认 8766")
    args = parser.parse_args()

    if args.practice:
        return practice(args.practice, args.budget, args.reserve)
    if args.server:
        from travel_agent.server import create_server
        server = create_server(port=args.port)
        print(f"旅行规划助手已启动：http://127.0.0.1:{args.port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止")
        finally:
            server.server_close()
        return 0

    caps = {"mcp": args.mcp, "skill": args.skill, "maps": args.maps,
            "discovery": args.discovery}
    status = config_report()
    if not args.demo and not status["ready"]:
        print("尚未配置真实模型，请在 .env 中填写：" + ", ".join(status["missing"]))
        print("可先执行：python -X utf8 main.py --demo --skill 体验完整工具链")
        return 1

    docs = None
    if args.docs:
        directory = Path(args.docs)
        docs = {name: (directory / name).read_text(encoding="utf-8")
                for name in ("A.md", "B.md") if (directory / name).is_file()}
    followups = [x.strip() for x in args.followups.split(",") if x.strip()]
    result = run_once(task=args.task, docs=docs, caps=caps, fault=args.fault,
                      demo=args.demo, max_tokens=args.budget, reserve_tokens=args.reserve,
                      followups=followups)
    print(f"输出目录：{result['run_dir']}")
    print(f"模型调用：{result['counts']['model_calls']} 轮，工具调用：{result['counts']['tools']} 次")
    print(f"实际请求：{len(result['requests'])} 次，详见 requests.jsonl")
    diag = result["diagnostics"]
    if diag:
        print(f"最近一次输入：{diag['estimated_tokens']} / {diag['input_limit']} token（估算） | "
              f"完整历史 {diag['history_messages']} 条 → 本轮 {diag['input_messages']} 条 | "
              f"压缩 {diag['compacted']} 处")
    print("\n--- 最终回复 ---\n" + result["answer"])
    if result["error"]:
        print("\n--- 中止原因 ---\n" + result["error"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
