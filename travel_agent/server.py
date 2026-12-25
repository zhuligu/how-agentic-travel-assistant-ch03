#!/usr/bin/env python3
"""旅行规划助手本地 Web 服务（第 3 章，仅 Python 标准库）。

启动：python -X utf8 main.py --server --port 8766
访问：http://127.0.0.1:8766
"""

import argparse
import errno
import json
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from .context import Archive, ContextBuilder, InputTooLong, TaskState, parse_usage
from .experiments import EXPERIMENTS, run_experiment
from .harness import (DEFAULT_STATE, MAX_MODEL_CALLS, TASK, config_report,
                      run_once)
from .loop import MAX_MODEL_CALLS  # noqa: F401  (保持与循环一致的展示口径)
from .plan_tools import PLAN_NAME, content_version
from .registry import MAX_TOOL_CALLS
from .search import MAX_SEARCHES

WEB_DIR = ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "documents"
RUNS_DIR = ROOT / "runs"
SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
RUN_FILES = {"answer.md", "messages.json", "trace.json", "itinerary.md",
             "requests.jsonl", "usage.jsonl", "state.json", "diagnostics.json",
             "answers.json"}


def _preview_tools():
    """预览用的工具定义，与真实登记表口径一致且顺序确定。"""
    def fn(name, description):
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": {}, "required": []}}}
    return [fn("search_web", "搜索网页，返回标题、链接与摘要。"),
            fn("read_document", "按相对路径读取旅行资料目录中的 UTF-8 文件。"),
            fn("read_plan", "回读 itinerary.md 并获取内容版本"),
            fn("save_plan", "按版本检查保存 itinerary.md，防止旧方案覆盖更新"),
            fn("read_archive", "按归档标识回读被压缩的长工具正文")]


def _default_tools():
    return [{"name": item["function"]["name"], "summary": item["function"]["description"]}
            for item in _preview_tools()]


def _read_plan(run_dir):
    path = Path(run_dir) / PLAN_NAME
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return {"text": text, "version": content_version(text) if text else "missing",
            "exists": bool(text)}


def _list_runs():
    if not RUNS_DIR.is_dir():
        return []
    return sorted((p.name for p in RUNS_DIR.iterdir()
                   if p.is_dir() and not p.name.startswith("practice-")
                   and SAFE_NAME.match(p.name)), reverse=True)[:20]


def _latest_run():
    runs = _list_runs()
    return RUNS_DIR / runs[0] if runs else None


def _run_base(run_id):
    if run_id:
        if not SAFE_NAME.match(run_id):
            raise ValueError("非法运行目录")
        return RUNS_DIR / run_id
    return _latest_run()


def _load_history_state(base):
    history = None
    initial = DEFAULT_STATE
    msgs_path = base / "messages.json"
    state_path = base / "state.json"
    if msgs_path.is_file():
        history = json.loads(msgs_path.read_text(encoding="utf-8"))
    if state_path.is_file():
        saved = json.loads(state_path.read_text(encoding="utf-8")).get("values") or {}
        initial = {field: (item["value"], item["source"]) for field, item in saved.items()}
    return history, initial


def _context_preview(base, max_tokens, reserve_tokens):
    if base is None or not base.is_dir():
        raise ValueError("尚无运行记录，请先运行一次")
    history, initial = _load_history_state(base)
    if not history:
        raise ValueError("缺少完整历史文件")
    state = TaskState(initial)
    archive = Archive(base / "archive")
    builder = ContextBuilder(state, archive, max_tokens=max_tokens,
                             reserve_tokens=reserve_tokens)
    view, diagnostics = builder.build(history, _preview_tools())
    usage = []
    usage_path = base / "usage.jsonl"
    if usage_path.is_file():
        usage = [json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    return {"ok": True, "view": view, "diagnostics": diagnostics,
            "history": history, "state": state.to_dict(),
            "archive": archive.listing(), "usage": usage,
            "compressed": [m for m in view if m.get("role") == "tool"
                           and '"archived": true' in (m.get("content") or "")]}


def _context_detail(base):
    if base is None or not base.is_dir():
        return {"ok": True, "exists": False}
    def load(name, default=None, jsonl=False):
        path = base / name
        if not path.is_file():
            return default
        if jsonl:
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        return json.loads(path.read_text(encoding="utf-8"))
    return {"ok": True, "exists": True,
            "run": base.name,
            "messages": load("messages.json", []),
            "requests": load("requests.jsonl", [], jsonl=True),
            "usage": load("usage.jsonl", [], jsonl=True),
            "state": load("state.json", {}),
            "diagnostics": load("diagnostics.json", {}),
            "answers": load("answers.json", []),
            "archive": Archive(base / "archive").listing()}


class Handler(BaseHTTPRequestHandler):
    server_version = "TravelPlanner/3.0"

    def log_message(self, fmt, *args):
        print("[web]", self.address_string(), fmt % args)

    def _json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, content_type):
        if not path.is_file():
            self._json({"ok": False, "error": "文件不存在"}, HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 2 * 1024 * 1024:
            raise ValueError("请求体为空或超过 2MB 限制")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    @staticmethod
    def _budget(data):
        def value(key, fallback):
            raw = data.get(key)
            if raw is None:
                return fallback
            if not isinstance(raw, int) or raw <= 0:
                raise ValueError(f"{key} 必须是正整数")
            return raw
        cfg = config_report()["budget"]
        return value("max_tokens", cfg["max_input_tokens"]), value("reserve_tokens", cfg["reserve_tokens"])

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = dict(pair.split("=", 1) for pair in parsed.query.split("&") if "=" in pair)
        try:
            if path in ("/", "/index.html"):
                self._file(WEB_DIR / "web" / "index.html", "text/html; charset=utf-8")
            elif path == "/api/status":
                latest = _latest_run()
                self._json({"ok": True, "config": config_report(),
                            "default_task": TASK,
                            "documents": {name: (DOCS_DIR / name).read_text(encoding="utf-8")
                                          if (DOCS_DIR / name).is_file() else ""
                                          for name in ("A.md", "B.md")},
                            "plan": _read_plan(latest) if latest else
                                    {"text": "", "version": "missing", "exists": False},
                            "runs": _list_runs(), "tools": _default_tools(),
                            "experiments": EXPERIMENTS,
                            "limits": {"max_model_calls": MAX_MODEL_CALLS,
                                       "max_tool_calls": MAX_TOOL_CALLS,
                                       "max_searches": MAX_SEARCHES}})
            elif path == "/api/context":
                self._json(_context_detail(_run_base(query.get("run", ""))))
            elif path == "/api/plan":
                base = _run_base(query.get("run", ""))
                self._json({"ok": True, "plan": _read_plan(base) if base else
                            {"text": "", "version": "missing", "exists": False}})
            elif path == "/api/archive":
                base = _run_base(query.get("run", ""))
                self._json({"ok": True, "archive": Archive(base / "archive").listing()
                            if base else []})
            elif path == "/api/runs":
                self._json({"ok": True, "runs": _list_runs()})
            elif path.startswith("/api/runs/"):
                parts = path[len("/api/runs/"):].split("/")
                if len(parts) != 2 or not SAFE_NAME.match(parts[0]) or parts[1] not in RUN_FILES:
                    self._json({"ok": False, "error": "非法路径"}, HTTPStatus.BAD_REQUEST)
                    return
                target = (RUNS_DIR / parts[0] / parts[1]).resolve()
                if not target.is_relative_to(RUNS_DIR.resolve()):
                    self._json({"ok": False, "error": "越界访问被拒绝"}, HTTPStatus.FORBIDDEN)
                    return
                ctype = ("text/markdown; charset=utf-8" if parts[1].endswith(".md")
                         else "application/json; charset=utf-8")
                self._file(target, ctype)
            else:
                self._json({"ok": False, "error": "接口不存在"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._json({"ok": False, "error": f"服务异常：{type(exc).__name__}"},
                       HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            data = self._read_json_body()
            if path == "/api/run":
                task = str(data.get("task") or TASK).strip()
                if not 1 <= len(task) <= 2000:
                    raise ValueError("任务描述必须为 1~2000 个字符")
                docs = {}
                for key in ("A.md", "B.md"):
                    value = data.get(key)
                    if value is not None:
                        if not isinstance(value, str) or len(value) > 8000:
                            raise ValueError(f"{key} 必须是 8000 字符以内的文本")
                        docs[key] = value
                caps = data.get("caps") or {}
                if not isinstance(caps, dict):
                    raise ValueError("caps 必须是对象")
                caps = {key: bool(caps.get(key, False))
                        for key in ("mcp", "skill", "maps", "discovery")}
                demo = bool(data.get("demo", False))
                status = config_report()
                if not demo and not status["ready"]:
                    self._json({"ok": False,
                                "error": "尚未配置真实模型，请在 .env 中填写：" +
                                         ", ".join(status["missing"]),
                                "missing": status["missing"], "demo_available": True},
                               HTTPStatus.PRECONDITION_FAILED)
                    return
                max_tokens, reserve = self._budget(data)
                if reserve >= max_tokens:
                    raise ValueError("预留量必须小于输入预算")
                followups = data.get("followups") or []
                if not isinstance(followups, list) or any(not isinstance(x, str) for x in followups):
                    raise ValueError("followups 必须是字符串数组")
                base = _run_base(str(data.get("continue_from") or ""))
                history, initial = (_load_history_state(base)
                                    if data.get("continue_from") and base else (None, None))
                if data.get("continue_from") and history is None:
                    raise ValueError("指定的运行目录没有完整历史")
                result = run_once(task=task, docs=docs, caps=caps, demo=demo,
                                  max_tokens=max_tokens, reserve_tokens=reserve,
                                  followups=followups, messages=history,
                                  initial_state=initial)
                self._json({"ok": True, "answer": result["answer"], "trace": result["trace"],
                            "sources": result["sources"], "counts": result["counts"],
                            "meta": result["meta"], "caps": result["caps"],
                            "state": result["state"], "diagnostics": result["diagnostics"],
                            "requests": [{"seq": r["seq"], "diagnostics": r["diagnostics"],
                                          "messages": r["messages"]} for r in result["requests"]],
                            "turns": result["turns"], "run_dir": Path(result["run_dir"]).name,
                            "plan": _read_plan(result["run_dir"]), "demo": result["demo"],
                            "error": result["error"], "runs": _list_runs()})
            elif path == "/api/context/preview":
                max_tokens, reserve = self._budget(data)
                if reserve >= max_tokens:
                    raise ValueError("预留量必须小于输入预算")
                try:
                    self._json(_context_preview(_run_base(str(data.get("run") or "")),
                                                max_tokens, reserve))
                except InputTooLong as exc:
                    self._json({"ok": False, "error": str(exc), "input_too_long": True},
                               HTTPStatus.BAD_REQUEST)
            elif path == "/api/archive/read":
                key = str(data.get("key") or "")
                base = _run_base(str(data.get("run") or ""))
                if base is None:
                    raise ValueError("尚无运行目录")
                self._json({"ok": True, "result": Archive(base / "archive").read(key)})
            elif path == "/api/docs":
                for key in ("A.md", "B.md"):
                    value = data.get(key)
                    if value is not None:
                        if not isinstance(value, str) or len(value) > 8000:
                            raise ValueError(f"{key} 必须是 8000 字符以内的文本")
                        (DOCS_DIR / key).write_text(value, encoding="utf-8")
                self._json({"ok": True, "message": "已保存到 documents/ 目录"})
            elif path == "/api/plan":
                run_id = str(data.get("run") or "")
                text = data.get("text")
                if not isinstance(text, str) or len(text) > 20000:
                    raise ValueError("行程正文必须是 20000 字符以内的文本")
                base = _run_base(run_id)
                if base is None or not base.is_dir():
                    self._json({"ok": False, "error": "尚无运行目录，请先运行一次"},
                               HTTPStatus.NOT_FOUND)
                    return
                target = (base / PLAN_NAME).resolve()
                if not target.is_relative_to(RUNS_DIR.resolve()):
                    self._json({"ok": False, "error": "越界访问被拒绝"}, HTTPStatus.FORBIDDEN)
                    return
                target.write_text(text, encoding="utf-8")
                self._json({"ok": True, "plan": _read_plan(base),
                            "message": "已更新行程文件，新版本已生成"})
            elif path == "/api/experiment":
                kind = str(data.get("kind") or "")
                self._json({"ok": True, "experiment": run_experiment(kind)})
            else:
                self._json({"ok": False, "error": "接口不存在"}, HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_GATEWAY)
        except Exception as exc:
            self._json({"ok": False, "error": f"服务异常：{type(exc).__name__}"},
                       HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host="127.0.0.1", port=8766):
    try:
        return ThreadingHTTPServer((host, port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(f"端口 {host}:{port} 已被占用：直接访问 http://{host}:{port}，"
                            f"或改用 --port {port + 1} 启动。") from exc
        raise


def main():
    parser = argparse.ArgumentParser(description="旅行规划助手 Web 界面（第 3 章）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = create_server(args.host, args.port)
    print(f"旅行规划助手已启动：http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
