#!/usr/bin/env python3
"""第 3 章自测：上下文组装、任务状态、归档回读、实验与端到端演示。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from travel_agent.context import (Archive, ContextBuilder, ContextStructureError,
                                  InputTooLong, ReferenceTokenizer, TaskState,
                                  common_prefix_tokens, parse_usage, split_turns)
from travel_agent.experiments import run_experiment
from travel_agent.harness import (DEFAULT_STATE, apply_command, config_report,
                                  run_once)
from travel_agent.registry import ToolRegistry


def long_text(tag="公告"):
    return (f"[{tag}] 取消期限为出发前 48 小时，适用人群含老年人优惠；"
            "遇暴雨可改期，团队票不含讲解服务。") * 14


def history():
    return [
        {"role": "system", "content": "你是旅行规划助手，注明未确认的信息。"},
        {"role": "user", "content": "任务：安排杭州两日游"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "read_document", "arguments": '{"name":"B.md"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": long_text()},
        {"role": "assistant", "content": "已记录公告条款"},
        {"role": "user", "content": "再根据预算调整一下"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {
                "name": "read_plan", "arguments": '{"name":"itinerary.md"}'}}]},
        {"role": "tool", "tool_call_id": "c2",
         "content": json.dumps({"ok": True, "text": "草案", "version": "v1"}, ensure_ascii=False)},
    ]


def tools():
    return [{"type": "function", "function": {
        "name": "read_archive", "description": "按归档标识回读原文",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"]}}}]


class TestTokenizer(unittest.TestCase):
    def test_deterministic_and_layout_matters(self):
        tok = ReferenceTokenizer()
        text = "预算 1500 元，每日步行不超过 8 公里。"
        self.assertEqual(tok.count(text), tok.count(text))
        self.assertGreater(tok.count(text), 0)
        compact = json.dumps({"a": text}, ensure_ascii=False)
        pretty = json.dumps({"a": text}, ensure_ascii=False, indent=2)
        self.assertNotEqual(tok.count(compact), tok.count(pretty))

    def test_estimate_includes_template_and_tools(self):
        msgs = [{"role": "user", "content": "预算 1500 元"}]
        builder = ContextBuilder(TaskState(), Archive(Path(tempfile.mkdtemp()) / "a"))
        self.assertGreater(builder.estimate(msgs, tools()),
                            ReferenceTokenizer().count("预算 1500 元"))
        self.assertGreater(builder.tools_tokens(tools()), 0)


class TestTaskState(unittest.TestCase):
    def test_confirm_records_source_and_history(self):
        st = TaskState({"walk_km_per_day": (8, "初始用户确认")})
        st.confirm("walk_km_per_day", 5, "/walk 5")
        self.assertEqual(st.values["walk_km_per_day"], {"value": 5, "source": "/walk 5"})
        self.assertEqual(len(st.changes), 2)
        self.assertIsNone(st.changes[0]["from"])
        self.assertEqual(st.changes[1]["from"], 8)
        self.assertIn("5", st.message()["content"])
        self.assertEqual(st.to_dict()["fields"]["budget_cny"], "总预算（元）")

    def test_only_explicit_command_updates_state(self):
        st = TaskState(DEFAULT_STATE)
        prompt, info = apply_command(st, "这次想少走一点，每天 5 公里就好")
        self.assertIsNone(info)
        self.assertEqual(prompt, "这次想少走一点，每天 5 公里就好")
        self.assertEqual(st.values["walk_km_per_day"]["value"], 8)
        prompt, info = apply_command(st, "/walk 5")
        self.assertEqual(info["source"], "/walk 5")
        self.assertEqual(st.values["walk_km_per_day"]["value"], 5)
        self.assertIn("读取已有 itinerary.md", prompt)
        apply_command(st, "/return 16:00")
        self.assertEqual(st.values["return_before"]["value"], "16:00")
        with self.assertRaises(ValueError):
            apply_command(st, "/walk abc")


class TestSplitTurns(unittest.TestCase):
    def test_splits_by_user_and_tracks_pending(self):
        system, turns = split_turns(history())
        self.assertEqual(len(system), 1)
        self.assertEqual(len(turns), 2)
        self.assertEqual([len(t) for t in turns], [4, 3])

    def test_rejects_orphan_tool_message(self):
        msgs = history()
        msgs.insert(4, {"role": "tool", "tool_call_id": "nope", "content": "{}"})
        with self.assertRaises(ContextStructureError):
            split_turns(msgs)

    def test_rejects_missing_result(self):
        msgs = history()[:-1]
        with self.assertRaises(ContextStructureError):
            split_turns(msgs)

    def test_rejects_duplicate_call_ids(self):
        msgs = history()
        msgs[2]["tool_calls"].append(dict(msgs[2]["tool_calls"][0]))
        with self.assertRaises(ContextStructureError):
            split_turns(msgs)


class TestArchive(unittest.TestCase):
    def setUp(self):
        self.arc = Archive(Path(tempfile.mkdtemp()) / "archive")

    def test_save_read_and_hash_check(self):
        text = long_text()
        key = self.arc.save(text)
        self.assertEqual(len(key), 64)
        self.assertEqual(key, self.arc.hash_text(text))
        read = self.arc.read(key)
        self.assertTrue(read["ok"])
        self.assertEqual(read["text"], text)
        self.assertEqual(len(self.arc.listing()), 1)
        # 篡改归档文件后必须明确报错
        (self.arc.directory / (key + ".txt")).write_text(text + "改动", encoding="utf-8")
        self.assertEqual(self.arc.read(key)["error"], "archive_changed")

    def test_invalid_and_missing_key(self):
        self.assertEqual(self.arc.read("x" * 64)["error"], "invalid_archive_key")
        self.assertEqual(self.arc.read("a" * 64)["error"], "archive_not_found")

    def test_register_as_tool(self):
        registry = ToolRegistry()
        self.arc.register(registry)
        self.assertIn("read_archive", registry.definitions()[0]["function"]["name"])
        key = self.arc.save(long_text())
        call = {"id": "t1", "type": "function", "function": {
            "name": "read_archive", "arguments": json.dumps({"key": key})}}
        result = json.loads(registry.execute(call))
        self.assertTrue(result["ok"])
        self.assertIn("原文快照", result["note"])


class TestContextBuilder(unittest.TestCase):
    def setUp(self):
        self.arc = Archive(Path(tempfile.mkdtemp()) / "archive")
        self.state = TaskState(DEFAULT_STATE)
        self.state.confirm("walk_km_per_day", 5, "/walk 5")

    def test_build_protects_state_and_current_turn(self):
        builder = ContextBuilder(self.state, self.arc)
        view, diag = builder.build(history(), tools())
        roles = [m["role"] for m in view]
        self.assertEqual(roles[0], "system")
        texts = "\n".join(m["content"] for m in view if m["role"] == "user")
        self.assertIn("5", texts)
        self.assertIn("再根据预算调整一下", texts)
        self.assertLessEqual(diag["input_messages"], diag["history_messages"] + 1)
        self.assertEqual(diag["prefix_order"], "system → 旧轮次 → 任务状态 → 当前轮")

    def test_compact_keeps_role_and_call_id(self):
        builder = ContextBuilder(self.state, self.arc)
        candidate, keys = builder.compact(history()[:5][2:])
        tool_msg = [m for m in candidate if m["role"] == "tool"][0]
        self.assertEqual(tool_msg["tool_call_id"], "c1")
        payload = json.loads(tool_msg["content"])
        self.assertTrue(payload["archived"])
        self.assertEqual(payload["read_with"], "read_archive")
        self.assertEqual(keys[0], payload["archive_key"])

    def test_build_compacts_old_turns(self):
        builder = ContextBuilder(self.state, self.arc, max_tokens=6000, reserve_tokens=1000)
        view, diag = builder.build(history(), tools())
        self.assertGreaterEqual(diag["compacted"], 1)
        self.assertEqual(len(diag["archive_keys"]), diag["compacted"])
        self.assertTrue(any('"archived": true' in (m.get("content") or "")
                            for m in view if m["role"] == "tool"))

    def test_input_too_long_stops_submission(self):
        builder = ContextBuilder(self.state, self.arc, max_tokens=900, reserve_tokens=800)
        with self.assertRaises(InputTooLong):
            builder.build(history(), tools())

    def test_selection_order_newest_first(self):
        builder = ContextBuilder(self.state, self.arc, max_tokens=2000, reserve_tokens=300)
        view, diag = builder.build(history(), tools())
        if diag["dropped_turns"] > 0:
            self.assertEqual(diag["selected_turns"] + diag["dropped_turns"],
                             diag["history_turns"] - 1)


class TestUsageAndPrefix(unittest.TestCase):
    def test_parse_usage_hit_zero_missing(self):
        hit = parse_usage({"prompt_tokens": 1652,
                           "prompt_tokens_details": {"cached_tokens": 1408}})
        self.assertTrue(hit["available"])
        self.assertEqual(hit["hit"], 1408)
        self.assertAlmostEqual(hit["ratio"], 0.8523, places=3)
        zero = parse_usage({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}})
        self.assertTrue(zero["available"])
        self.assertEqual(zero["hit"], 0)
        missing = parse_usage({"prompt_tokens": 100})
        self.assertFalse(missing["available"])
        deepseek = parse_usage({"prompt_tokens": 100, "prompt_cache_hit_tokens": 60})
        self.assertEqual(deepseek["source"], "prompt_cache_hit_tokens")

    def test_common_prefix_position(self):
        tok = ReferenceTokenizer()
        stable = {"messages": [{"role": "user", "content": "稳定旅行材料" * 20}]}
        def req(code, front):
            tag = {"role": "user", "content": "本次代号：" + code}
            return {"messages": [tag, stable["messages"][0]] if front
                    else [stable["messages"][0], tag]}
        front = common_prefix_tokens(tok, req("A", True), req("B", True))
        back = common_prefix_tokens(tok, req("A", False), req("B", False))
        self.assertGreater(back, front)


class TestHarness(unittest.TestCase):
    def test_demo_run_writes_full_history_and_requests(self):
        result = run_once(demo=True, max_tokens=28000, reserve_tokens=3000)
        base = Path(result["run_dir"])
        self.assertTrue((base / "messages.json").is_file())
        self.assertTrue((base / "requests.jsonl").is_file())
        self.assertTrue((base / "state.json").is_file())
        self.assertTrue((base / "itinerary.md").is_file())
        self.assertEqual(len(result["requests"]), result["counts"]["model_calls"])
        for record in result["requests"]:
            self.assertIn("diagnostics", record)
            self.assertLessEqual(len(record["messages"]), len(result["messages"]) + 1)
        self.assertIsNone(result["error"])

    def test_followups_keep_latest_constraints(self):
        result = run_once(demo=True, followups=["/walk 5", "/return 16:00"])
        plan = (Path(result["run_dir"]) / "itinerary.md").read_text(encoding="utf-8")
        self.assertIn("5 公里", plan)
        self.assertIn("16:00", plan)
        self.assertEqual(result["state"]["values"]["walk_km_per_day"]["source"], "/walk 5")
        self.assertEqual(result["state"]["values"]["return_before"]["source"], "/return 16:00")
        self.assertEqual(len(result["turns"]), 3)

    def test_config_report_has_budget(self):
        report = config_report()
        self.assertIn("budget", report)
        self.assertIn("/walk", report["commands"])
        self.assertIn("walk_km_per_day", report["state_fields"])


class TestExperiments(unittest.TestCase):
    def test_all_experiments_pass(self):
        for kind in ("3-1", "3-2", "3-4"):
            result = run_experiment(kind)
            self.assertTrue(result["passed"], kind)


class TestRegressionCh02(unittest.TestCase):
    def test_loop_has_no_tool_branches(self):
        loop = (ROOT / "travel_agent" / "loop.py").read_text(encoding="utf-8")
        self.assertNotIn("read_document", loop)
        self.assertNotIn("save_plan", loop)

    def test_registry_still_validates(self):
        from travel_agent.registry import validate
        with self.assertRaises(ValueError):
            validate({"x": 1}, {"type": "object", "additionalProperties": False, "properties": {}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
