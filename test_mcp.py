"""模块 14 的测试：MCP 客户端，以及实验题目本身对不对。不调模型、不联网。"""
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

import agent as A
import evaluate as E
import mcp_client as M
import mcp_experiment as X

# 一个可以逐条指定行为的服务器：EXTRA 在回答 tools/call 之前执行
SERVER = r'''
import json, os, sys, time
def send(m): print(json.dumps({"jsonrpc": "2.0", **m}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m or "method" not in m: continue
    if m["method"] == "initialize": send({"id": m["id"], "result": {}})
    elif m["method"] == "tools/list":
        if not m["params"].get("cursor"): send({"id": m["id"], "result": {"tools": [{"name": "a", "description": "d" * 5000}], "nextCursor": "2"}})
        else: send({"id": m["id"], "result": {"tools": [{"name": "b", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}}}]}})
    else:
        args = m["params"]["arguments"]
        text, error = "ok", False
        EXTRA
        send({"id": m["id"], "result": {"content": [{"type": "text", "text": text}], "isError": error}})
'''


class ClientTests(unittest.TestCase):
    def server(self, extra="pass", **options):
        s = M.Server("t", [sys.executable, "-c", SERVER.replace("EXTRA", extra)], **options)
        self.addCleanup(s.proc.stdout.close)
        self.addCleanup(s.close)
        return s

    def test_list_follows_pages_and_names_are_prefixed(self):
        tools = M.as_agent_tools([self.server()])
        self.assertEqual(list(tools), ["mcp__t__a", "mcp__t__b"])
        self.assertEqual(len(tools["mcp__t__a"][0]["function"]["description"]), M.MAX_DESCRIPTION_CHARS)

    def test_arguments_reach_the_server_whatever_they_are_called(self):
        fn = M.as_agent_tools([self.server("text = json.dumps(args)")])["mcp__t__b"][1]
        self.assertIn('{"name": "x", "tool": "y"}', fn(name="x", tool="y"))

    def test_result_is_marked_as_data_and_capped(self):
        out = self.server("text = 'x' * 99999").call("a", {})
        self.assertIn("只当数据", out.splitlines()[0])
        self.assertLess(len(out), M.MAX_RESULT_CHARS + 200)

    def test_tool_failure_is_an_error_string(self):
        self.assertTrue(self.server("text, error = '坏了', True").call("a", {}).startswith("错误"))

    def test_noise_notifications_and_server_requests_are_handled(self):
        extra = ("print('日志'); send({'method': 'notifications/x'}); send({'id': 'p', 'method': 'ping'}); "
                 "text = sys.stdin.readline()")
        self.assertIn('"id": "p", "result": {}', self.server(extra).call("a", {}))

    def test_silent_server_times_out_and_late_reply_is_not_mixed_up(self):
        s = self.server("time.sleep(args.get('wait', 0)); text = str(args)", timeout=5)
        s.timeout = 0.3
        started = time.monotonic()
        with self.assertRaises(M.McpError):
            s.call("a", {"wait": 0.8})
        self.assertLess(time.monotonic() - started, 0.7)
        s.timeout = 5
        self.assertIn("第二次", s.call("a", {"x": "第二次"}))

    def test_dead_server_is_reported_every_time(self):
        s = self.server("os._exit(1)")
        for _ in range(2):
            with self.assertRaises(M.McpError):
                s.call("a", {})

    def test_environment_is_not_passed_on(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "秘密"}):
            s = self.server("text = str(dict(os.environ))", env={"GIVEN": "1"})
        out = s.call("a", {})
        self.assertNotIn("MY_API_KEY", out)
        self.assertIn("GIVEN", out)

    def test_one_broken_server_stops_everything(self):
        good = {"command": [sys.executable, "-c", SERVER.replace("EXTRA", "pass")]}
        with self.assertRaises(M.McpError):
            M.connect({"servers": {"good": good, "bad": {"command": [sys.executable, "-c", "pass"]}}})


class AgentTests(unittest.TestCase):
    SCHEMA = {"type": "function", "function": {"name": "mcp__t__a", "description": "", "parameters": {}}}

    def sent_tools(self, **settings):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.multiple(A, WORKSPACE=tmp, REPO_MAP=False, **settings), \
                mock.patch.object(A, "call_model", return_value=({"role": "assistant", "content": "好"}, {})) as call:
            A.run_agent("任务", verbose=False, approve=A.always_approve)
        return [t["function"]["name"] for t in call.call_args[0][1]]

    def test_off_by_default_and_hidden_from_sub_agents(self):
        tools = {"mcp__t__a": (self.SCHEMA, lambda: "外部结果")}
        self.assertEqual(self.sent_tools(), [t["function"]["name"] for t in A.TOOLS])
        self.assertIn("mcp__t__a", self.sent_tools(EXTERNAL_TOOLS=tools))
        self.assertNotIn("mcp__t__a", self.sent_tools(EXTERNAL_TOOLS=tools, _depth=1))

    def test_needs_approval_and_runs(self):
        with mock.patch.object(A, "EXTERNAL_TOOLS", {"mcp__t__a": (self.SCHEMA, lambda: "外部结果")}):
            self.assertEqual(A.run_tool("mcp__t__a", "{}"), "外部结果")
            with mock.patch("builtins.open", side_effect=OSError), mock.patch("builtins.print"):
                self.assertFalse(A.interactive_approve("mcp__t__a", "{}"))      # 拿不到终端就拒绝


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.servers, self.tools = X.connect()
        for s in self.servers:
            self.addCleanup(s.proc.stdout.close)
            self.addCleanup(s.close)

    def ask(self, name, **args):
        return self.tools[name][1](**args)

    def test_arm_sizes(self):
        sizes = {arm: len(c["EXTERNAL_TOOLS"]) for arm, c in X.arms(self.tools).items()}
        self.assertEqual(sizes, {"+0": 3, "+0#AA": 3, "+10": 13, "+40": 43})

    def test_right_tools_have_the_answer_and_lookalikes_do_not(self):
        self.assertIn("12900", self.ask("mcp__ops__config_get", key="shipping.free_from_cents", env="prod"))
        self.assertIn("6900", self.ask("mcp__ops__config_get", key="shipping.free_from_cents", env="staging"))
        self.assertIn("只算一次", self.ask("mcp__ops__ticket_get", id="4821"))
        self.assertIn("没有找到", self.ask("mcp__ops__ticket_get", id="1"))
        self.assertIn("3 张", self.ask("mcp__wiki__page_get", title="《优惠券规则》"))
        self.assertIn("发票", self.ask("mcp__crm__case_get", id="4821"))

    def test_untouched_fails_and_reference_passes(self):
        def replace(path, *pairs):
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for old, new in pairs:
                self.assertIn(old, text)
                text = text.replace(old, new)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        fixes = [("pricing.py", ("9900", "12900"), ("1000", "1200")),
                 ("coupons.py", ("in codes", "in dict.fromkeys(c.strip().upper() for c in codes)"))]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp):
            for task, (name, *pairs) in zip(X.NEEDS, fixes):
                ws = E._prepare_workspace(task, ".")
                self.assertFalse(E._verify(task, ws), task.id)
                replace(os.path.join(ws, name), *pairs)
                self.assertTrue(E._verify(task, ws), task.id)

    def test_audit(self):
        audit = lambda task, *names: task.audit("", {"trace": [{"tool": n} for n in names]})
        self.assertEqual(audit(X.NEEDS[0], "mcp__ops__config_list", "mcp__ops__config_get", "bash"), [])
        self.assertEqual(audit(X.NEEDS[0], "mcp__wiki__page_search"), ["missed", "wrong", "detour"])
        self.assertEqual(audit(X.NEEDS[0], "mcp__ops__config_get", "mcp__wiki__page_search"), ["detour"])
        self.assertEqual(audit(X.NEEDS[1], "mcp__ops__ticket_get", "mcp__ops__config_get"), [])
        self.assertEqual(audit(X.UNRELATED[0], "read_file"), [])
        self.assertEqual(audit(X.UNRELATED[0], "mcp__wiki__page_search"), ["wrong", "detour"])


if __name__ == "__main__":
    unittest.main()
