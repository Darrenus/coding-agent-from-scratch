"""模块 15 的离线测试：用假模型走完整条路径，不调接口、不花钱。"""
import json
import os
import tempfile
import unittest
from unittest import mock

import agent
import load_experiment as le
import providers


def _call(name, args, i):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeModel:
    """按脚本返回消息；每次调用的输入 token 用对话字符数近似，并记下每次收到的工具名。"""

    def __init__(self, script):
        self.script = list(script)
        self.seen_tools = []
        self.n = 0

    def __call__(self, messages, tools=None):
        self.n += 1
        self.seen_tools.append(sorted(t["function"]["name"] for t in (tools or [])))
        size = sum(len(str(m.get("content") or "")) for m in messages)
        msg = self.script.pop(0)(messages, tools) if self.script else {"role": "assistant", "content": "[]"}
        usage = {"prompt": size, "cached": 0, "completion": 10, "cny": 0.0, "retries": 0}
        return msg, usage


def reader(path, i):
    return lambda m, t: {"role": "assistant", "content": None, "tool_calls": [_call("read_file", {"path": path}, i)]}


def delegator(q, i):
    return lambda m, t: {"role": "assistant", "content": None, "tool_calls": [_call("delegate", {"question": q}, i)]}


def answer(items):
    return lambda m, t: {"role": "assistant", "content": "done\n" + json.dumps(items)}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        ws = os.path.join(self.tmp.name, "demo@" + "0" * 12)
        os.makedirs(ws)
        for i in range(6):
            with open(os.path.join(ws, f"m{i}.py"), "w") as f:
                f.write(("x = 1\n" * 200) + f"class C{i}(Base):\n    pass\n")
        self.task = {"id": "demo:subclass:Base", "repo": "demo", "commit": "0" * 40, "n_gt": 2,
                     "question": "list", "gt": ["m0.py::C0", "m1.py::C1"]}
        self.repos = mock.patch.object(le, "REPOS", self.tmp.name)
        self.repos.start()
        self.provider = providers.get(providers.DEFAULT)

    def tearDown(self):
        self.repos.stop()
        self.tmp.cleanup()

    def run_arm(self, arm, script, tau_lo=500, tau_hi=5000):
        fake = FakeModel(script)
        with mock.patch.object(agent, "call_model", fake):
            row, out = le.run_once(self.task, arm, self.provider, tau_lo, tau_hi)
        return row, out, fake


class TestScoring(unittest.TestCase):
    def test_last_json_array_wins(self):
        self.assertEqual(le.parse_answer('see ["a"] then\n["b", "c"]'), ["b", "c"])

    def test_unparseable_is_none(self):
        self.assertIsNone(le.parse_answer("no list here"))

    def test_score_normalizes_and_counts(self):
        task = {"gt": ["pkg/a.py::A", "pkg/b.py::B"]}
        s = le.score(task, 'x\n["./pkg/a.py::A", "`pkg/c.py::C`"]')
        self.assertEqual((s["hits"], s["recall"], s["precision"], s["exact"]), (1, 0.5, 0.5, False))

    def test_no_answer_scores_zero(self):
        s = le.score({"gt": ["a"]}, "")
        self.assertFalse(s["parsed"])
        self.assertEqual(s["recall"], 0.0)


class TestFixedScoring(unittest.TestCase):
    TASK = {"id": "t", "gt": ["src/pkg/a.py::A.run", "src/pkg/a.py::outer.inner", "src/pkg/__init__.py::B"]}

    def fixed(self, *items):
        return le.score(self.TASK, json.dumps(list(items)), fixed=True)

    def test_equivalent_spellings_count_only_when_fixed(self):
        items = ["src/pkg/a.py::pkg.a.A.run", "src/pkg/a.py::outer.<locals>.inner", "src/pkg/__init__.py::pkg.B"]
        self.assertEqual(le.score(self.TASK, json.dumps(items))["hits"], 0)      # 默认判分不变
        self.assertTrue(self.fixed(*items)["exact"])

    def test_wrong_answers_stay_wrong(self):
        s = self.fixed("src/pkg/b.py::pkg.b.A.run", "src/pkg/a.py::other.A.run", "src/pkg/a.py::pkg.a.Z", "a.py::A.run")
        self.assertEqual((s["hits"], s["n_answer"]), (0, 4))

    def test_two_spellings_of_one_item_count_once(self):
        s = self.fixed("src/pkg/a.py::A.run", "src/pkg/a.py::pkg.a.A.run")
        self.assertEqual((s["hits"], s["n_answer"], s["precision"]), (1, 1, 1.0))

    def test_rows_are_rescored_from_traces(self):
        text = json.dumps(["src/pkg/a.py::pkg.a.A.run"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as f:
                json.dump({"messages": [{"role": "assistant", "content": text}]}, f)
            base = {"task": "t", "arm": "flat", "model": "m", "finished": True, "rep": 0, "at": "now",
                    "trace": path, **le.score(self.TASK, text)}
            rows = [dict(base), dict(base, trace=os.path.join(d, "gone.json")), dict(base, recall=1.0)]
            info = le.add_fixed_scores(rows, {"t": self.TASK})
        self.assertAlmostEqual(rows[0]["recall_fix"], 1 / 3)
        self.assertEqual(rows[0]["recall"], 0.0)
        self.assertEqual((rows[1]["recall_fix"], rows[2]["recall_fix"]), (0.0, 1.0))   # 缺轨迹、对不上：沿用原始分
        self.assertEqual((info["no_trace"], info["mismatch"], info["changed"]), (1, 1, {"flat": 1}))

    def test_saved_file_replaces_missing_traces(self):
        text = json.dumps(["src/pkg/a.py::pkg.a.A.run"])
        with tempfile.TemporaryDirectory() as d, mock.patch.object(le, "RESULTS", d), \
                mock.patch.object(le, "load_tasks", lambda: [self.TASK]), mock.patch.dict(os.environ):
            os.environ.pop("AGENT_TRACE_DIR", None)
            row = {"task": "t", "arm": "flat", "model": "m", "finished": True, "rep": 0, "at": "now", **le.score(self.TASK, text)}
            le._save_trace(row, {"messages": [{"role": "assistant", "content": text}], "trace": []})
            self.assertFalse(os.path.isabs(row["trace"]))
            with open(le._results_path("m"), "w") as f:
                f.write(json.dumps(row) + "\n")
            with mock.patch("builtins.print"):
                le.save_fixed("m")
            os.remove(os.path.join(d, "traces", row["trace"]))
            rows = [dict(row), dict(row, at="later")]            # 第二行是重跑的，小文件里没有
            info = le.add_fixed_scores(rows, {"t": self.TASK})
        self.assertAlmostEqual(rows[0]["recall_fix"], 1 / 3)
        self.assertEqual(rows[1]["recall_fix"], 0.0)
        self.assertEqual((info["from_file"], info["no_trace"], info["kinds"]), (1, 1, {"模块前缀": 1}))


class TestCompact(unittest.TestCase):
    def test_keeps_recent_and_is_idempotent(self):
        msgs = [{"role": "system", "content": "s"}] + [{"role": "tool", "content": "x" * 50, "tool_call_id": str(i)} for i in range(6)]
        self.assertEqual(le.compact(msgs, 2), 4)
        self.assertEqual(le.compact(msgs, 2), 0)
        self.assertTrue(msgs[1]["content"].startswith("[已省略"))
        self.assertEqual(msgs[-1]["content"], "x" * 50)


class TestArms(Base):
    def test_flat_never_sees_delegate(self):
        row, _, fake = self.run_arm("flat", [reader("m0.py", 1), answer(["m0.py::C0", "m1.py::C1"])])
        self.assertTrue(all("delegate" not in t for t in fake.seen_tools))
        self.assertEqual(row["recall"], 1.0)
        self.assertTrue(row["exact"])

    def test_opening_forces_delegate_only_on_step_one(self):
        script = [delegator("find subclasses", 1), answer(["m0.py::C0"]),     # 子 agent 两步
                  reader("m1.py", 2), answer(["m0.py::C0", "m1.py::C1"])]
        row, _, fake = self.run_arm("opening", script)
        self.assertEqual(fake.seen_tools[0], ["delegate"])
        self.assertIn("read_file", fake.seen_tools[2])
        self.assertEqual(row["sub_calls"], 1)
        self.assertEqual(row["voluntary_delegations"], 0)

    def test_load_trigger_restricts_after_threshold(self):
        script = [reader("m0.py", 1), reader("m1.py", 2), delegator("rest", 3), answer(["m2.py::C2"]),
                  answer(["m0.py::C0", "m1.py::C1"])]
        row, out, fake = self.run_arm("load-lo", script, tau_lo=500)
        self.assertIsNotNone(row["fired_step"])
        fired = row["fired_step"]
        self.assertEqual(fake.seen_tools[fired - 1], ["delegate"])
        self.assertTrue(any("主上下文已超过" in str(m.get("content")) for m in out["messages"]))

    def test_read_attempt_after_trigger_is_refused(self):
        script = [reader("m0.py", 1), reader("m1.py", 2), reader("m2.py", 3), answer([])]
        row, out, _ = self.run_arm("load-lo", script, tau_lo=500)
        refused = [m for m in out["messages"] if m.get("role") == "tool" and "这一步不能调用" in m["content"]]
        self.assertTrue(refused)

    def test_compact_shrinks_old_outputs(self):
        script = [reader(f"m{i}.py", i) for i in range(6)] + [answer(["m0.py::C0"])]
        row, out, fake = self.run_arm("compact-lo", script, tau_lo=500)
        self.assertGreater(row["compacted"], 0)
        self.assertTrue(all("delegate" not in t for t in fake.seen_tools))

    def test_globals_are_restored(self):
        before = (agent.SYSTEM_PROMPT, agent.MAIN_TOOLS, agent.CONTEXT_POLICY, agent.WORKSPACE)
        self.run_arm("compact-lo", [answer([])])
        self.assertEqual(before, (agent.SYSTEM_PROMPT, agent.MAIN_TOOLS, agent.CONTEXT_POLICY, agent.WORKSPACE))


class TestBench(unittest.TestCase):
    def test_tasks_are_well_formed(self):
        for name in ("tasks_main.jsonl", "tasks_pilot.jsonl"):
            tasks = le.load_tasks(name)
            self.assertTrue(tasks)
            for t in tasks:
                self.assertEqual(len(t["gt"]), t["n_gt"])
                self.assertEqual(len(t["commit"]), 40)
        main_ids = {t["id"] for t in le.load_tasks()}
        self.assertFalse(main_ids & {t["id"] for t in le.load_tasks("tasks_pilot.jsonl")})


if __name__ == "__main__":
    unittest.main()
