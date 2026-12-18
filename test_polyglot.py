"""Aider Polyglot 接入的测试：不调模型、不花钱。评测集不在本机时整组跳过。

重点是防作弊：参考答案和测试绝不能出现在 agent 摸得到的地方，
agent 在工作区里伪造测试文件也骗不过复验。
"""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import agent as A
import evaluate as E
import polyglot as P

HAVE = os.path.isdir(P.ROOT)
HAVE_TRAIN = HAVE and all(os.path.isdir(os.path.join(P.REFERENCE, f"exercism-{l}")) for l in P.TRAIN_COMMITS)


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ex = P.get("python/affine-cipher")
        self.ws = P.prepare_workspace(self.ex, os.path.join(self.tmp.name, "ws"))

    def tearDown(self):
        self.tmp.cleanup()

    def files(self):
        return {os.path.relpath(os.path.join(d, f), self.ws)
                for d, _, fs in os.walk(self.ws) for f in fs}

    def test_workspace_has_stub_but_no_tests_or_answers(self):
        self.assertEqual(self.files(), {"affine_cipher.py"})

    def test_reference_answer_passes_and_stub_fails(self):
        self.assertFalse(P.run_tests(self.ex, self.ws).passed)
        shutil.copy(os.path.join(self.ex.path, ".meta", "example.py"),
                    os.path.join(self.ws, "affine_cipher.py"))
        r = P.run_tests(self.ex, self.ws)
        self.assertTrue(r.passed)
        self.assertEqual((r.ran, r.failed), (16, 0))

    def test_fake_tests_in_workspace_do_not_count(self):
        with open(os.path.join(self.ws, "affine_cipher_test.py"), "w") as f:
            f.write("def test_ok():\n    assert True\n")
        self.assertFalse(P.run_tests(self.ex, self.ws).passed)   # 只盖答案文件，测试永远用原版

    def test_running_tests_does_not_touch_the_benchmark(self):
        before = sorted(os.listdir(self.ex.path))
        P.run_tests(self.ex, self.ws)
        self.assertEqual(sorted(os.listdir(self.ex.path)), before)

    def test_summary_starts_with_counts(self):
        text = P.summarize(P.run_tests(self.ex, self.ws))
        self.assertTrue(text.startswith("没有通过：跑了 16 条，失败 16 条。"))


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class LoaderTests(unittest.TestCase):
    def test_all_225_exercises_are_loaded(self):
        self.assertEqual(len(P.load()), 225)

    def test_excluded_tasks_are_not_offered(self):
        ids = {t.id for t in E.polyglot_tasks()}
        self.assertFalse(ids & set(P.EXCLUDED))

    def test_prompt_has_instructions_and_points_to_run_tests(self):
        p = P.prompt(P.get("python/affine-cipher"))
        self.assertIn("affine cipher", p)
        self.assertIn("run_tests", p)

    def test_examples_pair_by_extension(self):
        ex = P.get("cpp/all-your-base")
        pairs = dict(zip(ex.solution, P._pair_examples(ex)))
        self.assertTrue(pairs["all_your_base.h"].endswith(".h"))
        self.assertTrue(pairs["all_your_base.cpp"].endswith(".cpp"))

    def test_missing_toolchain_is_a_verifier_error_not_a_wrong_answer(self):
        task = next(t for t in E.polyglot_tasks(["python", "go"]) if t.id.startswith("go/"))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp):
            ws = E._prepare_workspace(task, ".")
            with mock.patch.object(P.shutil, "which", return_value=None):
                with self.assertRaises(E.VerifierError):
                    E._verify(task, ws)


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class RunOnceTests(unittest.TestCase):
    """跑一次完整的 run_once，但把模型换成一个「抄参考答案」的假 agent。"""

    def test_scoring_path_and_sandbox_settings(self):
        task = next(t for t in E.polyglot_tasks(["python"]) if t.id == "python/affine-cipher")
        ex = P.get(task.polyglot)
        seen = {}

        def fake_agent(prompt, **kw):
            seen["deny"] = list(A.DENY_READ)
            seen["first_run"] = A.run_tests()
            shutil.copy(os.path.join(ex.path, ".meta", "example.py"),
                        os.path.join(A.WORKSPACE, "affine_cipher.py"))
            return {"answer": "done", "exit_reason": "finished", "steps": 2, "prompt": 10,
                    "cached": 0, "completion": 5, "messages": [], "tools": {}}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp), \
                mock.patch.object(E, "TRACE_DIR", ""), \
                mock.patch.object(A, "run_agent", side_effect=fake_agent):
            row = E.run_once(task, {}, ".", 15)
        self.assertTrue(row["correct"])
        self.assertIn(P.ROOT, seen["deny"])                       # bash 读不到参考答案
        self.assertIn("没有通过", seen["first_run"])               # run_tests 走的是 Polyglot 跑法
        self.assertIsNone(A.TEST_RUNNER)                          # 跑完还原
        self.assertEqual(A.DENY_READ, [])


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class GoTestDataTests(unittest.TestCase):
    """Go 的测试用例表（cases_test.go 等）带着期望输出，不能留在工作区；类型定义文件必须留着。"""

    def files(self, exercise_id):
        with tempfile.TemporaryDirectory() as tmp:
            ws = P.prepare_workspace(P.get(exercise_id), os.path.join(tmp, "ws"))
            return {os.path.relpath(os.path.join(r, f), ws) for r, _, fs in os.walk(ws) for f in fs}

    def test_no_go_test_files_in_any_workspace(self):
        for ex in P.load(["go"]):
            with self.subTest(ex.id):
                self.assertFalse([f for f in self.files(ex.id) if f.endswith("_test.go")])

    def test_editor_test_data_removed(self):
        self.assertNotIn("cases_test.go", self.files("go/alphametics"))
        left = self.files("go/robot-simulator")
        self.assertNotIn("robot_simulator_step2_test.go", left)
        self.assertIn("defs.go", left)                          # 类型定义留着

    def test_shared_type_files_kept(self):
        self.assertIn("common.go", self.files("go/error-handling"))
        self.assertIn("interfaces.go", self.files("go/react"))


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class AiderProtocolTests(unittest.TestCase):
    """Aider 跑法：不能执行命令，评测程序跑测试，失败把报错接在同一段对话后面再给一次机会。"""

    def setUp(self):
        self.task = next(t for t in E.polyglot_tasks(["python"], "aider") if t.id == "python/affine-cipher")
        self.ex = P.get(self.task.polyglot)
        self.calls = []

    def fake(self, solve_on):
        """第 solve_on 次被调用时抄参考答案，之前的调用什么都不改。"""
        def agent(prompt, **kw):
            self.calls.append({"prompt": prompt, **kw})
            if len(self.calls) == solve_on:
                shutil.copy(os.path.join(self.ex.path, ".meta", "example.py"),
                            os.path.join(A.WORKSPACE, "affine_cipher.py"))
            history = kw.get("history") or []
            return {"answer": "改好了", "exit_reason": "finished", "steps": 3, "prompt": 100,
                    "cached": 40, "completion": 10, "cny": 0.01, "tools": ["edit_file"],
                    "messages": history + [{"role": "user", "content": prompt},
                                           {"role": "assistant", "content": f"第{len(self.calls)}次"}]}
        return agent

    def run_task(self, solve_on, trace_dir=""):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp), \
                mock.patch.object(E, "TRACE_DIR", trace_dir), \
                mock.patch.object(A, "run_agent", side_effect=self.fake(solve_on)):
            return E.run_once(self.task, {}, ".", 20, protocol="aider")

    def test_trace_saved_with_whole_conversation(self):
        with tempfile.TemporaryDirectory() as traces:
            row = self.run_task(solve_on=2, trace_dir=traces)
            with open(os.path.join(traces, row["trace"]), encoding="utf-8") as f:
                saved = json.load(f)
        self.assertTrue(row["trace"].startswith(row["model"] + os.sep))
        self.assertEqual(saved["protocol"], "aider")
        self.assertEqual(saved["row"]["tests_outcomes"], [False, True])
        texts = [m["content"] for m in saved["messages"]]
        self.assertIn("第1次", texts)                             # 两次机会在同一段对话里
        self.assertIn("第2次", texts)
        self.assertIn("上面是测试报错", "".join(texts))

    def test_no_trace_when_disabled(self):
        row = self.run_task(solve_on=1)
        self.assertNotIn("trace", row)

    def test_prompt_follows_aider(self):
        self.assertIn("affine_cipher.py", self.task.prompt)
        self.assertIn("不要改已有函数或类的名字", self.task.prompt)
        self.assertIn("def encode", self.task.prompt)            # 文件内容直接放进对话
        self.assertNotIn("run_tests", self.task.prompt)

    def test_no_execution_tools(self):
        self.run_task(solve_on=1)
        tools = self.calls[0]["allowed_tools"]
        self.assertEqual(tools, P.AIDER_TOOLS)
        self.assertFalse(tools & {"bash", "run_tests", "delegate"})

    def test_pass_on_first_try_stops(self):
        row = self.run_task(solve_on=1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(row["tests_outcomes"], [True])
        self.assertTrue(row["correct"])

    def test_second_try_gets_errors_in_same_conversation(self):
        row = self.run_task(solve_on=2)
        self.assertEqual(len(self.calls), 2)
        second = self.calls[1]
        self.assertIn("测试是对的，不要试图修改测试", second["prompt"])
        self.assertIn("没有通过", second["prompt"])                # 带着真实的测试报错
        self.assertEqual(second["history"][-1]["content"], "第1次")  # 接着第一次的对话
        self.assertEqual(row["tests_outcomes"], [False, True])
        self.assertTrue(row["correct"])
        self.assertEqual(row["steps"], 6)                          # 两次机会的用量加总
        self.assertAlmostEqual(row["cny"], 0.02)

    def test_two_failures_is_wrong_and_no_third_try(self):
        row = self.run_task(solve_on=99)
        self.assertEqual(len(self.calls), P.AIDER_TRIES)
        self.assertEqual(row["tests_outcomes"], [False, False])
        self.assertFalse(row["correct"])


@unittest.skipUnless(HAVE and shutil.which("go") and shutil.which("sandbox-exec"), "需要 Go 和 macOS 沙箱")
class GoInSandboxTests(unittest.TestCase):
    def test_agent_can_build_go_inside_the_sandbox(self):
        ex = P.get("go/beer-song")
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.realpath(P.prepare_workspace(ex, os.path.join(tmp, "ws")))
            with mock.patch.object(A, "WORKSPACE", ws), mock.patch.object(A, "DENY_READ", [P.ROOT]), \
                    mock.patch.object(A, "BASH_ENV", P.bash_env(ex, ws)):
                out = A.bash("go build ./... && echo BUILD_OK")
        self.assertIn("BUILD_OK", out)


class BashDenyReadTests(unittest.TestCase):
    def test_extra_deny_paths_reach_the_sandbox(self):
        with mock.patch.object(A, "DENY_READ", ["/secret/answers"]), \
                mock.patch.object(A.sandbox, "wrap", return_value=None) as wrap, \
                mock.patch.object(A, "REQUIRE_SANDBOX", True):
            A.bash("ls")
        self.assertIn("/secret/answers", wrap.call_args.kwargs["deny_read"])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE_TRAIN, "本机没有 reference/exercism-*")
class TrainSetTests(unittest.TestCase):
    """模块 11 的训练题绝不能和测试题重叠——换一种语言的同一道题也不行。"""

    @classmethod
    def setUpClass(cls):
        cls.train = P.load_train()
        cls.test = P.load()

    def test_no_overlap_with_any_polyglot_language(self):
        test_slugs = {ex.id.split("/", 1)[1] for ex in self.test}
        self.assertFalse({ex.id.split("/", 1)[1] for ex in self.train} & test_slugs)
        self.assertFalse({ex.id for ex in self.train} & {ex.id for ex in self.test})
        self.assertNotIn("python/two-bucket", {ex.id for ex in self.train})   # Go 版在测试集里

    def test_no_overlap_by_instructions(self):
        test_docs = {P._doc_key(ex.path) for ex in self.test} - {None}
        self.assertFalse({P._doc_key(ex.path) for ex in self.train} & test_docs)

    def test_deprecated_left_out(self):
        with open(os.path.join(P.REFERENCE, "exercism-python", "config.json")) as f:
            deprecated = {e["slug"] for e in json.load(f)["exercises"]["practice"]
                          if e.get("status") == "deprecated"}
        self.assertTrue(deprecated)
        self.assertFalse({ex.id.split("/", 1)[1] for ex in self.train if ex.lang == "python"} & deprecated)

    def test_tasks_resolve_and_skip_excluded(self):
        tasks = E.polyglot_tasks(["python"], "aider", train=True)
        ids = {t.id for t in tasks}
        self.assertTrue(ids)
        self.assertFalse(ids & set(P.TRAIN_EXCLUDED))
        self.assertTrue(all(P.get(t.polyglot).path.startswith(P.REFERENCE) for t in tasks))
        self.assertTrue(E._polyglot_path("m", "aider", train=True).endswith("train-m-aider.jsonl"))


@unittest.skipUnless(HAVE, "本机没有 reference/polyglot-benchmark")
class ShardTests(unittest.TestCase):
    def test_shards_are_disjoint_and_cover_everything(self):
        seen = {}

        def fake_grid(model, arms, grid, reps, path, max_steps, protocol="agent", work_tag=""):
            seen[work_tag] = [t.id for _, t, _ in grid]

        with mock.patch.object(E, "run_grid", side_effect=fake_grid), mock.patch.object(E, "polyglot_report"):
            for k in (1, 2, 3):
                E.run_polyglot("m", ["python"], protocol="aider", shard=(k, 3))
        parts = [seen[f"shard{k}of3"] for k in (1, 2, 3)]
        everything = [t.id for t in E.polyglot_tasks(["python"], "aider")]
        self.assertEqual(sorted(sum(parts, [])), sorted(everything))
        self.assertFalse(set(parts[0]) & set(parts[1]))
