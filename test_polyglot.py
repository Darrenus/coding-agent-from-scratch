"""Aider Polyglot 接入的测试：不调模型、不花钱。评测集不在本机时整组跳过。

重点是防作弊：参考答案和测试绝不能出现在 agent 摸得到的地方，
agent 在工作区里伪造测试文件也骗不过复验。
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import agent as A
import evaluate as E
import polyglot as P

HAVE = os.path.isdir(P.ROOT)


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
                mock.patch.object(A, "run_agent", side_effect=fake_agent):
            row = E.run_once(task, {}, ".", 15)
        self.assertTrue(row["correct"])
        self.assertIn(P.ROOT, seen["deny"])                       # bash 读不到参考答案
        self.assertIn("没有通过", seen["first_run"])               # run_tests 走的是 Polyglot 跑法
        self.assertIsNone(A.TEST_RUNNER)                          # 跑完还原
        self.assertEqual(A.DENY_READ, [])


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
