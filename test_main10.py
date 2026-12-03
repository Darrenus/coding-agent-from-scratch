"""模块 10 主实验跑批器的测试：不调模型、不花钱。

跑批器要连续跑好几个小时、四个进程并行，最怕的是三件事：
中断后重跑已经花过钱的格子、进程之间互相覆盖工作区、出错时悄悄把格子判成「答错」。
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import agent as A
import evaluate as E
import providers as P


def fake_row(task, config, root, max_steps):
    return {"task": task.id, "model": config["PROVIDER"].name, "correct": True, "finished": 1,
            "steps": 3, "prompt": 100, "cached": 0, "completion": 10, "cny": 0.001,
            "sub_calls": 0, "answer": "很长的答案"}


class Main10Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            mock.patch.object(E, "RESULTS", self.tmp.name),
            mock.patch.object(E, "WORK_DIR", E.WORK_DIR),       # main10 会改它，测完还原
            mock.patch.object(A, "LEDGER_PATH", os.path.join(self.tmp.name, "_ledger.jsonl")),
            mock.patch.object(A, "_spent", None),
            mock.patch.object(P, "is_deepseek_peak", return_value=False),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def rows(self, model="qwen-flash"):
        return E._load_jsonl(E._main10_path(model))

    def test_runs_every_cell_once(self):
        with mock.patch.object(E, "run_once", side_effect=fake_row) as run:
            E.main10("qwen-flash", reps=1)
        self.assertEqual(run.call_count, 6 * 6)              # 6 组配置 × 6 道题
        cells = {(r["arm"], r["task"]) for r in self.rows()}
        self.assertEqual(len(cells), 36)
        self.assertIn(("default#AA", "fix-shop-hidden"), cells)

    def test_restart_skips_finished_cells(self):
        with mock.patch.object(E, "run_once", side_effect=fake_row):
            E.main10("qwen-flash", reps=1)
        with mock.patch.object(E, "run_once", side_effect=fake_row) as run:
            E.main10("qwen-flash", reps=1)
        run.assert_not_called()                               # 已经花过钱的格子不重跑
        self.assertEqual(len(self.rows()), 36)

    def test_failed_cell_is_left_empty_and_filled_on_restart(self):
        calls = {"n": 0}

        def flaky(*args):
            calls["n"] += 1
            if calls["n"] == 3:
                raise ConnectionError("网络断了")
            return fake_row(*args)

        with mock.patch.object(E, "run_once", side_effect=flaky):
            E.main10("qwen-flash", reps=1)
        self.assertEqual(len(self.rows()), 35)               # 出错的那格不能记成「答错」
        with mock.patch.object(E, "run_once", side_effect=fake_row) as run:
            E.main10("qwen-flash", reps=1)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(len(self.rows()), 36)

    def test_stops_after_repeated_errors(self):
        with mock.patch.object(E, "run_once", side_effect=ConnectionError("挂了")):
            with self.assertRaises(RuntimeError):
                E.main10("qwen-flash", reps=1)
        self.assertEqual(self.rows(), [])

    def test_verifier_failure_stops_everything(self):
        with mock.patch.object(E, "run_once", side_effect=E.VerifierError("找不到测试")):
            with self.assertRaises(E.VerifierError):
                E.main10("qwen-flash", reps=1)

    def test_each_model_gets_its_own_workspace(self):
        seen = {}

        def record(task, config, root, max_steps):
            seen[config["PROVIDER"].name] = E.WORK_DIR
            return fake_row(task, config, root, max_steps)

        with mock.patch.object(E, "run_once", side_effect=record):
            E.main10("qwen-flash", reps=1)
            E.main10("deepseek-flash", reps=1)
        self.assertNotEqual(seen["qwen-flash"], seen["deepseek-flash"])
        self.assertTrue(seen["qwen-flash"].endswith(os.path.join("_work", "qwen-flash")))

    def test_rows_carry_arm_rep_kind_but_not_the_answer(self):
        with mock.patch.object(E, "run_once", side_effect=fake_row):
            E.main10("qwen-flash", reps=1)
        r = self.rows()[0]
        self.assertTrue({"arm", "rep", "kind", "at"} <= set(r))
        self.assertNotIn("answer", r)

    def test_arm_config_is_passed_with_the_provider(self):
        configs = []

        def record(task, config, root, max_steps):
            configs.append(config)
            return fake_row(task, config, root, max_steps)

        with mock.patch.object(E, "run_once", side_effect=record):
            E.main10("qwen-flash", reps=1)
        self.assertIn({"EDIT_STRATEGIES": ("exact",), "PROVIDER": P.get("qwen-flash")}, configs)
        self.assertIn({"TOOL_DESC": "short", "PROVIDER": P.get("qwen-flash")}, configs)


class OffPeakTests(unittest.TestCase):
    def test_deepseek_waits_until_off_peak(self):
        sleeps = []
        with mock.patch.object(P, "is_deepseek_peak", side_effect=[True, True, False]):
            E._wait_off_peak(P.get("deepseek-flash"), sleep=sleeps.append)
        self.assertEqual(len(sleeps), 2)

    def test_qwen_never_waits(self):
        with mock.patch.object(P, "is_deepseek_peak", return_value=True):
            E._wait_off_peak(P.get("qwen-flash"), sleep=lambda s: self.fail("不该等"))


class VerifierTests(unittest.TestCase):
    def test_pristine_fixtures_fail_but_do_not_error(self):
        # 夹具本身有 bug：复验应当「跑成了、没通过」，而不是复验器自己报错
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp):
            for task in E.REPAIR_TASKS:
                self.assertIs(E._verify(task, E._prepare_workspace(task, ".")), False, task.id)

    def test_verifier_that_runs_nothing_raises(self):
        bad = E.Task("bad", "", ("",), fixture="shop", verify="python3 -m unittest discover -s ../nope")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp):
            with self.assertRaises(E.VerifierError):
                E._verify(bad, E._prepare_workspace(bad, "."))


if __name__ == "__main__":
    unittest.main()
