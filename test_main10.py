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


def fake_row(task, config, root, max_steps, protocol="agent"):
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

        def record(task, config, root, max_steps, protocol="agent"):
            seen[config["PROVIDER"].name] = E.WORK_DIR
            return fake_row(task, config, root, max_steps)

        with mock.patch.object(E, "run_once", side_effect=record):
            E.main10("qwen-flash", reps=1)
            E.main10("deepseek-flash", reps=1)
        self.assertNotEqual(seen["qwen-flash"], seen["deepseek-flash"])
        self.assertTrue(seen["qwen-flash"].endswith(os.path.join("coding-agent-work", "qwen-flash")))

    def test_rows_carry_arm_rep_kind_but_not_the_answer(self):
        with mock.patch.object(E, "run_once", side_effect=fake_row):
            E.main10("qwen-flash", reps=1)
        r = self.rows()[0]
        self.assertTrue({"arm", "rep", "kind", "at"} <= set(r))
        self.assertNotIn("answer", r)

    def test_arm_config_is_passed_with_the_provider(self):
        configs = []

        def record(task, config, root, max_steps, protocol="agent"):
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


def rows_of(task, values, correct=True, **extra):
    return [dict({"task": task, "total_prompt": v, "correct": correct}, **extra) for v in values]


class BootstrapTests(unittest.TestCase):
    """自助法置信区间：不调模型，用造出来的数据验证它会说「有」也会说「没有」。"""

    def test_same_distribution_interval_contains_zero(self):
        a = rows_of("q1", [10, 12, 9, 11, 13]) + rows_of("q2", [100, 120, 90, 110, 130])
        b = rows_of("q1", [11, 9, 13, 10, 12]) + rows_of("q2", [110, 90, 130, 100, 120])
        ci = E.bootstrap_ci(a, b, E.median_ratio)
        self.assertFalse(E.excludes_zero(ci))

    def test_doubling_is_detected(self):
        b = rows_of("q1", [10, 12, 9, 11, 13]) + rows_of("q2", [100, 120, 90, 110, 130])
        a = [dict(r, total_prompt=r["total_prompt"] * 2) for r in b]
        point, lo, hi = E.bootstrap_ci(a, b, E.median_ratio)
        self.assertAlmostEqual(point, 1.0, delta=0.05)
        self.assertGreater(lo, 0)

    def test_one_runaway_run_does_not_create_an_effect(self):
        # GLM 的问题：一次失控长跑会把均值拉高好几倍，但中位数不该动
        b = rows_of("q1", [10, 11, 12, 10, 11])
        a = rows_of("q1", [10, 11, 12, 10, 500])
        self.assertAlmostEqual(E.median_ratio(E._by_task(a), E._by_task(b), "total_prompt"), 0, delta=0.01)

    def test_each_task_weighs_the_same(self):
        # 小题翻倍、大题不变：几何平均是 √2−1，而不是被大题淹没成接近 0
        b = rows_of("small", [1_000] * 5) + rows_of("big", [100_000] * 5)
        a = rows_of("small", [2_000] * 5) + rows_of("big", [100_000] * 5)
        self.assertAlmostEqual(E.median_ratio(E._by_task(a), E._by_task(b), "total_prompt"),
                               2 ** 0.5 - 1, delta=0.01)

    def test_small_costs_are_not_flattened(self):
        # 单次 ¥0.01 级别的花费：加 1 平滑会把 −20% 抹成 0%
        b = [{"task": "q1", "cny": 0.010, "correct": True}] * 5
        a = [{"task": "q1", "cny": 0.008, "correct": True}] * 5
        self.assertAlmostEqual(E.median_ratio(E._by_task(a), E._by_task(b), "cny"), -0.2, delta=0.001)

    def test_zero_counts_still_work(self):
        b = [{"task": "q1", "sub_calls": 0}] * 5
        a = [{"task": "q1", "sub_calls": 1}] * 5
        self.assertAlmostEqual(E.median_ratio(E._by_task(a), E._by_task(b), "sub_calls"), 1.0)

    def test_resampling_keeps_task_mix(self):
        import random
        g = E._by_task(rows_of("q1", [1, 2, 3]) + rows_of("q2", [4, 5]))
        r = E._resample(g, random.Random(1))
        self.assertEqual({t: len(v) for t, v in r.items()}, {"q1": 3, "q2": 2})

    def test_same_seed_same_interval(self):
        a = rows_of("q1", [10, 15, 9, 30, 13])
        b = rows_of("q1", [11, 9, 13, 10, 12])
        self.assertEqual(E.bootstrap_ci(a, b, E.median_ratio), E.bootstrap_ci(a, b, E.median_ratio))

    def test_accuracy_diff(self):
        b = rows_of("q1", [1] * 4, correct=True)
        a = rows_of("q1", [1] * 2, correct=True) + rows_of("q1", [1] * 2, correct=False)
        self.assertAlmostEqual(E.accuracy_diff(E._by_task(a), E._by_task(b)), -0.5)

    def test_flip_needs_both_directions_clear(self):
        cells = {("no-map", "m1"): (0.4, 0.1, 0.8), ("no-map", "m2"): (-0.3, -0.5, -0.1),
                 ("short", "m1"): (0.4, 0.1, 0.8), ("short", "m2"): (-0.3, -0.5, 0.05)}
        self.assertEqual(E.find_flips(cells), [("no-map", ["m1"], ["m2"])])


if __name__ == "__main__":
    unittest.main()
