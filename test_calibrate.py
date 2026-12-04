"""自校准的测试：不调模型、不花钱。"""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import calibrate as C
import evaluate as E

FIXED_LIBRARY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests_data", "library_fixed.py")


def rows(arm, task, values, correct=True, kind="qa"):
    return [{"arm": arm, "task": task, "total_prompt": v, "correct": correct, "rep": i, "kind": kind}
            for i, v in enumerate(values)]


BASE = rows("default", "q1", [100, 110, 90, 105, 95]) + rows("default", "q2", [1000, 1100, 900, 1050, 950])


def arm_scaled(knob, factor, correct=True):
    return [dict(r, arm=knob, total_prompt=r["total_prompt"] * factor, correct=correct) for r in BASE]


class DecideTests(unittest.TestCase):
    def test_clear_saving_without_accuracy_loss_is_adopted(self):
        d = {x.knob: x for x in C.decide(BASE + arm_scaled("short-desc", 0.5))}
        self.assertTrue(d["short-desc"].adopted)

    def test_saving_that_costs_accuracy_is_rejected(self):
        d = {x.knob: x for x in C.decide(BASE + arm_scaled("short-desc", 0.5, correct=False))}
        self.assertFalse(d["short-desc"].adopted)
        self.assertIn("正确率", d["short-desc"].reason)

    def test_noise_is_not_adopted(self):
        noisy = rows("no-map", "q1", [95, 120, 85, 100, 110]) + rows("no-map", "q2", [980, 1150, 880, 1000, 1020])
        d = {x.knob: x for x in C.decide(BASE + noisy)}
        self.assertFalse(d["no-map"].adopted)

    def test_more_tokens_is_never_adopted(self):
        d = {x.knob: x for x in C.decide(BASE + arm_scaled("no-range", 2.0))}
        self.assertFalse(d["no-range"].adopted)

    def test_missing_arm_is_skipped(self):
        self.assertEqual([x.knob for x in C.decide(BASE + arm_scaled("no-map", 0.5))], ["no-map"])


class ConfigTests(unittest.TestCase):
    def test_nothing_adopted_means_default(self):
        self.assertEqual(C.calibrated_config([]), {})

    def test_adopted_knobs_merge(self):
        self.assertEqual(C.calibrated_config(["short-desc", "no-map"]),
                         {"TOOL_DESC": "short", "REPO_MAP": False})

    def test_probe_subset_drops_aa_and_late_reps(self):
        data = rows("default", "q1", [1] * 5) + rows("default#AA", "q1", [1] * 5)
        sub = C.probe_subset(data, reps=3)
        self.assertEqual(len(sub), 3)
        self.assertTrue(all(r["arm"] == "default" for r in sub))

    def test_validate_skips_when_config_is_default(self):
        with mock.patch.object(E, "run_grid", side_effect=AssertionError("不该跑")):
            self.assertIsNone(C.validate("deepseek-flash", adopted=[]))

    def test_validate_runs_only_requested_kind_with_two_arms(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "RESULTS", tmp), \
                mock.patch.object(E, "run_grid") as grid:
            C.validate("deepseek-flash", reps=2, adopted=["short-desc"], kind="repair")
        model, arms, tasks, reps, path = grid.call_args[0]
        self.assertEqual(arms, {"default": {}, "calibrated": {"TOOL_DESC": "short"}})
        self.assertEqual([t[1].id for t in tasks], ["fix-library"])
        self.assertTrue(path.endswith("heldout-deepseek-flash-short-desc.jsonl"))


class HeldoutTaskTests(unittest.TestCase):
    """留出题的纪律：题目本身先验证是对的，复验器能区分「修好了」和「没修好」。"""

    def test_heldout_never_overlaps_probe_tasks(self):
        probe = {t.id for _, t, _ in E.TASKS10}
        self.assertFalse(probe & {t.id for t in E.HELDOUT_TASKS})

    def test_library_fixture_fails_as_shipped_and_passes_when_fixed(self):
        task = E.HELDOUT_TASKS[1]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(E, "WORK_DIR", tmp):
            ws = E._prepare_workspace(task, ".")
            self.assertIs(E._verify(task, ws), False)
            shutil.copy(FIXED_LIBRARY, os.path.join(ws, "library.py"))
            self.assertIs(E._verify(task, ws), True)

    def test_qa_answer_exists_in_reference_repo(self):
        path = os.path.join(E.MINI_SWE_AGENT, "src", "minisweagent", "environments", "local.py")
        if not os.path.exists(path):
            self.skipTest("参考仓库不在本机")
        with open(path) as f:
            self.assertIn("def _check_finished", f.read())


if __name__ == "__main__":
    unittest.main()
