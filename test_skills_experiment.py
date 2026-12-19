"""模块 13 实验的题目本身对不对：原样交卷必须不过，按技能做必须能过。不调模型。"""
import os
import re
import tempfile
import unittest

import evaluate as E
import skills_experiment as K


def edit(path, change):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(change(text))


def solve_migration():
    with open("migrations/0035_add_orders_note.sql", "w") as f:
        f.write("-- owner: orders-team\n-- up\nALTER TABLE orders ADD COLUMN note TEXT;\n-- down\nALTER TABLE orders DROP COLUMN note;\n")
    edit("migrations/index.txt", lambda t: t + "0035_add_orders_note.sql\n")


def solve_error():
    edit("errors.py", lambda t: t.replace(
        '    "43001"', '    "42006": {"name": "ORDER_TOO_MANY", "message": "一次最多买 99 件", "retryable": False},\n    "43001"'))
    edit("orders.py", lambda t: t.replace("    return", '    if quantity > 99:\n        raise ApiError("42006")\n    return'))
    edit("docs/errors.md", lambda t: t + "| 42006 | ORDER_TOO_MANY | 一次最多买 99 件 | 否 |\n")


def solve_release():
    edit("version.txt", lambda t: "1.3.0\n")
    edit("CHANGELOG.md", lambda t: t.replace("## 未发布\n", "## 未发布\n\n## 1.3.0\n"))
    with open("releases/1.3.0.md", "w", encoding="utf-8") as f:
        f.write("# 1.3.0\n\n## 新功能\n\n- 下单可以填备注\n\n## 修复\n\n- 列表翻页重复\n\n## 回滚方法\n\n回滚到 1.2.0\n")


class TaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, E, "WORK_DIR", E.WORK_DIR)
        E.WORK_DIR = tmp.name

    def test_untouched_fails_and_reference_passes(self):
        for task, solve in zip(K.NEEDS, (solve_migration, solve_error, solve_release)):
            with self.subTest(task.id):
                workspace = E._prepare_workspace(task, ".")
                self.assertFalse(E._verify(task, workspace))
                here = os.getcwd()
                os.chdir(workspace)
                try:
                    solve()
                finally:
                    os.chdir(here)
                self.assertTrue(E._verify(task, workspace))

    def test_prompts_do_not_give_away_the_skill(self):
        for task in K.NEEDS + K.UNRELATED:
            self.assertFalse(re.search(r"技能|skill|规范|流程", task.prompt), task.id)
        self.assertEqual(len(K.UNRELATED), 2)

    def test_audit(self):
        def call(name, result="ok"):
            return {"tool": "load_skill", "args": '{"name": "%s"}' % name, "result": result}
        audit = K.NEEDS[0].audit
        self.assertEqual(audit("", {"trace": [call("add-migration")]}), [])
        self.assertEqual(audit("", {"trace": [call("add-migration", "错误：没有")]}), ["missed_skill"])
        self.assertEqual(audit("", {"trace": [call("tune-query")]}), ["missed_skill", "extra_skill"])
        self.assertEqual(K.UNRELATED[0].audit("", {"trace": []}), [])


if __name__ == "__main__":
    unittest.main()
