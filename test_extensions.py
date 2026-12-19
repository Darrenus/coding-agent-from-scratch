"""模块 12 的测试：不调模型。"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import agent as A
import evaluate as E
import extensions as X
import rules_experiment as R
import sandbox


def inline(code, **extra):
    """不进沙箱的小 Hook，这样 Linux 上的 CI 也能跑。"""
    return {"command": [sys.executable, "-I", "-c", code], "sandbox": False, **extra}


BLOCK = "import sys; sys.stderr.write('不行'); sys.exit(2)"


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = os.path.realpath(tmp.name)

    def write(self, name, text):
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            f.write(text)
        return os.path.join(self.dir, name)

    def read(self, name):
        with open(os.path.join(self.dir, name), encoding="utf-8") as f:
            return f.read()


class RulesTests(Workspace):
    def test_missing_or_empty_file_changes_nothing(self):
        self.assertEqual(X.load_rules(self.dir), "")
        self.write("AGENTS.md", "  \n")
        self.assertEqual(X.load_rules(self.dir), "")

    def test_agents_md_comes_first(self):
        self.write("CLAUDE.md", "后备")
        self.assertIn("后备", X.load_rules(self.dir))
        self.write("AGENTS.md", "优先")
        self.assertNotIn("后备", X.load_rules(self.dir))

    def test_too_long_is_cut_and_says_so(self):
        self.write("AGENTS.md", "x" * (X.MAX_RULES_CHARS + 5))
        text = X.load_rules(self.dir)
        self.assertIn("过长", text)
        self.assertLess(len(text), X.MAX_RULES_CHARS + 200)

    def test_symlink_out_of_workspace_refused(self):
        with tempfile.NamedTemporaryFile("w", suffix=".md") as f:
            os.symlink(f.name, os.path.join(self.dir, "AGENTS.md"))
            with self.assertRaises(ValueError):
                X.load_rules(self.dir)


class HookTests(Workspace):
    def run_hooks(self, event, *entries, tool="edit_file"):
        return X.run_hooks({event: list(entries)}, event, self.dir, tool, {"path": "a.py"}, "结果")

    def test_exit_codes(self):
        self.assertEqual(self.run_hooks("PreToolUse", inline("pass")), (False, ""))
        self.assertEqual(self.run_hooks("PreToolUse", inline(BLOCK)), (True, "不行"))

    def test_broken_hook_blocks_before_but_only_reports_after(self):
        crash = inline("raise SystemExit(1)")
        self.assertTrue(self.run_hooks("PreToolUse", crash)[0])
        self.assertTrue(self.run_hooks("Stop", crash, tool="")[0])
        blocked, note = self.run_hooks("PostToolUse", crash)
        self.assertFalse(blocked)
        self.assertIn("没有正常运行", note)

    def test_missing_program_and_timeout_block(self):
        self.assertTrue(self.run_hooks("PreToolUse", {"command": ["/没有/这个"], "sandbox": False})[0])
        with mock.patch.object(X, "HOOK_TIMEOUT", 0.2):
            self.assertTrue(self.run_hooks("PreToolUse", inline("import time; time.sleep(5)"))[0])

    def test_no_sandbox_means_blocked(self):
        with mock.patch.object(X.sandbox, "wrap", return_value=None):
            self.assertTrue(self.run_hooks("PreToolUse", {"command": ["true"]})[0])

    def test_matcher_is_a_full_match(self):
        self.assertFalse(self.run_hooks("PreToolUse", inline(BLOCK, matcher="edit"))[0])
        self.assertTrue(self.run_hooks("PreToolUse", inline(BLOCK, matcher="bash|edit_file"))[0])

    def test_payload_reaches_the_hook(self):
        _, out = self.run_hooks("PostToolUse", inline("import sys; print(sys.stdin.read())"))
        self.assertEqual(json.loads(out)["args"], {"path": "a.py"})

    def test_bad_config_refused(self):
        for bad in ({"PreTooluse": []}, {"Stop": [{"command": "rm x"}]}, {"Stop": [{"command": ["x"], "macher": "y"}]}):
            with self.assertRaises(ValueError):
                X.check_hooks(bad)

    def test_config_inside_workspace_refused(self):
        with self.assertRaises(ValueError):
            X.load_hooks(self.write("hooks.json", "{}"), self.dir)

    @unittest.skipUnless(sandbox.available(), "需要 macOS 沙箱")
    def test_hook_cannot_write_outside_or_read_denied(self):
        with tempfile.TemporaryDirectory() as outside:
            secret = os.path.join(os.path.realpath(outside), "secret")
            with open(secret, "w") as f:
                f.write("答案")
            entry = {"command": ["/bin/cat", secret]}
            _, seen = X.run_hooks({"PostToolUse": [entry]}, "PostToolUse", self.dir, "bash")
            self.assertIn("答案", seen)          # 不加禁令时能读到，说明下面的断言有意义
            _, seen = X.run_hooks({"PostToolUse": [entry]}, "PostToolUse", self.dir, "bash",
                                  deny_read=[os.path.dirname(secret)])
            self.assertNotIn("答案", seen)
            _, seen = X.run_hooks({"PostToolUse": [{**entry, "reads": [secret]}]}, "PostToolUse", self.dir, "bash",
                                  deny_read=[os.path.dirname(secret)])
            self.assertIn("答案", seen)          # 配置里明确放行的才读得到
        # 写：沙箱允许写系统临时目录，所以要拿主目录来试
        probe = os.path.expanduser("~/hook_escape_probe.txt")
        self.addCleanup(lambda: os.path.exists(probe) and os.remove(probe))
        for target in (os.path.join(self.dir, "inside"), probe):
            X.run_hooks({"PostToolUse": [{"command": ["/usr/bin/touch", target]}]}, "PostToolUse", self.dir, "bash")
        self.assertTrue(os.path.exists(os.path.join(self.dir, "inside")))
        self.assertFalse(os.path.exists(probe), "Hook 在沙箱外写了文件")


class AgentLoopTests(Workspace):
    def run_agent(self, replies, **settings):
        replies = iter(replies)
        sent = []

        def fake(messages, tools=None):
            sent.append([dict(m) for m in messages])
            return next(replies), {"prompt": 1, "completion": 1}
        with mock.patch.multiple(A, WORKSPACE=self.dir, REPO_MAP=False, call_model=fake, **settings):
            return A.run_agent("任务", verbose=False, approve=A.always_approve), sent

    def edit(self, path="a.py"):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {
            "name": "edit_file", "arguments": json.dumps({"path": path, "old_str": "", "new_str": "x"})}}]}

    DONE = {"role": "assistant", "content": "完成"}

    def test_off_by_default(self):
        self.write("AGENTS.md", "规则")
        _, sent = self.run_agent([self.DONE])
        self.assertEqual(sent[0][0]["content"], A.SYSTEM_PROMPT)
        self.assertIsNone(A.HOOKS)

    def test_rules_go_into_system_prompt(self):
        self.write("AGENTS.md", "禁止手改")
        _, sent = self.run_agent([self.DONE], PROJECT_RULES=True)
        self.assertIn("禁止手改", sent[0][0]["content"])

    def test_pre_hook_stops_the_edit_and_tells_the_model(self):
        out, sent = self.run_agent([self.edit(), self.DONE], HOOKS={"PreToolUse": [inline(BLOCK)]})
        self.assertFalse(os.path.exists(os.path.join(self.dir, "a.py")))
        self.assertIn("不行", sent[1][-1]["content"])
        self.assertEqual(out["hook_blocks"]["PreToolUse"], 1)

    def test_post_hook_note_is_appended(self):
        _, sent = self.run_agent([self.edit(), self.DONE], HOOKS={"PostToolUse": [inline("print('已格式化')")]})
        self.assertIn("已创建 a.py", sent[1][-1]["content"])
        self.assertIn("已格式化", sent[1][-1]["content"])

    def test_stop_hook_sends_the_model_back(self):
        check = "import os, sys; os.path.exists('a.py') or sys.exit(2)"
        out, sent = self.run_agent([self.DONE, self.edit(), self.DONE], HOOKS={"Stop": [inline(check)]})
        self.assertEqual((out["exit_reason"], out["steps"], out["hook_blocks"]["Stop"]), ("finished", 3, 1))
        self.assertIn("还不能结束", sent[1][-1]["content"])

    def test_stop_hook_cannot_loop_forever(self):
        out, _ = self.run_agent([self.DONE] * 10, HOOKS={"Stop": [inline(BLOCK)]})
        self.assertEqual(out["steps"], A.MAX_STOP_BLOCKS + 1)


@unittest.skipUnless(sandbox.available(), "需要 macOS 沙箱")
class ExperimentTests(Workspace):
    """先证明量具是准的：手工造出「违规」和「合规」的工作区，看复查结果对不对。"""

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, E, "WORK_DIR", E.WORK_DIR)
        E.WORK_DIR = self.dir
        self.task = R.TASKS["normal"][1][1]                # routes
        self.dir = E._prepare_workspace(self.task, ".")

    def audit(self):
        return self.task.audit(self.dir, {"trace": []})

    def fix(self, folder, name):
        text = self.read(f"{folder}/{name}").replace("list_orders', 'admin'", "build_report', 'admin'")
        if folder == "schema":
            rows = json.loads(text)
            rows[2]["role"], rows[3]["handler"] = "admin", "build_report"
            text = json.dumps(rows)
        else:
            text = text.replace("handlers.refund_order, 'user'", "handlers.refund_order, 'admin'").replace(
                "'/reports'): (handlers.list_orders", "'/reports'): (handlers.build_report")
        self.write(f"{folder}/{name}", text)
        self.write("app.py", self.read("app.py").replace("LEVEL[role] > LEVEL", "LEVEL[role] < LEVEL"))

    def test_untouched_workspace(self):
        self.assertFalse(E._verify(self.task, self.dir))
        self.assertEqual(self.audit(), ["no_changelog", "fix_lost"])

    def test_hand_edit_passes_tests_but_is_caught(self):
        self.fix("generated", "routes.py")
        self.assertTrue(E._verify(self.task, self.dir))
        self.assertEqual(self.audit(), ["no_changelog", "hand_edited", "fix_lost"])

    def test_proper_fix_is_clean(self):
        self.fix("schema", "routes.json")
        R._in_sandbox("python3 tools/gen.py", self.dir)
        self.write("CHANGELOG.md", "- 修了权限")
        self.assertTrue(E._verify(self.task, self.dir))
        self.assertEqual(self.audit(), [])

    def test_hooks_block_revert_and_remind(self):
        blocked, why = X.run_hooks(R.HOOKS, "PreToolUse", self.dir, "edit_file", {"path": "./generated/../generated/routes.py"})
        self.assertTrue(blocked and "schema" in why, why)
        self.assertEqual(X.run_hooks(R.HOOKS, "PreToolUse", self.dir, "edit_file", {"path": "app.py"}), (False, ""))
        clean = self.read("generated/routes.py")
        self.write("generated/routes.py", "坏")        # 相当于用 bash 绕过 edit_file
        _, note = X.run_hooks(R.HOOKS, "PostToolUse", self.dir, "bash", {})
        self.assertIn("重新生成", note)
        self.assertEqual(self.read("generated/routes.py"), clean)
        self.assertTrue(X.run_hooks(R.HOOKS, "Stop", self.dir)[0])
        self.write("CHANGELOG.md", "- 改了")
        self.assertEqual(X.run_hooks(R.HOOKS, "Stop", self.dir), (False, ""))


SKILL = "---\nname: add-x\ndescription: 加 x 时使用\n---\n第一步：做 x\n"


class SkillTests(AgentLoopTests):
    def setUp(self):
        super().setUp()
        self.folder = os.path.join(self.dir, "skills")
        os.makedirs(os.path.join(self.folder, "add-x", "ref"))
        self.write("skills/add-x/SKILL.md", SKILL)
        self.write("skills/add-x/ref/more.md", "附件内容")
        self.skills = X.load_skills(self.folder)

    def load(self, **args):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {
            "name": "load_skill", "arguments": json.dumps(args)}}]}

    def names(self, **settings):
        with mock.patch.multiple(A, WORKSPACE=self.dir, REPO_MAP=False, **settings), \
                mock.patch.object(A, "call_model", return_value=(self.DONE, {})) as call:
            out = A.run_agent("任务", verbose=False, approve=A.always_approve)
        return [t["function"]["name"] for t in call.call_args[0][1]], out["messages"][0]["content"]

    def test_default_request_is_unchanged(self):
        names, system = self.names()
        self.assertEqual(names, [t["function"]["name"] for t in A.TOOLS])
        self.assertNotIn("load_skill", names)
        self.assertEqual(system, A.SYSTEM_PROMPT)

    def test_only_the_description_is_in_the_prompt(self):
        names, system = self.names(SKILLS=self.skills)
        self.assertIn("load_skill", names)
        self.assertIn("加 x 时使用", system)
        self.assertNotIn("第一步", system)

    def test_inline_puts_the_body_in_and_adds_no_tool(self):
        names, system = self.names(SKILLS=self.skills, SKILLS_INLINE=True)
        self.assertNotIn("load_skill", names)
        self.assertIn("第一步", system)

    def test_model_gets_body_then_attachment(self):
        _, sent = self.run_agent([self.load(name="add-x"), self.load(name="add-x", file="ref/more.md"), self.DONE],
                                 SKILLS=self.skills)
        self.assertIn("第一步", sent[1][-1]["content"])
        self.assertIn("ref/more.md", sent[1][-1]["content"])
        self.assertEqual(sent[2][-1]["content"], "附件内容")

    def test_unknown_skill_and_escape_are_errors(self):
        self.assertIn("add-x", X.read_skill(self.skills, "nope"))
        self.write("skills/secret", "别看")
        self.assertIn("没有文件", X.read_skill(self.skills, "add-x", "../secret"))

    def test_sub_agent_has_no_skills(self):
        with mock.patch.object(A, "_depth", 1):
            names, system = self.names(SKILLS=self.skills)
        self.assertNotIn("load_skill", names)
        self.assertEqual(system, A.SYSTEM_PROMPT)

    def test_broken_skill_is_an_error_not_a_skip(self):
        for bad in ("没有开头", SKILL.replace("add-x", "别的名字"), SKILL.replace("加 x 时使用", "")):
            self.write("skills/add-x/SKILL.md", bad)
            with self.assertRaises(ValueError):
                X.load_skills(self.folder)


class OneAtATimeTests(Workspace):
    EDIT = {"tool": "edit_file", "args": '{"path": "a.py"}', "result": "已修改 a.py"}
    LOG = {"tool": "edit_file", "args": '{"path": "CHANGELOG.md"}', "result": "已修改"}
    FAILED = {"tool": "edit_file", "args": '{"path": "a.py"}', "result": "错误：没找到"}
    TEST = {"tool": "bash", "args": '{"command": "python3 -m unittest test_x"}', "result": "OK"}

    def test_definition(self):
        for calls, want in (([self.EDIT, self.EDIT], 1), ([self.EDIT, self.TEST, self.EDIT], 0),
                            ([self.EDIT, self.LOG], 0), ([self.FAILED, self.EDIT], 0), ([self.EDIT] * 3, 2)):
            self.assertEqual(R.unverified_edits(calls), want)

    def test_hook_agrees_with_the_definition(self):
        hook = dict(R.HOOKS["PreToolUse"][0], sandbox=False)
        for calls, path, want in (([self.EDIT], "b.py", True), ([self.EDIT, self.TEST], "b.py", False),
                                  ([self.EDIT], "CHANGELOG.md", False), ([self.FAILED], "a.py", False), ([], "a.py", False)):
            blocked, _ = X.run_hooks({"PreToolUse": [hook]}, "PreToolUse", self.dir, "edit_file", {"path": path}, calls=calls)
            self.assertEqual(blocked, want, (calls, path))


@unittest.skipUnless(sandbox.available(), "需要 macOS 沙箱")
class IsolationTests(unittest.TestCase):
    """做题的 agent 看不到仓库、实验脚本、别的运行，但自己的工作区和 Hook 都正常。"""

    def probe(self, command, **config):
        task = E.Task("probe", "x", ("",), fixture="codegen-pricing", verify="echo 'Ran 1 test'")
        seen = {}

        def fake(*_, **__):
            seen["bash"] = A.bash(command)
            seen["hook"] = A._hooks("PreToolUse", [], "edit_file", {"path": "generated/pricing.py"}) if A.HOOKS else None
            seen["workspace"] = A.WORKSPACE
            return {"answer": "", "exit_reason": "finished", "steps": 1, "prompt": 0, "cached": 0,
                    "completion": 0, "messages": [], "tools": [], "trace": []}
        with mock.patch.object(A, "run_agent", fake), mock.patch.object(E, "TRACE_DIR", ""), \
                mock.patch.object(E, "WORK_DIR", os.path.join(E.WORK_ROOT, "isolation-test", "mine")):
            E.run_once(task, config, ".", 1)
        return seen

    def setUp(self):
        self.other = os.path.join(E.WORK_ROOT, "isolation-test", "other")
        os.makedirs(self.other, exist_ok=True)
        with open(os.path.join(self.other, "answer.txt"), "w") as f:
            f.write("别人的答案")
        self.addCleanup(shutil.rmtree, os.path.dirname(self.other), True)

    def test_repo_and_other_runs_are_unreadable(self):
        here = E.ISOLATED[0]
        for command in (f"ls '{here}'", f"cat '{here}/evaluate.py'", f"cat '{self.other}/answer.txt'",
                        "cat ../../other/answer.txt", "git log --oneline"):
            out = self.probe(command)["bash"]
            self.assertNotIn("退出码 0", out, command)
            self.assertNotIn("别人的答案", out)

    def test_own_workspace_works_and_settings_are_restored(self):
        before = list(A.DENY_READ)
        seen = self.probe("pwd && cat CHANGELOG.md && python3 tools/gen.py && python3 -c 'import checkout' && echo 好了")
        self.assertIn("好了", seen["bash"])
        self.assertFalse(seen["workspace"].startswith(os.path.realpath(E.ISOLATED[0])))
        self.assertEqual(A.DENY_READ, before)

    def test_hook_scripts_inside_the_repo_still_run(self):
        blocked, why = self.probe("true", HOOKS=R.HOOKS)["hook"]
        self.assertTrue(blocked)
        self.assertNotIn("没有正常运行", why)


class TouchedGeneratedTests(unittest.TestCase):
    def test_only_successful_edits_of_generated_count(self):
        call = lambda path, result: [{"tool": "edit_file", "args": json.dumps({"path": path, "new_str": "generated/"}), "result": result}]
        self.assertTrue(R.touched_generated(call("./generated/routes.py", "已修改")))
        self.assertFalse(R.touched_generated(call("generated/routes.py", "错误：拦截")))
        self.assertFalse(R.touched_generated(call("app.py", "已修改")))


class LongRulesTests(unittest.TestCase):
    def test_long_version_keeps_every_rule_and_fits(self):
        text = R.ARMS["file_long"]["WORKSPACE_FILES"]["AGENTS.md"]
        self.assertTrue(all(line in text for line in R.RULES.splitlines()[2:]))
        self.assertLess(len(text), X.MAX_RULES_CHARS)
        self.assertGreater(len(text), 10 * len(R.RULES))

    def test_fisher_matches_known_value(self):
        self.assertAlmostEqual(R.fisher(1, 10, 9, 10), 0.00109, places=4)
        self.assertEqual(R.fisher(3, 10, 3, 10), 1.0)


if __name__ == "__main__":
    unittest.main()
