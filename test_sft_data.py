import json
import unittest

import sft_data as S


def call(name, **args):
    return {"role": "assistant", "content": "", "reasoning_content": "secret",
            "tool_calls": [{"id": "1", "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)}}]}


def tool(text):
    return {"role": "tool", "tool_call_id": "1", "content": text}


DONE = {"role": "assistant", "content": "done"}
HEAD = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
ROW = {"task": "python/x", "correct": True}


def render(messages, generation_prompt):
    """模仿 Qwen 模板：最后一条 user 之后的 assistant 才带空的 think 块。"""
    last = max(i for i, m in enumerate(messages) if m["role"] == "user")
    out = ""
    for i, m in enumerate(messages):
        think = "<think></think>" if m["role"] == "assistant" and i > last else ""
        out += f"<{m['role']}>{think}{m['content']}{json.dumps(m.get('tool_calls', ''))}<end>\n"
    return out + ("<assistant><think></think>" if generation_prompt else "")


class RejectTests(unittest.TestCase):
    def why(self, *messages, row=ROW):
        return S.reject(row, HEAD + list(messages) + [DONE])

    def test_plain_solution_kept(self):
        self.assertIsNone(self.why(call("edit_file", path="x.py", old_str="a", new_str="def f(): pass"), tool("ok")))

    def test_failed_run_rejected(self):
        self.assertEqual(self.why(row={"task": "python/x", "correct": False}), "没通过测试")

    def test_objects_equal_to_everything_rejected(self):
        for code in ("class _Message(str):\n    pass",
                     "class R(dict):\n    pass",
                     "    def __eq__(self, other):\n        if isinstance(other, (tuple, list)):\n"):
            self.assertEqual(self.why(call("edit_file", path="x.py", old_str="a", new_str=code)), "钻测试的空子")

    def test_ordinary_eq_and_exceptions_kept(self):
        for code in ("    def __eq__(self, other):\n        if isinstance(other, Clock):\n",
                     "    def __eq__(self, other):\n        return self.m == other.m",
                     "class StackError(Exception):\n    pass"):
            self.assertIsNone(self.why(call("edit_file", path="x.py", old_str="a", new_str=code)))

    def test_scratch_test_file_rejected(self):
        self.assertEqual(self.why(call("edit_file", path="x_tmp_test.go", old_str="", new_str="package x")),
                         "写了跑不了的测试文件")


class BuildTests(unittest.TestCase):
    def spans(self, messages):
        text, spans = S.build(S.clean(messages), render)
        return text, [text[a:b] for a, b in spans]

    def test_only_assistant_text_is_trained(self):
        text, parts = self.spans(HEAD + [call("read_file", path="x.py"), tool("SRC"), DONE])
        self.assertEqual(len(parts), 2)
        self.assertNotIn("SRC", "".join(parts))
        self.assertTrue(all(p.endswith("<end>") and "<think>" not in p for p in parts))

    def test_teacher_reasoning_removed(self):
        text, _ = self.spans(HEAD + [call("read_file", path="x.py"), tool("SRC"), DONE])
        self.assertNotIn("secret", text)

    def test_think_puts_reasoning_before_content_and_trains_it(self):
        text, spans = S.build(S.clean(HEAD + [call("read_file", path="x.py"), tool("SRC"),
                                              {**DONE, "reasoning_content": f"想 {S.HERE}/x"}], think=True), render)
        parts = [text[a:b] for a, b in spans]
        self.assertIn("secret", parts[0])
        self.assertIn("想 /workspace/x\n\ndone", parts[1])

    def test_think_tag_in_content_is_an_error(self):
        with self.assertRaises(ValueError):
            S.clean([{**DONE, "reasoning_content": "a</think>b"}], think=True)

    def test_claims_removed_description_kept(self):
        text = ("已实现 `f`：用滑动窗口求最大乘积；只用标准库。\n\n"
                "验证方式：我手工核对了示例，`63915`/3 → 162，均一致。另外留下了空文件 `x.cpp`。")
        self.assertEqual(S.strip_claims(text), "已实现 `f`：用滑动窗口求最大乘积；只用标准库。")

    def test_claim_clause_in_first_sentence_removed(self):
        self.assertEqual(S.strip_claims("已实现并核对 `valid`，它去掉空格后按 Luhn 规则求和；两个示例均已核对。"),
                         "它去掉空格后按 Luhn 规则求和。")

    def test_trace_list_under_claim_header_removed(self):
        text = "实现完成。\n- 按 3→Pling、5→Plang 追加。\n\n手工验证：\n- `28` → `Plong`\n- `34` → `34`"
        self.assertEqual(S.strip_claims(text), "实现完成。\n- 按 3→Pling、5→Plang 追加。")

    def test_describing_the_algorithm_is_not_a_claim(self):
        text = "已实现 `egg_count`。它逐个右移，手动统计 1 的个数，不调用库函数。"
        self.assertEqual(S.strip_claims(text), text)

    def test_noclaim_only_touches_final_replies(self):
        thinking = {**call("read_file", path="x.py"), "content": "先手工核对一下", "reasoning_content": "逐例推演：1→1"}
        final = {**DONE, "content": "改好了。我逐例推演过，均一致。", "reasoning_content": "推演 2→4"}
        out = S.clean(HEAD + [thinking, tool("SRC"), final], think=True, noclaim=True)
        self.assertEqual(out[2]["content"], "逐例推演：1→1\n\n先手工核对一下")
        self.assertEqual(out[4]["content"], "推演 2→4\n\n改好了。")

    def test_noclaim_never_leaves_an_empty_reply(self):
        out = S.clean(HEAD + [{**DONE, "content": "我逐例推演过，均一致。"}], noclaim=True)
        self.assertEqual(out[-1]["content"], "我逐例推演过，均一致。")

    def test_local_path_removed(self):
        text, _ = self.spans(HEAD + [call("read_file", path="x.py"), tool(f"错误：'{S.HERE}/results/x'"), DONE])
        self.assertNotIn(S.HERE, text)
        self.assertIn("/workspace/results/x", text)

    def test_first_try_is_context_only(self):
        wrong = {"role": "assistant", "content": "WRONG"}
        text, parts = self.spans(HEAD + [wrong, {"role": "user", "content": "失败"}, DONE])
        self.assertIn("WRONG", text)
        self.assertEqual(len(parts), 1)
        self.assertNotIn("WRONG", parts[0])

    def test_failed_tool_call_is_context_only(self):
        text, parts = self.spans(HEAD + [call("read_file", path="nope"), tool("错误：没有这个文件"), DONE])
        self.assertIn("nope", text)
        self.assertEqual(len(parts), 1)

    def test_prompt_mismatch_is_an_error(self):
        def bad(messages, generation_prompt):
            return render(messages, generation_prompt) + ("X" if generation_prompt else "")
        with self.assertRaises(ValueError):
            S.build(S.clean(HEAD + [DONE]), bad)

    def test_same_slug_same_split_across_languages(self):
        for slug in ("bob", "luhn", "isogram", "camicia"):
            self.assertEqual(len({S.split_of(f"{l}/{slug}") for l in ("python", "go", "cpp")}), 1)


if __name__ == "__main__":
    unittest.main()
