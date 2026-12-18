"""多厂商接入、计费、预算上限和 harness 开关的测试。不联网，不花钱。"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

import agent as A
import editor
import evaluate as E
import providers as P


class FakeResponse:
    def __init__(self, status, text="", body=None):
        self.status_code = status
        self.text = text
        self._body = body

    def json(self):
        return self._body


def ok(usage):
    return FakeResponse(200, body={"choices": [{"message": {"content": "好"}}], "usage": usage})


# qwen-flash 现在被标为「不许付费」，会被拒绝调用。测接口地址、计费这些逻辑时，
# 用一个允许付费的副本，其余字段完全相同。
QW_PAID = P.get("qwen-flash")._replace(free_tokens=None)


class LedgerIsolation(unittest.TestCase):
    """每条测试一个临时账本，绝不碰真实账本。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [
            mock.patch.object(A, "LEDGER_PATH", os.path.join(self.tmp.name, "ledger.jsonl")),
            mock.patch.object(A, "_spent", None),
            mock.patch.object(A, "_keys", {"DEEPSEEK_API_KEY": "k-ds", "DASHSCOPE_API_KEY": "k-qw"}),
            mock.patch.object(A.time, "sleep"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def ledger(self):
        if not os.path.exists(A.LEDGER_PATH):
            return []
        with open(A.LEDGER_PATH) as f:
            return [json.loads(l) for l in f]


class ReadUsageTests(unittest.TestCase):
    def test_deepseek_field(self):
        self.assertEqual(P.read_usage({"prompt_tokens": 100, "completion_tokens": 5,
                                       "prompt_cache_hit_tokens": 80}), (100, 80, 5))

    def test_openai_compatible_field(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": 64}}
        self.assertEqual(P.read_usage(usage), (100, 64, 5))

    def test_top_level_cached_tokens(self):
        self.assertEqual(P.read_usage({"prompt_tokens": 100, "cached_tokens": 10}), (100, 10, 0))

    def test_missing_cache_field_is_none_not_zero(self):
        # 「这家不报告」和「没命中」必须分得开
        self.assertEqual(P.read_usage({"prompt_tokens": 100, "completion_tokens": 5}), (100, None, 5))

    def test_reported_zero_hit_stays_zero(self):
        # 上一条的对照：明确报告了 0，就是 0，不是 None
        usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}
        self.assertEqual(P.read_usage(usage), (100, 0, 0))

    def test_null_details_does_not_crash(self):
        self.assertEqual(P.read_usage({"prompt_tokens": 7, "prompt_tokens_details": None}), (7, None, 0))


class PricingTests(unittest.TestCase):
    WEEKDAY_PEAK = datetime(2026, 11, 26, 2, 0, tzinfo=timezone.utc)      # 周四 UTC 02:00
    WEEKDAY_GAP = datetime(2026, 11, 26, 5, 0, tzinfo=timezone.utc)       # 两段高峰之间
    SATURDAY = datetime(2026, 11, 28, 2, 0, tzinfo=timezone.utc)

    def test_peak_windows(self):
        self.assertTrue(P.is_deepseek_peak(self.WEEKDAY_PEAK))
        self.assertFalse(P.is_deepseek_peak(self.WEEKDAY_GAP))
        self.assertFalse(P.is_deepseek_peak(self.SATURDAY))

    def test_off_peak_is_half(self):
        ds = P.get("deepseek-flash")
        peak = P.cost_cny(ds, 1_000_000, 0, 0, self.WEEKDAY_PEAK)
        off = P.cost_cny(ds, 1_000_000, 0, 0, self.SATURDAY)
        self.assertAlmostEqual(off, peak / 2)
        self.assertAlmostEqual(peak, 0.30 * P.USD_CNY)

    def test_cache_hits_are_cheaper(self):
        qw = P.get("qwen-flash")
        self.assertAlmostEqual(P.cost_cny(qw, 1_000_000, 1_000_000, 0), 0.01 * P.USD_CNY)
        self.assertAlmostEqual(P.cost_cny(qw, 1_000_000, 0, 0), 0.05 * P.USD_CNY)

    def test_unreported_cache_is_billed_as_all_miss(self):
        qw = P.get("qwen-flash")
        self.assertEqual(P.cost_cny(qw, 1_000_000, None, 0), P.cost_cny(qw, 1_000_000, 0, 0))

    def test_free_model_costs_nothing(self):
        self.assertEqual(P.cost_cny(P.get("glm-4.7-flash"), 10**6, None, 10**6), 0)   # 免费模型账本记 0

    def test_unknown_model_name_is_refused(self):
        with self.assertRaises(KeyError):
            P.get("gpt-nonexistent")

    def test_every_provider_is_well_formed(self):
        for p in P.PROVIDERS.values():
            self.assertFalse(p.base_url.endswith("/"), p.name)
            self.assertTrue(p.price.hit <= p.price.miss, p.name)
            if p.key_env is None:
                # 没有 key 的只能是自己起的模型服务：本机地址、不花钱
                self.assertTrue(p.base_url.startswith("http://localhost:"), p.name)
                self.assertEqual(p.price, P.Price(0, 0, 0), p.name)
            else:
                self.assertTrue(p.base_url.startswith("https://"), p.name)
                self.assertTrue(p.key_env.endswith("_API_KEY"), p.name)


class CallModelProviderTests(LedgerIsolation):
    def test_request_goes_to_the_selected_provider(self):
        with mock.patch.object(A, "PROVIDER", QW_PAID), \
             mock.patch.object(A.requests, "post", return_value=ok({"prompt_tokens": 10})) as post:
            A.call_model([])
        self.assertEqual(post.call_args.args[0],
                         "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer k-qw")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen-flash")

    def test_usage_is_normalized_and_billed(self):
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 0,
                 "prompt_tokens_details": {"cached_tokens": 1_000_000}}
        with mock.patch.object(A, "PROVIDER", QW_PAID), \
             mock.patch.object(A.requests, "post", return_value=ok(usage)):
            _, u = A.call_model([])
        self.assertEqual((u["prompt"], u["cached"]), (1_000_000, 1_000_000))
        self.assertAlmostEqual(u["cny"], 0.01 * P.USD_CNY)
        self.assertEqual(len(self.ledger()), 1)
        self.assertAlmostEqual(A.spent_cny(), 0.01 * P.USD_CNY)

    def test_missing_key_names_the_variable(self):
        # 用一个不在假 key 里的厂商；同时禁掉网络，万一读到了 key 也不会真的发请求
        with mock.patch.object(A, "PROVIDER", P.get("glm-4.7-flash")), \
             mock.patch.object(A, "KEY_PATH", os.path.join(self.tmp.name, "env")), \
             mock.patch.object(A.requests, "post", side_effect=AssertionError("不该发请求")):
            with open(A.KEY_PATH, "w") as f:
                f.write("DEEPSEEK_API_KEY=x\n")
            with self.assertRaises(RuntimeError) as ctx:
                A.call_model([])
        self.assertIn("ZHIPU_API_KEY", str(ctx.exception))


class FreeOnlyTests(LedgerIsolation):
    def spend(self, model, tokens):
        with open(A.LEDGER_PATH, "a") as f:
            f.write(json.dumps({"model": model, "prompt": tokens, "completion": 0, "cny": 0}) + "\n")

    def test_model_without_free_quota_is_never_called(self):
        with mock.patch.object(A, "PROVIDER", P.get("qwen-flash")), \
             mock.patch.object(A.requests, "post", side_effect=AssertionError("不该发请求")):
            with self.assertRaises(A.BudgetExceeded):
                A.call_model([])

    def test_free_quota_model_stops_at_ninety_percent(self):
        plus = P.get("qwen3.7-plus")._replace(free_tokens=1_000_000)   # 固定在测试里，不随退役配置变
        self.spend("qwen3.7-plus", 899_000)
        usage = {"prompt_tokens": 500, "completion_tokens": 500}
        with mock.patch.object(A, "PROVIDER", plus), \
             mock.patch.object(A.requests, "post", return_value=ok(usage)):
            A.call_model([])                               # 899,000 + 这次 → 正好 90 万
        with mock.patch.object(A, "PROVIDER", plus), \
             mock.patch.object(A.requests, "post", side_effect=AssertionError("不该发请求")):
            with self.assertRaises(A.BudgetExceeded) as ctx:
                A.call_model([])
        self.assertIn("免费额度", str(ctx.exception))

    def test_retired_qwen_plus_is_never_called(self):
        with mock.patch.object(A, "PROVIDER", P.get("qwen3.7-plus")), \
             mock.patch.object(A.requests, "post", side_effect=AssertionError("不该发请求")):
            with self.assertRaises(A.BudgetExceeded):
                A.call_model([])

    def test_counts_tokens_written_by_other_processes(self):
        self.spend("qwen3.7-plus", 950_000)
        self.assertEqual(A.tokens_used("qwen3.7-plus"), 950_000)
        self.assertEqual(A.tokens_used("deepseek-flash"), 0)

    def test_paid_models_ignore_token_counts(self):
        self.spend("deepseek-flash", 50_000_000)
        with mock.patch.object(A, "PROVIDER", P.get("deepseek-flash")), \
             mock.patch.object(A.requests, "post", return_value=ok({"prompt_tokens": 1})):
            A.call_model([])

    def test_current_lineup_matches_the_users_rule(self):
        # 用户规定：阿里云、智谱都只能用免费额度。这两家的模型必须都有 free_tokens
        for p in P.PROVIDERS.values():
            if p.key_env in ("DASHSCOPE_API_KEY", "ZHIPU_API_KEY"):
                self.assertIsNotNone(p.free_tokens, p.name)

    def test_glm_caps_stay_well_inside_the_gifted_packs(self):
        # 200 万通用包、1500 万 glm-5.3-flash 专属包：代码停下时都还剩至少一成
        self.assertLessEqual(P.get("glm-4.7-flash").free_tokens * A.FREE_MARGIN, 0.9 * 2_000_000)
        self.assertLessEqual(P.get("glm-5.3-flash").free_tokens * A.FREE_MARGIN, 0.9 * 15_000_000)


class BudgetTests(LedgerIsolation):
    def test_sees_spend_written_by_other_processes(self):
        # 主实验 4 个进程共用一个账本：别的进程花的钱也必须算进上限
        self.assertEqual(A.spent_cny(), 0)
        with open(A.LEDGER_PATH, "a") as f:
            f.write(json.dumps({"cny": 150.0}) + "\n")
        self.assertAlmostEqual(A.spent_cny(), 150.0)
        with open(A.LEDGER_PATH, "a") as f:
            f.write(json.dumps({"cny": 60.0}) + "\n")
        with self.assertRaises(A.BudgetExceeded):
            A.call_model([])

    def test_half_written_line_is_read_later_not_lost(self):
        with open(A.LEDGER_PATH, "a") as f:
            f.write(json.dumps({"cny": 1.0}) + "\n" + '{"cny": 2.')
        self.assertAlmostEqual(A.spent_cny(), 1.0)
        with open(A.LEDGER_PATH, "a") as f:
            f.write('5}\n')
        self.assertAlmostEqual(A.spent_cny(), 3.5)


    def test_over_budget_refuses_before_any_request(self):
        with open(A.LEDGER_PATH, "w") as f:
            f.write(json.dumps({"cny": 150.0}) + "\n" + json.dumps({"cny": 60.0}) + "\n")
        with mock.patch.object(A, "BUDGET_CNY", 200.0), \
             mock.patch.object(A.requests, "post") as post:
            with self.assertRaises(A.BudgetExceeded):
                A.call_model([])
        post.assert_not_called()

    def test_under_budget_still_calls(self):
        # 上一条的对照：确认拒绝来自预算，而不是别的原因让调用根本发不出去
        with open(A.LEDGER_PATH, "w") as f:
            f.write(json.dumps({"cny": 150.0}) + "\n")
        with mock.patch.object(A, "BUDGET_CNY", 200.0), \
             mock.patch.object(A.requests, "post", return_value=ok({"prompt_tokens": 1})) as post:
            A.call_model([])
        post.assert_called_once()

    def test_spend_persists_across_processes(self):
        # 预算是整个实验的上限：换一个进程（内存缓存清空）也要从账本里读回来
        with mock.patch.object(A, "PROVIDER", QW_PAID), \
             mock.patch.object(A.requests, "post", return_value=ok({"prompt_tokens": 1_000_000})):
            A.call_model([])
        A._spent = None
        self.assertAlmostEqual(A.spent_cny(), 0.05 * P.USD_CNY)

    def test_budget_exceeded_is_a_model_call_error(self):
        self.assertTrue(issubclass(A.BudgetExceeded, A.ModelCallError))


class ErrorClassificationTests(LedgerIsolation):
    def call(self, responses):
        with mock.patch.object(A.requests, "post", side_effect=responses) as post:
            try:
                return A.call_model([]), post.call_count
            except A.ModelCallError as exc:
                return exc, post.call_count

    def test_aliyun_throttling_is_rate_limit_not_billing(self):
        # 错误码 Throttling.RateQuota 里有 quota，但它是限流，应该重试
        out, calls = self.call([FakeResponse(429, '{"code":"Throttling.RateQuota"}'),
                                ok({"prompt_tokens": 1})])
        self.assertEqual(calls, 2)
        self.assertNotIsInstance(out, Exception)

    def test_zhipu_concurrency_limit_is_retried(self):
        out, calls = self.call([FakeResponse(429, '{"error":{"code":"1302","message":"您当前使用该API的并发数过高"}}'),
                                ok({"prompt_tokens": 1})])
        self.assertEqual(calls, 2)

    def test_aliyun_arrearage_on_400_is_billing(self):
        out, calls = self.call([FakeResponse(400, '{"code":"Arrearage","message":"account in arrears"}')])
        self.assertIn("欠费", str(out))
        self.assertEqual(calls, 1)

    def test_zhipu_insufficient_balance(self):
        out, calls = self.call([FakeResponse(429, '{"error":{"code":"1113","message":"余额不足"}}')])
        self.assertIn("欠费", str(out))
        self.assertEqual(calls, 1)


class RunAgentAccountingTests(LedgerIsolation):
    def test_unreported_cache_steps_are_counted(self):
        replies = [({"content": "完成"}, {"prompt": 50, "cached": None, "completion": 3,
                                         "retries": 0, "cny": 0.01})]
        with mock.patch.object(A, "call_model", side_effect=replies):
            out = A.run_agent("任务", verbose=False, repo_map=False)
        self.assertEqual((out["cache_unreported"], out["cached"], out["prompt"]), (1, 0, 50))
        self.assertAlmostEqual(out["cny"], 0.01)


class KnobTests(unittest.TestCase):
    def tools_sent(self, **overrides):
        seen = {}

        def fake(messages, tools=None):
            seen["tools"], seen["messages"] = tools, messages
            return {"content": "完成"}, {"prompt": 1, "cached": 0, "completion": 1, "cny": 0}

        with mock.patch.object(A, "call_model", side_effect=fake), \
             mock.patch.multiple(A, **overrides):
            A.run_agent("find_match 在 editor 里怎么定位", verbose=False)
        return seen

    def test_short_descriptions_replace_only_the_top_level(self):
        tools = self.tools_sent(TOOL_DESC="short")["tools"]
        grep = next(t for t in tools if t["function"]["name"] == "grep")
        self.assertEqual(grep["function"]["description"], "搜索。")
        detailed = next(t for t in A.TOOLS if t["function"]["name"] == "grep")
        self.assertEqual(grep["function"]["parameters"], detailed["function"]["parameters"])
        self.assertNotEqual(detailed["function"]["description"], "搜索。")   # 原表没被改写

    def test_every_tool_has_a_short_description(self):
        self.assertEqual(set(A.SHORT_DESCRIPTIONS), set(A.TOOL_REGISTRY))

    def test_invalid_description_mode_is_refused(self):
        with self.assertRaises(ValueError):
            self.tools_sent(TOOL_DESC="medium")

    def test_repo_map_follows_the_global_switch(self):
        on = self.tools_sent(REPO_MAP=True)["messages"][1]["content"]
        off = self.tools_sent(REPO_MAP=False)["messages"][1]["content"]
        self.assertIn("editor.py", on)
        self.assertNotIn("editor.py", off)


    def test_sub_agent_follows_the_repo_map_switch(self):
        # 子 agent 以前写死 repo_map=True：「关掉仓库地图」那一组会经它漏回来
        seen = []

        def fake(messages, tools=None):
            seen.append(messages[1]["content"])
            return {"content": "完成"}, {"prompt": 1, "cached": 0, "completion": 1, "cny": 0}

        for switch in (True, False):
            with mock.patch.object(A, "call_model", side_effect=fake), \
                 mock.patch.object(A, "REPO_MAP", switch), \
                 mock.patch.object(A, "_sub_usage", dict(A._sub_usage)), \
                 mock.patch.object(A, "_depth", 0):
                A.delegate("find_match 在 editor 里怎么定位")
        self.assertIn("editor.py", seen[0])
        self.assertNotIn("editor.py", seen[1])


class SubCallsReportTests(unittest.TestCase):
    def row(self, arm, sub_calls):
        r = {m: 1.0 for m in E.METRICS}
        r.update(arm=arm, correct=True, sub_calls=sub_calls)
        return r

    def report(self, rows):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            E.report(rows, "base")
        return buf.getvalue()

    def test_sub_calls_uses_absolute_difference(self):
        # 基线 0 次、某组平均 2 次：应报告「多 2 次/运行」，而不是一个荒谬的百分比
        rows = [self.row("base", 0), self.row("base#AA", 0), self.row("knob", 2)]
        line = next(l for l in self.report(rows).splitlines() if l.startswith("sub_calls"))
        self.assertIn("2.00 ✓", line)
        self.assertNotIn("%", line)

    def test_metric_that_is_zero_everywhere_is_not_an_effect(self):
        # 以前基线为 0 时被替换成 1，差值也按 1 算，于是全 0 的指标显示「100% ✓」
        rows = [self.row("base", 0), self.row("base#AA", 0), self.row("knob", 0)]
        for r in rows:
            r["sub_prompt"] = 0
        line = next(l for l in self.report(rows).splitlines() if l.startswith("sub_prompt"))
        self.assertIn("0% ✗", line)
        self.assertNotIn("✓", line)

    def test_equal_sub_calls_is_not_an_effect(self):
        rows = [self.row("base", 1), self.row("base#AA", 1), self.row("knob", 1)]
        line = next(l for l in self.report(rows).splitlines() if l.startswith("sub_calls"))
        self.assertIn("0.00 ✗", line)


class StrategyKnobTests(unittest.TestCase):
    DIRTY = "def f():   \n    return 1   \n"
    CLEAN_SEARCH = "def f():\n    return 1"

    def test_exact_only_refuses_what_normalized_would_rescue(self):
        new, note = editor.apply_edit(self.DIRTY, self.CLEAN_SEARCH, "def f():\n    return 2",
                                      strategies=("exact",))
        self.assertIsNone(new)

    def test_full_chain_rescues_it(self):
        # 上一条的对照：同一个输入在完整策略链下确实能改成功
        new, note = editor.apply_edit(self.DIRTY, self.CLEAN_SEARCH, "def f():\n    return 2")
        self.assertIn("return 2", new)
        self.assertIn("normalized", note)

    def test_unknown_strategy_is_refused(self):
        with self.assertRaises(ValueError):
            editor.find_match("a", "a", strategies=("exact", "magic"))


if __name__ == "__main__":
    unittest.main()
