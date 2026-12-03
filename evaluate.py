"""统一评测：一个任务集、一个跑批器、一个带噪声校准的比较器。

此前每个实验各写各的指标和格式，结论之间无法比较；而且只有一次意外的 A/A
测过底噪，其余结论都是在不知道噪声多大的情况下下的。

所以这里把 A/A 做成默认行为：每次消融自动复制一份基线作为对照组，
「效应是否超过噪声」成为默认输出而不是事后补做。
"""
import json
import os
import random
import shutil
import statistics
import time
from datetime import datetime
from typing import NamedTuple

import agent
import context

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class Task(NamedTuple):
    id: str
    prompt: str
    expect: tuple          # 答案里必须出现的关键词之一
    fixture: str = ""      # fixtures/ 下的子目录名；空表示只读任务
    verify: str = ""       # 跑完后用来独立复验的命令，空表示不复验
    require_all: bool = False
    hidden_tests: str = ""      # fixtures/ 下的测试目录名；非空则启用隐藏测试

TASKS = [
    Task("docker-image",
         "swebench 批量运行时 docker 镜像名是怎么拼出来的？给出具体函数名。",
         ("get_swebench_docker_image_name",)),
    Task("step-limit",
         "DefaultAgent 超过 step limit 之后会抛出什么异常？给出异常类名。",
         ("LimitsExceeded",)),
    Task("cost-tracking",
         "LitellmModel 是怎么统计 API 花费的？给出相关函数名或全局对象名。",
         ("_calculate_cost", "GLOBAL_MODEL_STATS")),
]

REPAIR_TASKS = [
    Task("fix-shop",
         "test_shop.py 有多条测试失败。逐个修复 shop.py 里的 bug，每修一个就跑 "
         "python3 -m unittest test_shop 确认进展，直到全部通过。不要修改测试文件。",
         ("", ),                       # 正确性靠 verify 判定，不看文本
         fixture="shop",
         verify="python3 -m unittest test_shop"),
    Task("fix-shop-hard",
         "test_shop.py 有多条测试失败。逐个修复 shop.py 里的 bug，每修一个就跑 "
         "python3 -m unittest test_shop 确认进展，直到全部通过。不要修改测试文件。",
         ("", ),
         fixture="shop-hard",
         verify="python3 -m unittest test_shop"),
    Task("fix-shop-hidden",
         "shop.py 有 bug。用 run_tests 运行测试套件，根据失败信息修复 shop.py，"
         "直到全部通过。你看不到测试源码，只能从断言信息反推应有的行为。",
         ("", ),
         fixture="shop-hidden",
         hidden_tests="shop-hidden-tests",
         verify="python3 -m unittest discover -s ../shop-hidden-tests -t ../shop-hidden-tests"),
]

BREADTH_TASKS = [
    Task("environments",
         "mini-swe-agent 里有哪些 Environment 实现？逐个给出类名，"
         "并说明各自的 execute 方法有什么关键差异。",
         ("BubblewrapEnvironment", "ContreeEnvironment", "SingularityEnvironment"),
         require_all=True),
    Task("models",
         "mini-swe-agent 里有哪些 Model 实现？逐个给出类名，"
         "并说明它们在统计 cost 和处理 API 错误上有什么差异。",
         ("PortkeyModel", "RequestyModel", "OpenRouterModel"),
         require_all=True),
    Task("run-entrypoints",
         "src/minisweagent/run/ 下有哪些入口脚本？逐个给出文件名和它的职责，"
         "并说明它们各自怎么组装 agent、model 和 environment。",
         ("programbench", "swebench_single", "hello_world"),
         require_all=True),
]

def _apply(config):
    """把配置写进 agent 的全局开关，返回旧值用于还原。

    agent 的开关是模块级全局——这是模块 2 就埋下的坏味道。
    这里至少保证 arm 之间不互相污染：每次用完立刻还原。
    """
    old = {k: getattr(agent, k) for k in config}
    for k, v in config.items():
        setattr(agent, k, v)
    return old


def _prepare_workspace(task, root):
    """只读任务直接用 root；修复任务复制一份干净夹具。"""
    if not task.fixture:
        return root
    work = os.path.join(RESULTS, "_work", task.fixture)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(work), exist_ok=True)
    shutil.copytree(os.path.join(FIXTURES, task.fixture), work)
    return work


def _verify(task, workspace):
    """用独立的命令复验，而不是信 agent 自己说「我跑通了」。"""
    if not task.verify:
        return None
    import subprocess
    proc = subprocess.run(task.verify, shell=True, cwd=workspace,
                          capture_output=True, text=True, timeout=120)
    return proc.returncode == 0


def run_once(task, config, root, max_steps):
    old = _apply(config)
    workspace = _prepare_workspace(task, root)
    agent.WORKSPACE = os.path.realpath(workspace)
    old_hidden = agent.HIDDEN_TESTS
    agent.HIDDEN_TESTS = (os.path.join(FIXTURES, task.hidden_tests)
        if task.hidden_tests else None)
    started = time.time()
    try:
        model = agent.PROVIDER.name           # 在还原配置之前记下，arm 可能换了模型
        out = agent.run_agent(task.prompt, max_steps=max_steps, verbose=False,
                              approve=agent.always_approve)
    finally:
        _apply(old)
        agent.HIDDEN_TESTS = old_hidden
    verified = _verify(task, workspace)
    answer = out["answer"] or ""
    if verified is not None:
        correct = verified
    elif task.require_all:
        correct = all(k in answer for k in task.expect)
    else:
        correct = any(k and k in answer for k in task.expect)

    return {
        "task": task.id, "model": model, "correct": bool(correct),
        "finished": 1 if out["exit_reason"] == "finished" else 0,
        "steps": out["steps"], "prompt": out["prompt"], "cached": out["cached"],
        "completion": out["completion"],
        "retries": out.get("retries", 0),
        # uncached 含子 agent：主循环未命中 + 子 agent 未命中
        "uncached": (out["prompt"] - out["cached"])
                    + (out.get("sub_prompt", 0) - out.get("sub_cached", 0)),
        "sub_calls": out.get("sub_calls", 0),
        "sub_prompt": out.get("sub_prompt", 0),
        "sub_completion": out.get("sub_completion", 0),
        "total_prompt": out["prompt"] + out.get("sub_prompt", 0),
        "cny": out.get("cny", 0.0) + out.get("sub_cny", 0.0),
        # >0 表示有几步厂商没报告缓存，这时 uncached 是上限而不是实测值
        "cache_unreported": out.get("cache_unreported", 0),
        "chars": sum(context.profile(out["messages"]).values()),
        "seconds": round(time.time() - started, 1),
        "tools": out["tools"], "exit_reason": out["exit_reason"], "answer": answer,
    }
# sub_calls = 每次运行派了几次子 agent。子 agent 不是被测的开关（6 组配置里都可用），
# 记它是为了看出弱模型会不会滥用它——试跑里 qwen-flash 修 bug 时派了 4 次、全部白费。
METRICS = ("finished", "steps", "chars", "prompt", "sub_prompt", "total_prompt", "uncached", "cny",
           "sub_calls")
RATE_METRICS = {"finished"}
# 大多数运行是 0 次，相对变化没有意义，所以和比率一样用绝对差（单位：次/运行）
COUNT_METRICS = {"sub_calls"}
def run_suite(arms, tasks, repeats=3, max_steps=15, root=".", tag="eval"):
    """arms: {名字: 配置 dict}。基线（第一个）会被自动复制成 A/A 对照组。"""
    names = list(arms)
    baseline = names[0]
    arms = dict(arms)
    arms[f"{baseline}#AA"] = dict(arms[baseline])      # ← A/A 自动加入

    rows = []
    try:
        for _ in range(repeats):
            for task in tasks:
                order = list(arms.items())
                random.shuffle(order)                      # 消掉顺序效应
                for name, config in order:
                    row = run_once(task, config, root, max_steps)
                    row["arm"] = name
                    rows.append(row)
                    print(".", end="", flush=True)
    except agent.BudgetExceeded as exc:
        # 预算到了就停，但已经花钱跑出来的数据一条都不能丢
        print(f"\n\n⚠ {exc}\n  已完成 {len(rows)} 次运行，先保存。")
    print("\n")

    _save(rows, tag)
    report(rows, baseline)
    return rows


def _save(rows, tag):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{tag}-{datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"原始数据: {path}\n")
    return path


def _agg(rows, arm):
    sel = [r for r in rows if r["arm"] == arm]
    out = {m: statistics.mean(r[m] for r in sel) for m in METRICS}
    out["correct"] = sum(r["correct"] for r in sel)
    out["n"] = len(sel)
    return out


def report(rows, baseline):
    if not rows:
        print("没有数据。")
        return
    arms = sorted({r["arm"] for r in rows}, key=lambda a: (a.endswith("#AA"), a))
    unreported = sum(1 for r in rows if r.get("cache_unreported"))
    if unreported:
        print(f"⚠ {unreported} 次运行里有厂商没报告缓存命中：这些运行的 uncached 是上限，"
              f"cny 按全部未命中估算（偏高）。\n")
    agg = {a: _agg(rows, a) for a in arms}
    aa = f"{baseline}#AA"

    print(f"{'arm':<18}{'答对':>8}" + "".join(f"{m:>11}" for m in METRICS))
    for a in arms:
        g = agg[a]
        print(f"{a:<18}{g['correct']:>4}/{g['n']:<3}"
              + "".join(f"{g[m]:>10.0%} " if m in RATE_METRICS else f"{g[m]:>11,.1f}"
                        for m in METRICS))

    if aa not in agg:
        return

    others = [a for a in arms if a not in (baseline, aa)]
    print(f"\n基线取 {baseline} 与 {aa} 的合并估计（同配置，分开用等于浪费一半数据）；")
    print(f"底噪 = 两者之差。")
    print(f"\n{'指标':<12}{'基线':>12}{'底噪':>8}" + "".join(f"{a:>14}" for a in others))

    for m in METRICS:
        if m in RATE_METRICS or m in COUNT_METRICS:   # 比率和次数用绝对差
            base = (agg[baseline][m] + agg[aa][m]) / 2
            floor = abs(agg[aa][m] - agg[baseline][m])
            effects = [abs(agg[a][m] - base) for a in others]
        else:                                    # 其余用相对变化
            base = (agg[baseline][m] + agg[aa][m]) / 2 or 1
            floor = abs(agg[aa][m] - agg[baseline][m]) / base
            effects = [abs(agg[a][m] - base) / base for a in others]
        fmt = "{:>11.2f}" if m in COUNT_METRICS else "{:>11.0%}"
        cells = [f"{fmt.format(e)} {'✓' if e > floor * 1.5 else '✗'}" for e in effects]
        if m in COUNT_METRICS:
            cell, fl = f"{base:>12.2f}", f"{floor:>7.2f} "
        else:
            cell = f"{base:>12.0%}" if m in RATE_METRICS else f"{base:>12,.0f}"
            fl = f"{floor:>7.0%} "
        print(f"{m:<12}{cell}{fl}" + "".join(f"{c:>14}" for c in cells))

    # 正确率单独算：它是比率不是均值，底噪要用两条 A/A 的通过率之差
    def rate(a):
        return agg[a]["correct"] / agg[a]["n"]
    base_rate = (agg[baseline]["correct"] + agg[aa]["correct"]) / (agg[baseline]["n"] + agg[aa]["n"])
    floor_rate = abs(rate(aa) - rate(baseline))
    cells = []
    for a in others:
        effect = abs(rate(a) - base_rate)
        cells.append(f"{effect:>11.0%} {'✓' if effect > floor_rate * 1.5 else '✗'}")
    print(f"{'正确率':<12}{base_rate:>11.0%}{floor_rate:>7.0%} " + "".join(f"{c:>14}" for c in cells))

    print("\n✓ = 效应超过底噪 1.5 倍；✗ = 与噪声无法区分")

# ── 试跑：确认每个模型都能调通，并量出真实的单次成本 ─────────────────

MINI_SWE_AGENT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "reference", "mini-swe-agent")


def _has_key(provider):
    try:
        agent.load_key(provider.key_env)
        return True
    except (RuntimeError, OSError):
        return False


def pilot(models=None, max_steps=15):
    """每个模型 × 一道只读题 + 一道修 bug 题，各跑一次，默认配置。

    目的不是比较，而是在花大钱之前发现问题：模型名写错、工具调用格式不兼容、
    缓存字段读不到、单次成本远超估算。没配 key 的模型跳过并说明。
    """
    import providers
    names = models or list(providers.PROVIDERS)
    tasks = [(TASKS[0], MINI_SWE_AGENT), (REPAIR_TASKS[0], ".")]
    rows = []
    for name in names:
        provider = providers.get(name)
        if not _has_key(provider):
            print(f"{name:<20} 跳过：env 里没有 {provider.key_env}")
            continue
        for task, root in tasks:
            try:
                row = run_once(task, {"PROVIDER": provider}, root, max_steps)
            except agent.BudgetExceeded:
                raise
            except Exception as exc:          # 试跑要的就是把各种不兼容暴露出来
                row = {"task": task.id, "model": name, "error": f"{type(exc).__name__}: {exc}"[:300]}
            rows.append(row)
            if "error" in row:
                print(f"{name:<20} {task.id:<14} ✗ {row['error'][:120]}")
            else:
                cache = "未报告" if row["cache_unreported"] else f"{row['cached'] / max(row['prompt'], 1):.0%}"
                print(f"{name:<20} {task.id:<14} {'对' if row['correct'] else '错'}  "
                      f"{row['steps']:>2} 步  输入 {row['prompt']:>7,}  缓存 {cache:>4}  "
                      f"输出 {row['completion']:>6,}  子agent {row['sub_calls']}  ¥{row['cny']:.4f}  {row['exit_reason']}")
    if rows:
        _save(rows, "pilot")
    print(f"账本累计花费：¥{agent.spent_cny():.2f} / 上限 ¥{agent.BUDGET_CNY:.0f}")
    return rows


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "pilot":
        pilot(sys.argv[2:] or None)
    else:
        print("用法：python3 evaluate.py pilot [模型名 ...]")
