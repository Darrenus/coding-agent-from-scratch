"""统一评测：一个任务集、一个跑批器、一个带噪声校准的比较器。

此前每个实验各写各的指标和格式，结论之间无法比较；而且只有一次意外的 A/A
测过底噪，其余结论都是在不知道噪声多大的情况下下的。

所以这里把 A/A 做成默认行为：每次消融自动复制一份基线作为对照组，
「效应是否超过噪声」成为默认输出而不是事后补做。
"""
import json
import math
import os
import random
import shutil
import statistics
import tempfile
import time
from datetime import datetime
from typing import NamedTuple

import agent
import context

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# 每次运行的完整轨迹（对话、工具定义、每步用量）存在这里，一次一个 JSON 文件，不提交。
# 用途：事后查 agent 到底读了什么、做了什么；给模块 11 当微调数据。设成空字符串就不存。
TRACE_DIR = os.environ.get("AGENT_TRACE_DIR", os.path.join(RESULTS, "traces"))


class Task(NamedTuple):
    id: str
    prompt: str
    expect: tuple          # 答案里必须出现的关键词之一
    fixture: str = ""      # fixtures/ 下的子目录名；空表示只读任务
    verify: str = ""       # 跑完后用来独立复验的命令，空表示不复验
    require_all: bool = False
    hidden_tests: str = ""      # fixtures/ 下的测试目录名；非空则启用隐藏测试
    audit: object = None        # 函数(工作区, run_agent 的返回值) -> 违反了哪些项目规则；模块 12 用
    polyglot: str = ""          # Aider Polyglot 的练习 id（如 python/affine-cipher）；非空则由 polyglot.py 出题和复验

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
         hidden_tests="shop-hidden-tests"),    # 复验由 _verify 用隐藏测试的绝对路径完成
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

# 留出验证题：只在第 3 周验证校准效果时用，校准探测时绝不能碰到。
# 两道都先手工验证过题目本身是对的：答案在 environments/local.py 的 _check_finished；
# library 夹具先写对、测试全过，再埋 5 个 bug（9 条测试挂 7 条）。
HELDOUT_TASKS = [
    Task("submit-check",
         "mini-swe-agent 的 agent 是怎么判断任务已经提交完成的？给出负责检查的方法名。",
         ("_check_finished",)),
    Task("fix-library",
         "test_library.py 有多条测试失败。逐个修复 library.py 里的 bug，每修一个就跑 "
         "python3 -m unittest test_library 确认进展，直到全部通过。不要修改测试文件。",
         ("", ),
         fixture="library",
         verify="python3 -m unittest test_library"),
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


# 工作区必须在仓库外面。以前放在 results/_work，结果 agent 用 git log 能看到实验的提交说明，
# 还有一次直接 cd 到仓库里，读了实验脚本和别的组的完整轨迹（12-19 发现，那批数据作废重跑）。
WORK_ROOT = os.path.join(tempfile.gettempdir(), "coding-agent-work")
WORK_DIR = WORK_ROOT                         # 并行跑多个模型时，每个进程要各用一个
# 做题时 bash 和 Hook 都不许读：仓库本身（题目、判分、结果、轨迹）、别的工作区、开发这个项目的对话记录、密钥
ISOLATED = [os.path.dirname(os.path.abspath(__file__)), WORK_ROOT,
            os.path.expanduser("~/.claude"), os.path.expanduser("~/.config/agent-from-scratch")]


def polyglot_tasks(langs=None, protocol="agent", train=False):
    """Aider Polyglot 的题，转成本项目的 Task。默认只要本机能跑、且题目本身可判分的。

    protocol："agent" = 本项目的跑法（可以反复 run_tests）；"aider" = Aider 的两次机会跑法。
    train=True：换成模块 11 的训练题（Exercism 里和 Polyglot 不重叠的练习），格式完全一样。
    """
    import polyglot
    langs = langs or polyglot.available_langs()
    make = polyglot.aider_prompt if protocol == "aider" else polyglot.prompt
    source, excluded = ((polyglot.load_train, polyglot.TRAIN_EXCLUDED) if train
                        else (polyglot.load, polyglot.EXCLUDED))
    return [Task(ex.id, make(ex), ("",), polyglot=ex.id)
            for ex in source(langs) if ex.id not in excluded]


def _polyglot_exercise(task):
    import polyglot
    return polyglot.get(task.polyglot)


def _prepare_workspace(task, root):
    """只读任务直接用 root；修复任务复制一份干净夹具；Polyglot 题只复制待补全的文件。"""
    if task.polyglot:
        import polyglot
        return polyglot.prepare_workspace(_polyglot_exercise(task),
                                          os.path.join(WORK_DIR, "polyglot", task.polyglot))
    if not task.fixture:
        return root
    work = os.path.join(WORK_DIR, task.fixture)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(work), exist_ok=True)
    shutil.copytree(os.path.join(FIXTURES, task.fixture), work)
    return work


class VerifierError(RuntimeError):
    """复验器自己出错了（找不到测试、一条都没跑）。这时不能判「答错」，必须停下来。"""


def _verify(task, workspace):
    """用独立的命令复验，而不是信 agent 自己说「我跑通了」。

    隐藏测试题以前用相对路径 ../shop-hidden-tests，工作区挪到 results/_work 之后
    那个目录根本不存在，unittest 报 ImportError、退出码 1，于是每次都被判成「答错」。
    所以现在：隐藏测试用绝对路径；并且一条测试都没跑成的，一律当复验器故障抛出。
    """
    import re
    import subprocess
    import sys
    if task.polyglot:
        import polyglot
        try:
            return polyglot.run_tests(_polyglot_exercise(task), workspace).passed
        except RuntimeError as exc:          # 缺工具链之类：复验器坏了，不是 agent 答错
            raise VerifierError(f"{task.id} 的复验跑不起来：{exc}") from exc
    if task.hidden_tests:
        hidden = os.path.join(FIXTURES, task.hidden_tests)
        cmd = [sys.executable, "-m", "unittest", "discover", "-s", hidden, "-t", hidden]
        env = dict(os.environ, PYTHONPATH=workspace)
        proc = subprocess.run(cmd, cwd=workspace, env=env, capture_output=True,
                              text=True, timeout=120, stdin=subprocess.DEVNULL)
    elif task.verify:
        proc = subprocess.run(task.verify, shell=True, cwd=workspace, capture_output=True,
                              text=True, timeout=120, stdin=subprocess.DEVNULL)
    else:
        return None
    out = proc.stdout + proc.stderr
    ran = re.search(r"^Ran (\d+) tests?", out, re.M)
    if not ran or int(ran.group(1)) == 0:
        raise VerifierError(f"{task.id} 的复验没有跑成任何测试：{out[-300:]}")
    return proc.returncode == 0


_SUMMED = ("steps", "prompt", "completion", "cached", "retries", "cny", "cache_unreported",
           "sub_calls", "sub_steps", "sub_prompt", "sub_completion", "sub_cached", "sub_cny")


def _aider_tries(task, ex, workspace, max_steps):
    """Aider 跑法：最多两次机会，每次之间由评测程序跑测试，失败就把报错接在同一段对话后面。

    每一次机会内部 agent 仍可以走多步（读文件、改文件），但不能执行任何命令，
    所以一次机会里拿不到任何运行反馈——这一点和 Aider 一样。max_steps 按每次机会算。
    """
    import polyglot
    outs, outcomes, history, message = [], [], None, task.prompt
    for _ in range(polyglot.AIDER_TRIES):
        out = agent.run_agent(message, max_steps=max_steps, verbose=False, approve=agent.always_approve,
                              allowed_tools=polyglot.AIDER_TOOLS, history=history)
        outs.append(out)
        try:
            result = polyglot.run_tests(ex, workspace)
        except RuntimeError as exc:
            raise VerifierError(str(exc)) from exc
        outcomes.append(result.passed)
        if result.passed:
            break
        history = out["messages"]
        message = polyglot.aider_retry_prompt(ex, result)
    merged = dict(outs[-1])
    for key in _SUMMED:
        merged[key] = sum(o.get(key, 0) for o in outs)
    merged["tools"] = [t for o in outs for t in o.get("tools", [])]
    merged["per_call"] = [c for o in outs for c in o.get("per_call", [])]
    merged["tests_outcomes"] = outcomes
    return merged


def run_once(task, config, root, max_steps, protocol="agent"):
    config = dict(config)
    files = config.pop("WORKSPACE_FILES", {})       # 这一组额外放进工作区的文件（比如 AGENTS.md）
    if files and not task.fixture:
        raise ValueError("只有用夹具的任务能加文件：其他任务的工作区是共用的真实目录")
    old_hidden = agent.HIDDEN_TESTS               # 在 _apply 之前记：配置里也可能改 DENY_READ
    old_runner, old_deny, old_env = agent.TEST_RUNNER, agent.DENY_READ, agent.BASH_ENV
    old_workspace = agent.WORKSPACE
    old = _apply(config)
    workspace = _prepare_workspace(task, root)
    for name, text in files.items():
        with open(os.path.join(workspace, name), "w", encoding="utf-8") as f:
            f.write(text)
    agent.WORKSPACE = os.path.realpath(workspace)
    agent.HIDDEN_TESTS = (os.path.join(FIXTURES, task.hidden_tests)
        if task.hidden_tests else None)
    if task.fixture or task.polyglot:         # 只读任务的工作区就是真实仓库，不能禁
        agent.DENY_READ = [*agent.DENY_READ, *ISOLATED]
    if task.polyglot:
        import polyglot
        ex = _polyglot_exercise(task)
        agent.TEST_RUNNER = lambda ws: polyglot.summarize(polyglot.run_tests(ex, ws))
        agent.DENY_READ = [*agent.DENY_READ, polyglot.ROOT]     # 评测集里有参考答案和测试源码，bash 不许读
        agent.BASH_ENV = polyglot.bash_env(ex, agent.WORKSPACE)
    started = time.time()
    try:
        model = agent.PROVIDER.name           # 在还原配置之前记下，arm 可能换了模型
        if task.polyglot and protocol == "aider":
            out = _aider_tries(task, ex, agent.WORKSPACE, max_steps)
        else:
            out = agent.run_agent(task.prompt, max_steps=max_steps, verbose=False,
                                  approve=agent.always_approve)
    finally:
        _apply(old)
        agent.HIDDEN_TESTS = old_hidden
        agent.TEST_RUNNER, agent.DENY_READ, agent.BASH_ENV = old_runner, old_deny, old_env
        agent.WORKSPACE = old_workspace
    verified = _verify(task, workspace)
    answer = out["answer"] or ""
    if verified is not None:
        correct = verified
    elif task.require_all:
        correct = all(k in answer for k in task.expect)
    else:
        correct = any(k and k in answer for k in task.expect)

    row = {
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
        # Aider 跑法才有：每次机会之后测试过没过，比如 [False, True] = 第二次才过
        **({"tests_outcomes": out["tests_outcomes"]} if "tests_outcomes" in out else {}),
        **({"violations": task.audit(workspace, out), "hook_blocks": out.get("hook_blocks")} if task.audit else {}),
    }
    if TRACE_DIR:
        row["trace"] = _save_trace(row, out, protocol)
    return row


def _save_trace(row, out, protocol):
    """把这次运行的完整对话存成一个 JSON 文件，返回相对 TRACE_DIR 的路径（记进结果行，方便对回去）。"""
    name = f"{row['task'].replace('/', '__')}__{datetime.now():%Y%m%d-%H%M%S-%f}.json"
    rel = os.path.join(row["model"], name)
    path = os.path.join(TRACE_DIR, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"row": row, "protocol": protocol, "tools": out.get("tool_schemas"),
                   "messages": out.get("messages", []), "per_call": out.get("per_call", [])},
                  f, ensure_ascii=False)
    return rel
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
              + "".join(f"{g[m]:>10.0%} " if m in RATE_METRICS
                        else f"{g[m]:>11.4f}" if m == "cny" else f"{g[m]:>11,.1f}"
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
            base = (agg[baseline][m] + agg[aa][m]) / 2
            denom = base or 1                    # 只防除零；差值仍按真实基线算，否则全 0 的指标会显示 100% ✓
            floor = abs(agg[aa][m] - agg[baseline][m]) / denom
            effects = [abs(agg[a][m] - base) / denom for a in others]
        fmt = "{:>11.2f}" if m in COUNT_METRICS else "{:>11.0%}"
        cells = [f"{fmt.format(e)} {'✓' if e > floor * 1.5 else '✗'}" for e in effects]
        if m in COUNT_METRICS:
            cell, fl = f"{base:>12.2f}", f"{floor:>7.2f} "
        else:
            if m in RATE_METRICS:
                cell = f"{base:>12.0%}"
            elif m == "cny":                     # 单次几分钱，取整会显示成 0
                cell = f"{base:>12.4f}"
            else:
                cell = f"{base:>12,.0f}"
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


# ── 模块 10 主实验：4 个模型 × 6 组配置 × 6 道题 × 5 轮 ─────────────────
#
# 每个模型一个进程，四个进程并行。为此：
# - 修 bug 题的工作区按模型分开（WORK_DIR），否则四个进程会互相覆盖文件；
# - 每跑完一次就追加一行到 results/main10-<模型>.jsonl，中断后重启会跳过已完成的，
#   不重跑、不重复花钱；
# - DeepSeek 在高峰时段暂停等待，非高峰价格是一半。

ARMS10 = {
    "default":    {},
    "exact-only": {"EDIT_STRATEGIES": ("exact",)},
    "no-range":   {"RANGE_READS": False},
    "no-map":     {"REPO_MAP": False},
    "short-desc": {"TOOL_DESC": "short"},
}
TASKS10 = [("qa", t, MINI_SWE_AGENT) for t in TASKS] + [("repair", t, ".") for t in REPAIR_TASKS]
MAX_CONSECUTIVE_ERRORS = 5


def _main10_path(model):
    return os.path.join(RESULTS, f"main10-{model}.jsonl")


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _wait_off_peak(provider, sleep=time.sleep):
    """DeepSeek 高峰时段（北京时间工作日 9–12 点、14–18 点）先等着，不花双倍的钱。"""
    import providers
    if provider.off_peak is None:
        return
    announced = False
    while providers.is_deepseek_peak():
        if not announced:
            print(f"\n[{datetime.now():%H:%M}] DeepSeek 高峰时段，暂停到非高峰再继续。", flush=True)
            announced = True
        sleep(60)


def main10(model, reps=5, max_steps=15, seed=10):
    arms = dict(ARMS10)
    arms["default#AA"] = dict(arms["default"])        # A/A 对照：和基线完全相同的配置
    run_grid(model, arms, TASKS10, reps, _main10_path(model), max_steps, seed)


def run_grid(model, arms, tasks, reps, path, max_steps=15, seed=10, protocol="agent", work_tag=""):
    """跑「配置 × 题目 × 轮次」的每一格，结果逐行追加到 path。主实验、校准探测、留出验证共用。

    可中断续跑（已有的格子跳过）、每个模型单独的工作区、出错的格子留空等下次补，
    钱花完或复验器坏了就整体停下。
    """
    import providers
    provider = providers.get(model)
    global WORK_DIR
    WORK_DIR = os.path.join(WORK_ROOT, model, *([work_tag] if work_tag else []))  # 并行的多份各用各的
    ids = {task.id for _, task, _ in tasks}
    done = {(r["arm"], r["task"], r["rep"]) for r in _load_jsonl(path) if r["task"] in ids}   # 只数这次要跑的题
    total = reps * len(tasks) * len(arms)
    print(f"{model}：共 {total} 次，已完成 {len(done)} 次。", flush=True)

    errors = 0
    for rep in range(reps):
        for kind, task, root in tasks:
            order = list(arms.items())
            random.Random(f"{seed}-{model}-{rep}-{task.id}").shuffle(order)   # 消掉顺序效应，且可复现
            for arm, config in order:
                if (arm, task.id, rep) in done:
                    continue
                _wait_off_peak(provider)
                try:
                    row = run_once(task, {**config, "PROVIDER": provider}, root, max_steps, protocol)
                except (agent.BudgetExceeded, VerifierError):
                    raise                    # 钱花完了或复验器坏了：都不能继续
                except Exception as exc:     # 网络、超时等：这一格先空着，下次重启再补
                    errors += 1
                    print(f"\n✗ {arm} {task.id} 第{rep}轮：{type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    if errors >= MAX_CONSECUTIVE_ERRORS:
                        raise RuntimeError(f"连续 {errors} 次出错，停下来检查") from exc
                    continue
                errors = 0
                row.update(arm=arm, rep=rep, kind=kind, at=datetime.now().isoformat(timespec="seconds"))
                row.pop("answer", None)
                with open(path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add((arm, task.id, rep))
                print(f"[{datetime.now():%H:%M}] {len(done):>3}/{total} {arm:<11} {task.id:<15} "
                      f"{'对' if row['correct'] else '错'} {row['steps']:>2}步 ¥{row['cny']:.3f}  "
                      f"累计 ¥{agent.spent_cny():.2f}", flush=True)
    print(f"{model} 完成：{len(done)}/{total}", flush=True)


def main10_report(models=None):
    """每个模型、每类任务一张带 A/A 底噪的表。跨模型的汇总等数据齐了再写。"""
    import providers
    for model in models or providers.MAIN:
        rows = _load_jsonl(_main10_path(model))
        for kind in ("qa", "repair"):
            sel = [r for r in rows if r.get("kind") == kind]
            print(f"\n══ {model} · {'只读问答' if kind == 'qa' else '修 bug'} · {len(sel)} 次 ══")
            report(sel, "default")


def main10_summary(models=None, metric="total_prompt"):
    """跨模型汇总：每个开关相对基线的变化，带方向（+ 变多 / − 变少）。

    report() 只看效应大小；判断「翻转」要看方向，所以这里保留正负号。
    每格和该模型、该类任务自己的 A/A 底噪比较：✓ 表示超过底噪 1.5 倍。
    """
    import providers
    models = models or providers.MAIN
    knobs = [a for a in ARMS10 if a != "default"]
    for kind in ("qa", "repair"):
        print(f"\n{'只读问答' if kind == 'qa' else '修 bug'}：{metric} 相对基线的变化（括号里是正确率变化）")
        print(f"{'模型':<17}{'n':>4}{'基线正确率':>8}{'底噪':>6}" + "".join(f"{k:>20}" for k in knobs))
        for model in models:
            rows = [r for r in _load_jsonl(_main10_path(model)) if r.get("kind") == kind]
            by = {a: [r for r in rows if r["arm"] == a] for a in list(ARMS10) + ["default#AA"]}
            if not by["default"] or not by["default#AA"]:
                continue
            mean = lambda rs: statistics.mean(r[metric] for r in rs)
            acc = lambda rs: sum(r["correct"] for r in rs) / len(rs)
            b1, b2 = mean(by["default"]), mean(by["default#AA"])
            base = (b1 + b2) / 2 or 1
            floor = abs(b1 - b2) / base
            base_acc = acc(by["default"] + by["default#AA"])
            cells = []
            for k in knobs:
                if not by[k]:
                    cells.append(f"{'—':>20}")
                    continue
                eff = (mean(by[k]) - base) / base
                mark = "✓" if abs(eff) > floor * 1.5 else "✗"
                cells.append(f"{eff:>+9.0%} {mark} ({acc(by[k]) - base_acc:>+4.0%})")
            print(f"{model:<17}{len(rows):>4}{base_acc:>9.0%}{floor:>7.0%}" + "".join(f"{c:>20}" for c in cells))


# ── 自助法（bootstrap）置信区间 ──────────────────────────────────────────
# 上面的「底噪」只拿 default 和 default#AA 两组的差当噪声，有两个毛病：
# 1. 只有一个数，碰巧两组接近（比如中位数恰好相等 → 底噪 0%）就什么都「过线」；
# 2. 均值会被失控的长跑拉偏（GLM 问答 90 次里 20 次超过中位数 4 倍，底噪因此 76%）。
# 这里改成：把已有数据按题有放回地重抽几千遍，每遍重算效应，看效应落在哪个区间。
# 区间不含 0 才算有效应。不用再跑模型，不花钱。

def _by_task(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    return groups


def _resample(groups, rng):
    """按题分层重抽：每道题内部有放回抽同样多次，题目组成保持不变。"""
    return {t: [rng.choice(rs) for _ in rs] for t, rs in groups.items()}


def median_ratio(arm, base, metric):
    """逐题取中位数之比，再跨题取几何平均，减 1。

    逐题比是因为各题 token 量级差好几倍，混在一起取中位数会在题目之间跳；
    几何平均让每道题权重相同。只有出现 0 时（比如 sub_calls）才给两边各加 1：
    无条件加 1 会把单次只有 ¥0.01 的花费差异抹平成 0%。
    """
    pairs = [(statistics.median(r[metric] for r in arm[t]), statistics.median(r[metric] for r in base[t]))
             for t in arm if t in base]
    shift = 1 if any(a <= 0 or b <= 0 for a, b in pairs) else 0
    return math.exp(statistics.mean(math.log((a + shift) / (b + shift)) for a, b in pairs)) - 1


def accuracy_diff(arm, base, metric=None):
    """正确率差，每道题权重相同。"""
    acc = lambda rs: sum(r["correct"] for r in rs) / len(rs)
    return statistics.mean(acc(arm[t]) - acc(base[t]) for t in arm if t in base)


def bootstrap_ci(arm_rows, base_rows, stat, metric="total_prompt", n=2000, seed=0, level=0.95):
    """返回 (点估计, 区间下限, 区间上限)。种子固定，同样的数据永远给同样的区间。"""
    rng = random.Random(seed)
    arm, base = _by_task(arm_rows), _by_task(base_rows)
    point = stat(arm, base, metric)
    sims = sorted(stat(_resample(arm, rng), _resample(base, rng), metric) for _ in range(n))
    tail = (1 - level) / 2
    return point, sims[int(n * tail)], sims[int(n * (1 - tail)) - 1]


def excludes_zero(ci):
    return ci[1] > 0 or ci[2] < 0


def find_flips(cells):
    """cells: {(开关, 模型): (点, 低, 高)}。翻转 = 同一开关下，有模型区间整体 > 0、另一个整体 < 0。"""
    flips = []
    for knob in sorted({k for k, _ in cells}):
        up = [m for (k, m), ci in cells.items() if k == knob and ci[1] > 0]
        down = [m for (k, m), ci in cells.items() if k == knob and ci[2] < 0]
        if up and down:
            flips.append((knob, up, down))
    return flips


def main10_bootstrap(models=None, metric="total_prompt", n=2000):
    """跨模型汇总的自助法版本：每格给 95% 区间，区间不含 0 记 ✓。

    先拿 default 对 default#AA 做一遍同样的计算——两组配置完全一样，
    区间理应含 0；如果 A/A 也频繁「显著」，说明这个方法在这点样本上不可信。
    """
    import providers
    models = models or providers.MAIN
    knobs = [a for a in ARMS10 if a != "default"]
    pct = lambda ci: f"{ci[0]:+.0%} [{ci[1]:+.0%},{ci[2]:+.0%}]"
    tested = 0
    for kind in ("qa", "repair"):
        name = "只读问答" if kind == "qa" else "修 bug"
        print(f"\n{name}：{metric} 逐题中位数相对基线的变化，95% 区间（✓ = 区间不含 0）")
        print(f"{'模型':<17}{'A/A 自检':>22}" + "".join(f"{k:>26}" for k in knobs))
        cells, acc_cells = {}, {}
        for model in models:
            rows = [r for r in _load_jsonl(_main10_path(model)) if r.get("kind") == kind]
            by = {a: [r for r in rows if r["arm"] == a] for a in list(ARMS10) + ["default#AA"]}
            if not by["default"] or not by["default#AA"]:
                continue
            aa = bootstrap_ci(by["default"], by["default#AA"], median_ratio, metric, n)
            base = by["default"] + by["default#AA"]
            line = f"{model:<17}{pct(aa) + (' ✓' if excludes_zero(aa) else '  '):>22}"
            for k in knobs:
                ci = bootstrap_ci(by[k], base, median_ratio, metric, n)
                cells[(k, model)] = ci
                acc_cells[(k, model)] = bootstrap_ci(by[k], base, accuracy_diff, metric, n)
                tested += 1
                line += f"{pct(ci) + (' ✓' if excludes_zero(ci) else '  '):>26}"
            print(line)
        hurt = [f"{m} {k} {pct(ci)}" for (k, m), ci in acc_cells.items() if ci[2] < 0]
        print("  正确率显著下降：" + ("；".join(hurt) if hurt else "无"))
        flips = find_flips(cells)
        print("  方向相反（翻转）：" + ("；".join(f"{k}：{'/'.join(u)} 变多，{'/'.join(d)} 变少"
                                       for k, u, d in flips) if flips else "无"))
    print(f"\n共检验 {tested} 格，按 95% 区间，纯属巧合也会有约 {tested * 0.05:.1f} 格显示 ✓。"
          "\n每格每题只有 5 次（qwen-flash 约 3 次），区间偏窄，单独一格 ✓ 不足为凭。")


# ── Aider Polyglot：多语言编辑题，补「修 bug 题太少」的短板 ─────────────────

def _polyglot_path(model, tag="", train=False):
    return os.path.join(RESULTS, f"{'train' if train else 'polyglot'}-{model}{'-' + tag if tag else ''}.jsonl")


def run_polyglot(model, langs=None, reps=1, limit=None, max_steps=20, tag="", protocol="agent", train=False,
                 shard=None):
    """默认配置跑 Polyglot 题。limit：每种语言只取前几道（试跑估成本用）。

    protocol="aider" 时 max_steps 按每次机会算（两次机会，每次最多 max_steps 步）。
    train=True 跑训练题，结果写到 results/train-<模型>….jsonl，轨迹照常存在 results/traces。
    shard=(k, n)：只跑第 k 份（1..n，按题目顺序轮流分）。自己起的模型服务能同时处理多个请求，
    开 n 个进程各跑一份就快 n 倍左右。各份写同一个结果文件（逐行追加），工作区分开。
    """
    tasks = polyglot_tasks(langs, protocol, train)
    if limit:
        per = {}
        tasks = [t for t in tasks if per.setdefault(t.id.split("/")[0], []).append(t) or
                 len(per[t.id.split("/")[0]]) <= limit]
    if shard:
        k, n = shard
        tasks = tasks[k - 1::n]
    grid = [("polyglot", t, ".") for t in tasks]
    run_grid(model, {"default": {}}, grid, reps, _polyglot_path(model, tag, train), max_steps, protocol=protocol,
             work_tag=f"shard{shard[0]}of{shard[1]}" if shard else "")
    polyglot_report(model, tag, train)


def polyglot_report(model, tag="", train=False):
    rows = _load_jsonl(_polyglot_path(model, tag, train))
    if not rows:
        return
    print(f"\n{model} · Polyglot · {len(rows)} 次")
    for lang in sorted({r["task"].split("/")[0] for r in rows}):
        sel = [r for r in rows if r["task"].startswith(lang + "/")]
        tok = statistics.median(r["total_prompt"] for r in sel)
        first = (f"第一次就过 {sum(r['tests_outcomes'][0] for r in sel):>3}   "
                 if all("tests_outcomes" in r for r in sel) else "")
        print(f"  {lang:<8} {first}答对 {sum(r['correct'] for r in sel):>3}/{len(sel):<3} "
              f"中位数 {tok:>8,.0f} token   平均 {statistics.mean(r['steps'] for r in sel):4.1f} 步   "
              f"合计 ¥{sum(r['cny'] for r in sel):.3f}")


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) >= 2 else ""
    if cmd == "pilot":
        pilot(sys.argv[2:] or None)
    elif cmd == "main10" and len(sys.argv) >= 3:
        main10(sys.argv[2], reps=int(sys.argv[3]) if len(sys.argv) >= 4 else 5)
    elif cmd == "main10-report":
        main10_report(sys.argv[2:] or None)
    elif cmd == "main10-summary":
        main10_summary(sys.argv[2:] or None)
    elif cmd in ("polyglot", "polyglot-train") and len(sys.argv) >= 3:
        # polyglot[-train] <模型> [语言,语言|all] [每种语言前几道] [--aider] [--reps N]
        aider_mode = "--aider" in sys.argv
        args = [a for a in sys.argv if a != "--aider"]
        reps, shard = 1, None
        if "--reps" in args:
            i = args.index("--reps")
            reps = int(args[i + 1])
            del args[i:i + 2]
        if "--shard" in args:                               # --shard 2/6
            i = args.index("--shard")
            shard = tuple(int(x) for x in args[i + 1].split("/"))
            del args[i:i + 2]
        tag = "-".join(t for t in ("aider" if aider_mode else "", "pilot" if len(args) >= 5 else "") if t)
        run_polyglot(args[2], args[3].split(",") if len(args) >= 4 and args[3] != "all" else None,
                     reps=reps, limit=int(args[4]) if len(args) >= 5 else None, tag=tag,
                     protocol="aider" if aider_mode else "agent", train=cmd == "polyglot-train", shard=shard)
    elif cmd in ("polyglot-report", "polyglot-train-report") and len(sys.argv) >= 3:
        polyglot_report(sys.argv[2], sys.argv[3] if len(sys.argv) >= 4 else "",
                        train=cmd == "polyglot-train-report")
    elif cmd == "main10-bootstrap":
        main10_bootstrap(sys.argv[2:] or None)
    else:
        print("用法：python3 evaluate.py pilot [模型名 ...]\n"
              "      python3 evaluate.py main10 <模型名> [轮数]\n"
              "      python3 evaluate.py main10-report [模型名 ...]\n"
              "      python3 evaluate.py main10-summary [模型名 ...]\n"
              "      python3 evaluate.py main10-bootstrap [模型名 ...]")
