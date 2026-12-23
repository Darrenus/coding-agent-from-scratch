"""模块 15：按负载分派——上下文满了才开子 agent，到底值不值？

背景：《Decomposition Buys Integrity, Not Yield》(arXiv:2609.17464) 的模型说，委派只在上下文负载高时才划算，
而生产里的 agent 几乎都是开局就派。模块 9 又测到：模型自己从不主动委派，强制委派总 token 是 1.71 倍、完成率没变。
所以这里不让模型决定，而是由 harness 按负载触发，六组只差「上下文策略」：

  flat          不能委派
  flat#AA       和 flat 完全相同，量底噪
  opening       第一步只能委派（生产里常见的「开局就派」）
  load-lo       主上下文超过 TAU_LO token 后，后续调查只能通过 delegate
  load-hi       同上，门槛 TAU_HI
  compact-lo    超过 TAU_LO 后，把较早的工具输出原地换成一行占位（不开子 agent）——
                用来区分「甩掉上下文」和「真的分派」

题目是 bench/tasks_main.jsonl：真实开源仓库里的只读调查题，标准答案由 AST 静态分析算出，判分不用模型。
yield = 答对的条目数（召回），integrity = 精确率，另记完成率、总 token（含子 agent）、主上下文峰值、花费。

用法：
  python3 load_experiment.py prepare                       # 克隆题目用到的仓库并检出固定 commit（不花钱）
  python3 load_experiment.py pilot deepseek-flash          # 4 道试跑题 × flat，定两个门槛
  python3 load_experiment.py run deepseek-flash [reps]     # 主实验，可中断续跑
  python3 load_experiment.py fix deepseek-flash            # 从本地轨迹算修正分，存成 results/load-fixed-*.jsonl
  python3 load_experiment.py report deepseek-flash         # 汇总表 + 自助法区间（没有轨迹时修正分读上面的小文件）
"""
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime

import agent
import providers

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench")
RESULTS = os.path.join(HERE, "results")
REPOS = os.environ.get("LOAD_REPOS", os.path.join(os.path.expanduser("~"), ".cache", "load-delegation-repos"))

MAX_STEPS = 30
SUB_STEPS = 12
TAU_LO = 12_000          # 试跑后按预先定好的规则改（见 pilot()）；改了要写进结果文件
TAU_HI = 24_000
KEEP_RECENT = 4          # 压缩时保留最近几条工具输出原样不动
MAX_COST_USD = 51.0      # Rong 同意的上限；累计花费到这里就停（整个模块 15，跨模型）

SYSTEM_PROMPT = """你是一个命令行 coding agent，工作目录是一个代码仓库，你只能读不能改。

一步一步来，每一步都要可验证。答案里列出的每一项都应该是你在代码里亲眼确认过的。

你在无人值守地运行：不要向用户提问，不要等待确认，自己做判断并把任务做完。"""

READ = {"read_file", "list_files", "grep"}
ARMS = {
    "flat":       {"tools": READ, "policy": None},
    "flat#AA":    {"tools": READ, "policy": None},
    "opening":    {"tools": READ | {"delegate"}, "policy": ("opening", None)},
    "load-lo":    {"tools": READ | {"delegate"}, "policy": ("delegate", "lo")},
    "load-hi":    {"tools": READ | {"delegate"}, "policy": ("delegate", "hi")},
    "compact-lo": {"tools": READ, "policy": ("compact", "lo")},
}

DELEGATE_NOTE = ("（系统提示：主上下文已超过 {tau:,} token。接下来的调查请用 delegate 交给子 agent——"
                 "子 agent 看不到这段对话，问题要写得自包含；它只会把结论带回来。信息够了就直接给出最终答案。）")
COMPACT_NOTE = "（系统提示：主上下文已超过 {tau:,} token，较早的工具输出已被省略成一行占位。需要的话可以重新读取。）"
OPENING_NOTE = "（系统提示：第一步请用 delegate 把调查交给子 agent；之后可以正常使用全部工具。）"


# ── 上下文策略 ─────────────────────────────────────────────

def context_size(per_call):
    """主 agent 当前的上下文大小：上一次调用的输入 token（就是整段对话的长度）。"""
    return per_call[-1]["prompt"] if per_call else 0


def make_policy(kind, tau, log):
    """返回给 agent.CONTEXT_POLICY 用的函数。log 记录触发时刻，结果行里要用。"""
    state = {"fired": False}

    def only(tools, names):
        return [t for t in tools if t["function"]["name"] in names]

    def policy(step, messages, tools, per_call):
        size = context_size(per_call)
        log["peak_context"] = max(log.get("peak_context", 0), size)
        if kind == "opening":
            if step == 1:
                messages.append({"role": "user", "content": OPENING_NOTE})
                return only(tools, {"delegate"})
            return None
        if size <= tau:
            return None
        if not state["fired"]:
            state["fired"] = True
            log["fired_step"], log["fired_at"] = step, size
            messages.append({"role": "user", "content": (DELEGATE_NOTE if kind == "delegate" else COMPACT_NOTE).format(tau=tau)})
        if kind == "delegate":
            return only(tools, {"delegate"})
        if kind == "compact":
            log["compacted"] = log.get("compacted", 0) + compact(messages, KEEP_RECENT)
            return None
        raise ValueError(kind)

    return policy


def compact(messages, keep_recent):
    """把除最近 keep_recent 条之外的工具输出原地换成一行占位。返回这次新省略的条数。

    确定性的「观察遮蔽」：不调模型做摘要，免得摘要本身的质量变成另一个变量。
    代价是破坏前缀缓存——这正是要测的一部分。
    """
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    done = 0
    for i in tool_idx[:-keep_recent] if keep_recent else tool_idx:
        content = messages[i]["content"]
        if content.startswith("[已省略"):
            continue
        messages[i] = dict(messages[i], content=f"[已省略：较早的工具输出，原长 {len(content):,} 字符]")
        done += 1
    return done


# ── 题目、工作区、判分 ─────────────────────────────────────

def load_tasks(name="tasks_main.jsonl"):
    with open(os.path.join(BENCH, name)) as f:
        return [json.loads(line) for line in f if line.strip()]


def repo_dir(task):
    return os.path.join(REPOS, f"{task['repo']}@{task['commit'][:12]}")


def prepare(tasks):
    """每个仓库按题目里记的 commit 检出一份。只读题，所以各组共用同一份。"""
    os.makedirs(REPOS, exist_ok=True)
    for key in sorted({(t["repo"], t["url"], t["commit"]) for t in tasks}):
        repo, url, commit = key
        dest = os.path.join(REPOS, f"{repo}@{commit[:12]}")
        if os.path.isdir(os.path.join(dest, ".git")):
            continue
        subprocess.run(["git", "init", "-q", dest], check=True)
        subprocess.run(["git", "-C", dest, "fetch", "-q", "--depth", "1", url, commit], check=True)
        subprocess.run(["git", "-C", dest, "checkout", "-q", "FETCH_HEAD"], check=True)
        print("✓", dest)


def parse_answer(text):
    """取答案里最后一个能解析成字符串列表的 JSON 数组。解析不了就当没答。"""
    if not text:
        return None
    for match in reversed(list(re.finditer(r"\[[^\[\]]*\]", text, re.S))):
        try:
            items = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(items, list) and all(isinstance(x, str) for x in items):
            return items
    return None


def normalize(item):
    item = item.strip().strip("`").replace("\\", "/")
    while item.startswith("./"):
        item = item[2:]
    return item


def fix_format(item, gt):
    """只修写法，不放宽内容：同一个定义的两种等价写法换成标准答案的写法，换完对得上才算。

    - 模块前缀：rich/progress.py::rich.progress.BarColumn → rich/progress.py::BarColumn
    - Python 的 __qualname__ 写法：a.py::outer.<locals>.inner → a.py::outer.inner
    返回 (条目, 修了哪几种)；对不上标准答案的原样返回。"""
    if item in gt or "::" not in item:
        return item, ()
    path, name = item.split("::", 1)
    kinds = []
    module = re.sub(r"\.py$", "", re.sub(r"^(src|lib)/", "", path)).replace("/", ".")
    module = re.sub(r"\.__init__$", "", module)
    if name.startswith(module + "."):
        name = name[len(module) + 1:]
        kinds.append("模块前缀")
    if ".<locals>." in name:
        name = name.replace(".<locals>.", ".")
        kinds.append("<locals>")
    fixed = f"{path}::{name}"
    return (fixed, tuple(kinds)) if fixed in gt else (item, ())


def score(task, answer_text, fixed=False):
    """fixed=False 是主实验落盘用的原始判分（逐字对比），保持不变；fixed=True 先过 fix_format。"""
    items = parse_answer(answer_text)
    gt = {normalize(x) for x in task["gt"]}
    if items is None:
        return {"parsed": False, "n_answer": 0, "hits": 0, "recall": 0.0, "precision": None, "exact": False}
    got = {normalize(x) for x in items}
    if fixed:
        got = {fix_format(x, gt)[0] for x in got}
    hits = len(got & gt)
    return {"parsed": True, "n_answer": len(got), "hits": hits, "recall": hits / len(gt),
            "precision": hits / len(got) if got else None, "exact": got == gt,
            "missed": sorted(gt - got)[:20], "extra": sorted(got - gt)[:20]}


# ── 跑一格 ────────────────────────────────────────────────

def run_once(task, arm, provider, tau_lo=None, tau_hi=None):
    spec = ARMS[arm]
    log = {}
    policy = None
    if spec["policy"]:
        kind, which = spec["policy"]
        tau = {"lo": tau_lo or TAU_LO, "hi": tau_hi or TAU_HI, None: None}[which]
        policy = make_policy(kind, tau, log)
    else:
        policy = make_policy("none", float("inf"), log)    # 只记峰值，不做任何事

    config = {"PROVIDER": provider, "WORKSPACE": os.path.realpath(repo_dir(task)), "REPO_MAP": False,
              "SYSTEM_PROMPT": SYSTEM_PROMPT, "MAIN_TOOLS": spec["tools"], "SUB_AGENT_STEPS": SUB_STEPS,
              "CONTEXT_POLICY": policy, "HOOKS": None, "SKILLS": None, "EXTERNAL_TOOLS": {}}
    old = {k: getattr(agent, k) for k in config}
    for k, v in config.items():
        setattr(agent, k, v)
    started = time.time()
    try:
        out = agent.run_agent(task["question"], max_steps=MAX_STEPS, verbose=False,
                              approve=agent.always_approve)
    finally:
        for k, v in old.items():
            setattr(agent, k, v)
    row = {
        "task": task["id"], "arm": arm, "model": provider.name, "n_gt": task["n_gt"],
        "exit_reason": out["exit_reason"], "finished": out["exit_reason"] == "finished",
        "steps": out["steps"], "prompt": out["prompt"], "cached": out["cached"], "completion": out["completion"],
        "sub_calls": out["sub_calls"], "sub_steps": out["sub_steps"], "sub_prompt": out["sub_prompt"],
        "sub_cached": out["sub_cached"], "sub_completion": out["sub_completion"],
        "total_prompt": out["prompt"] + out["sub_prompt"],
        "total_uncached": (out["prompt"] - out["cached"]) + (out["sub_prompt"] - out["sub_cached"]),
        "cny": out["cny"] + out["sub_cny"],
        "peak_context": max([c["prompt"] for c in out["per_call"]] or [0]),
        "fired_step": log.get("fired_step"), "fired_at": log.get("fired_at"), "compacted": log.get("compacted", 0),
        "tau_lo": tau_lo or TAU_LO, "tau_hi": tau_hi or TAU_HI,
        "voluntary_delegations": voluntary_delegations(out["trace"], spec, log),
        "seconds": round(time.time() - started, 1), "tools": out["tools"],
        **score(task, out["answer"]),
    }
    return row, out


def voluntary_delegations(trace, spec, log):
    """模型在没被逼的时候自己调了几次 delegate（opening 组第一步、load 组触发后都算被逼）。"""
    if not spec["policy"] or spec["policy"][0] == "compact":
        return sum(t["tool"] == "delegate" for t in trace)
    if spec["policy"][0] == "opening":
        return sum(t["tool"] == "delegate" and t["step"] > 1 for t in trace)
    fired = log.get("fired_step")
    return sum(t["tool"] == "delegate" and (fired is None or t["step"] < fired) for t in trace)


def spent_usd():
    """只算模块 15 自己的花费（试跑 + 各模型主实验），不算账本里以前实验的。"""
    import glob
    total = 0.0
    for path in glob.glob(os.path.join(RESULTS, "load-*.jsonl")):
        total += sum(r.get("cny", 0.0) for r in _load(path))
    return total / providers.USD_CNY


def _results_path(model, tag="main"):
    return os.path.join(RESULTS, f"load-{tag}-{model}.jsonl")


def _load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_grid(model, arms, tasks, reps, path, seed=15, tau_lo=None, tau_hi=None):
    """可中断续跑；每题每轮随机打乱组的先后；高峰时段等待；总花费到上限就停。"""
    import evaluate
    provider = providers.get(model)
    done = {(r["arm"], r["task"], r["rep"]) for r in _load(path)}
    total = reps * len(tasks) * len(arms)
    print(f"{model}：共 {total} 格，已完成 {len(done)}。累计花费 ${spent_usd():.2f} / 上限 ${MAX_COST_USD}", flush=True)
    # agent 的账本上限是跨实验累计的（默认 ¥200），以前的实验已经花掉一部分。
    # 这里把它临时抬到「已花 + 本模块剩余额度」，模块 15 自己的上限由 MAX_COST_USD 管。
    agent.BUDGET_CNY = agent.spent_cny() + max(0.0, MAX_COST_USD - spent_usd()) * providers.USD_CNY * 1.05
    errors = 0
    for rep in range(reps):
        for task in tasks:
            order = list(arms)
            random.Random(f"{seed}-{model}-{rep}-{task['id']}").shuffle(order)
            for arm in order:
                if (arm, task["id"], rep) in done:
                    continue
                if spent_usd() >= MAX_COST_USD:
                    print(f"累计花费 ${spent_usd():.2f} 到了上限 ${MAX_COST_USD}，停下，先问 Rong。", flush=True)
                    return
                evaluate._wait_off_peak(provider)
                try:
                    row, out = run_once(task, arm, provider, tau_lo, tau_hi)
                except agent.BudgetExceeded:
                    raise
                except Exception as exc:
                    errors += 1
                    print(f"✗ {arm} {task['id']} 第{rep}轮：{type(exc).__name__}: {str(exc)[:200]}", flush=True)
                    if errors >= 5:
                        raise RuntimeError("连续 5 次出错，停下来检查") from exc
                    continue
                errors = 0
                row.update(rep=rep, at=datetime.now().isoformat(timespec="seconds"))
                _save_trace(row, out)
                with open(path, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add((arm, task["id"], rep))
                print(f"[{datetime.now():%H:%M}] {len(done):>4}/{total} {arm:<10} {task['id']:<36} "
                      f"召回 {row['recall']:.2f} {row['steps']:>2}步 ¥{row['cny']:.3f}  累计 ${spent_usd():.2f}", flush=True)


def _save_trace(row, out):
    trace_dir = os.environ.get("AGENT_TRACE_DIR", os.path.join(RESULTS, "traces"))
    if not trace_dir:
        return
    d = os.path.join(trace_dir, "load", row["model"])
    os.makedirs(d, exist_ok=True)
    name = f"{row['task'].replace(':', '_').replace('*', 'all')}__{row['arm']}__{row['rep']}.json"
    with open(os.path.join(d, name), "w") as f:
        json.dump({"row": row, "messages": out["messages"], "trace": out["trace"]}, f, ensure_ascii=False)
    row["trace"] = os.path.relpath(os.path.join(d, name), trace_dir)     # 只存相对路径：结果文件要公开


def pilot(model):
    """试跑：4 道留出题 × flat × 2 轮。门槛规则在跑之前定死：
    TAU_LO = flat 组峰值上下文的 40 分位，TAU_HI = 75 分位（四舍五入到千）。试跑题不进主实验。"""
    tasks = load_tasks("tasks_pilot.jsonl")
    path = _results_path(model, "pilot")
    run_grid(model, ["flat"], tasks, 2, path)
    peaks = sorted(r["peak_context"] for r in _load(path))
    if not peaks:
        return
    q = lambda p: int(round(peaks[min(len(peaks) - 1, int(p * len(peaks)))] / 1000) * 1000)
    print(f"峰值上下文：{peaks}\n建议 TAU_LO={q(0.40)}  TAU_HI={q(0.75)}")


# ── 汇总 ──────────────────────────────────────────────────

def _saved_answer(row):
    """从留下的完整轨迹里取最终答案；没答完的格子返回 None。轨迹不在就抛 OSError。"""
    if not row["finished"]:
        return None
    trace_dir = os.environ.get("AGENT_TRACE_DIR") or os.path.join(RESULTS, "traces")
    with open(os.path.join(trace_dir, row["trace"])) as f:
        return json.load(f)["messages"][-1].get("content")


def _row_key(row):
    return row["task"], row["arm"], row["rep"], row["at"]


def fixed_score(row, task):
    """从轨迹重算一行的修正分。轨迹不在抛 OSError；轨迹和落盘的原始分对不上抛 ValueError。"""
    text = _saved_answer(row)
    raw = score(task, text)
    if abs(raw["recall"] - row["recall"]) > 1e-9 or raw["exact"] != row["exact"]:
        raise ValueError(f"轨迹和落盘分对不上：{_row_key(row)}")
    new = score(task, text, fixed=True)
    gt = {normalize(x) for x in task["gt"]}
    renamed, kinds = {}, set()
    for x in sorted({normalize(x) for x in parse_answer(text) or []}):
        y, ks = fix_format(x, gt)
        if ks:
            renamed[x] = y
            kinds.update(ks)
    return {"task": row["task"], "arm": row["arm"], "rep": row["rep"], "at": row["at"],
            "recall_fix": new["recall"], "precision_fix": new["precision"], "exact_fix": new["exact"],
            "renamed": renamed, "kinds": sorted(kinds)}


def save_fixed(model):
    """把修正分存成小文件：每行对应主实验的一行，renamed 记下改了哪些写法，不用公开完整轨迹也能核对。
    有一行算不出来就整个不写，免得留下残缺的文件。"""
    tasks = {t["id"]: t for t in load_tasks()}
    out = [fixed_score(r, tasks[r["task"]]) for r in _load(_results_path(model))]
    path = _results_path(model, "fixed")
    with open(path, "w") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    print(f"{path}：{len(out)} 行，其中 {sum(bool(x['renamed']) for x in out)} 行修了写法")


def add_fixed_scores(rows, tasks):
    """给每行加 recall_fix / precision_fix / exact_fix（只在内存里，不改结果文件）。返回核对信息。
    有轨迹就从轨迹重算；没有轨迹（比如刚克隆的仓库）就读 save_fixed 存的小文件。"""
    info = {"changed": {}, "kinds": {}, "from_file": 0, "no_trace": 0, "mismatch": 0}
    saved = {_row_key(x): x for m in {r["model"] for r in rows} for x in _load(_results_path(m, "fixed"))}
    for r in rows:
        for m in ("recall", "precision", "exact"):
            r[m + "_fix"] = r[m]
        try:
            new = fixed_score(r, tasks[r["task"]])
        except ValueError:
            info["mismatch"] += 1        # 不敢修，沿用原始分
            continue
        except OSError:
            new = saved.get(_row_key(r))
            if new is None:
                info["no_trace"] += 1
                continue
            info["from_file"] += 1
        for m in ("recall", "precision", "exact"):
            r[m + "_fix"] = new[m + "_fix"]
        if (r["recall_fix"], r["precision_fix"]) != (r["recall"], r["precision"]):
            info["changed"][r["arm"]] = info["changed"].get(r["arm"], 0) + 1
            for k in new["kinds"]:
                info["kinds"][k] = info["kinds"].get(k, 0) + 1
    return info


def report(model, base="flat", n_boot=2000, seed=0):
    rows = _load(_results_path(model))
    info = add_fixed_scores(rows, {t["id"]: t for t in load_tasks()})
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)
    metrics = ["recall", "precision", "exact", "finished", "total_prompt", "total_uncached", "peak_context", "cny", "steps"]
    rng = random.Random(seed)

    def mean(xs):
        xs = [float(x) for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")

    def paired_diff(arm, metric):
        a = {(r["task"], r["rep"]): r[metric] for r in by_arm[arm]}
        b = {(r["task"], r["rep"]): r[metric] for r in by_arm[base]}
        tasks = sorted({k[0] for k in a if k in b})
        per_task = {t: [float(a[k]) - float(b[k]) for k in a if k[0] == t and k in b
                        and a[k] is not None and b[k] is not None] for t in tasks}
        per_task = {t: v for t, v in per_task.items() if v}
        if not per_task:
            return float("nan"), (float("nan"), float("nan"))
        point = mean(mean(v) for v in per_task.values())
        boots = []
        keys = list(per_task)
        for _ in range(n_boot):            # 按题重抽（题内多轮是相关的）
            sample = [rng.choice(keys) for _ in keys]
            boots.append(mean(mean(per_task[k]) for k in sample))
        boots.sort()
        return point, (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)])

    print(f"{model}：{len(rows)} 行")
    print("arm".ljust(11) + "".join(m[:12].rjust(13) for m in metrics))
    for arm in ARMS:
        if arm in by_arm:
            print(arm.ljust(11) + "".join(f"{mean(r[m] for r in by_arm[arm]):13.3f}" for m in metrics))
    print(f"\n相对 {base} 的逐题配对差（自助法 95% 区间，按题重抽）：")
    for arm in ARMS:
        if arm in by_arm and arm != base:
            for m in ("recall", "precision", "total_prompt", "cny"):
                point, (lo, hi) = paired_diff(arm, m)
                print(f"  {arm:<10} {m:<13} {point:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    print("\n判分对照：原始（逐字对比）｜修正写法后（事后分析，见 fix_format）")
    print("arm".ljust(11) + "".join(h.rjust(13) for h in ("recall", "recall_fix", "precision", "prec_fix", "exact", "exact_fix", "rows_changed")))
    for arm in ARMS:
        if arm in by_arm:
            print(arm.ljust(11) + "".join(f"{mean(r[m] for r in by_arm[arm]):13.3f}" for m in
                                          ("recall", "recall_fix", "precision", "precision_fix", "exact", "exact_fix"))
                  + f"{info['changed'].get(arm, 0):13d}")
    print(f"修到的写法（按行计）：{info['kinds'] or '无'}；读小文件 {info['from_file']} 行、缺轨迹 {info['no_trace']} 行、和落盘分对不上 {info['mismatch']} 行（都沿用原始分）")
    print(f"\n相对 {base} 的逐题配对差，原始｜修正后：")
    for arm in ARMS:
        if arm in by_arm and arm != base:
            for m in ("recall", "precision"):
                cells = []
                for key in (m, m + "_fix"):
                    rng.seed(seed)           # 两列用同一批重抽，差别只来自判分
                    point, (lo, hi) = paired_diff(arm, key)
                    cells.append(f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                print(f"  {arm:<10} {m:<10} {cells[0]}  ｜  {cells[1]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        prepare(load_tasks() + load_tasks("tasks_pilot.jsonl"))
    elif cmd == "pilot":
        pilot(sys.argv[2])
    elif cmd == "run":
        model = sys.argv[2]
        reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
        tau_lo = int(os.environ["TAU_LO"]) if os.environ.get("TAU_LO") else None
        tau_hi = int(os.environ["TAU_HI"]) if os.environ.get("TAU_HI") else None
        run_grid(model, list(ARMS), load_tasks(), reps, _results_path(model), tau_lo=tau_lo, tau_hi=tau_hi)
    elif cmd == "fix":
        save_fixed(sys.argv[2])
    elif cmd == "report":
        report(sys.argv[2])
    else:
        print(__doc__)
