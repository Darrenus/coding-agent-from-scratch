"""模块 10 第 3 周：自校准。

主实验（evaluate.py main10）的结论：没有哪个开关在模型之间方向相反，
但效应**大小**随模型变——仓库地图对一半模型很值、对另一半量不出作用；
简短工具描述对有的模型省 40% token，对有的模型区间跨 0。
所以「对所有模型最优」的固定配置不存在，合理的做法是：接入新模型时先跑一轮短探测，
**只采纳证据足够的改动，其余保持默认**。

判定规则（每个开关单独判）：
1. 关掉它之后，token（逐题中位数，自助法 95% 区间）**整体低于 0**——省钱是确定的；
2. 正确率（每题等权）的点估计没有掉超过 MIN_ACC_DIFF。
两条都满足才采纳；否则保持默认。默认配置是项目前 9 个模块一点点量出来的，
推翻它需要证据，没有证据就不动——和整个项目「量不出来就别给数」一致。

用法：
    python3 calibrate.py offline [模型 ...]       # 用主实验已有数据模拟一轮短探测，不花钱
    python3 calibrate.py probe <模型> [轮数]       # 新模型：真跑探测（5 组配置 × 6 题 × 轮数）
    python3 calibrate.py validate <模型> [轮数]    # 在留出题上比较「校准配置」和「默认配置」
    python3 calibrate.py validate-knobs <模型> <qa|repair> <开关,...> [轮数]   # 指定开关、只跑一类留出题
"""
import json
import os
import sys
from typing import NamedTuple

import evaluate as E

KNOBS = {name: cfg for name, cfg in E.ARMS10.items() if name != "default"}
MIN_ACC_DIFF = -0.05          # 正确率最多容忍掉 5 个百分点（每题 5 次时约等于「一次都不能多错」）
PROBE_REPS = 3                # 短探测每格跑几次：主实验是 5 次 + A/A，探测只要它的 1/2 左右


class Decision(NamedTuple):
    knob: str
    tokens: tuple             # (点估计, 下限, 上限)：关掉开关后 token 的变化
    accuracy: tuple           # 同上，正确率的变化
    adopted: bool
    reason: str


def decide(rows, metric="total_prompt", n=2000):
    """rows：一个模型的探测数据（问答和修 bug 混在一起，每道题等权）。返回每个开关的判定。"""
    base = [r for r in rows if r["arm"] in ("default", "default#AA")]
    decisions = []
    for knob in KNOBS:
        arm = [r for r in rows if r["arm"] == knob]
        if not arm or not base:
            continue
        tok = E.bootstrap_ci(arm, base, E.median_ratio, metric, n)
        acc = E.bootstrap_ci(arm, base, E.accuracy_diff, metric, n)
        if tok[2] >= 0:
            adopted, reason = False, "省 token 不确定（区间跨 0 或变多）"
        elif acc[0] < MIN_ACC_DIFF:
            adopted, reason = False, f"省 token，但正确率掉了 {-acc[0]:.0%}"
        else:
            adopted, reason = True, "省 token 确定，正确率没掉"
        decisions.append(Decision(knob, tok, acc, adopted, reason))
    return decisions


def calibrated_config(adopted_knobs):
    """把采纳的开关合成一份配置。几个开关的组合效应没测过，所以必须再用留出题验证。"""
    config = {}
    for knob in adopted_knobs:
        config.update(KNOBS[knob])
    return config


def probe_subset(rows, reps=PROBE_REPS):
    """从主实验数据里切出「一轮短探测」会产生的数据：前几轮、不要 A/A。"""
    return [r for r in rows if r["rep"] < reps and r["arm"] != "default#AA"]


def _calibration_path(model):
    return os.path.join(E.RESULTS, f"calibration-{model}.json")


def save(model, decisions, source):
    adopted = [d.knob for d in decisions if d.adopted]
    data = {"model": model, "source": source, "adopted": adopted,
            "decisions": [d._asdict() for d in decisions]}
    with open(_calibration_path(model), "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    return adopted


def load_adopted(model):
    with open(_calibration_path(model)) as f:
        return json.load(f)["adopted"]


def _show(model, decisions, title):
    pct = lambda ci: f"{ci[0]:+.0%} [{ci[1]:+.0%},{ci[2]:+.0%}]"
    print(f"\n── {model} · {title}")
    for d in decisions:
        print(f"  {'采纳' if d.adopted else '不动'}  {d.knob:<11} token {pct(d.tokens):<22} "
              f"正确率 {pct(d.accuracy):<22} {d.reason}")


def offline(models=None):
    """用主实验数据回答两个问题，都不花钱：
    1. 一轮短探测（前 3 轮、无 A/A，约主实验一半的花费）会采纳哪些开关？结果存下来给 validate 用；
    2. 它和用全部数据得出的判定一致吗？不一致说明探测太短，结论靠不住。
    """
    import providers
    agree = total = 0
    for model in models or providers.MAIN:
        rows = E._load_jsonl(E._main10_path(model))
        if not rows:
            continue
        short = decide(probe_subset(rows))
        full = {d.knob: d.adopted for d in decide(rows)}
        _show(model, short, f"短探测（前 {PROBE_REPS} 轮，{len(probe_subset(rows))} 次）")
        for d in short:
            total += 1
            agree += d.adopted == full[d.knob]
            if d.adopted != full[d.knob]:
                print(f"    ⚠ {d.knob}：全部数据的判定是「{'采纳' if full[d.knob] else '不动'}」")
        adopted = save(model, short, f"main10 前 {PROBE_REPS} 轮")
        print(f"  → 校准配置：{calibrated_config(adopted) or '和默认一样'}")
    if total:
        print(f"\n短探测与全部数据的判定一致：{agree}/{total}")


def probe(model, reps=PROBE_REPS):
    arms = {"default": {}, **KNOBS}
    path = os.path.join(E.RESULTS, f"probe-{model}.jsonl")
    E.run_grid(model, arms, E.TASKS10, reps, path)
    decisions = decide(E._load_jsonl(path))
    _show(model, decisions, f"探测（{reps} 轮）")
    adopted = save(model, decisions, f"probe {reps} 轮")
    print(f"  → 校准配置：{calibrated_config(adopted) or '和默认一样'}")


HELDOUT10 = [("qa", E.HELDOUT_TASKS[0], E.MINI_SWE_AGENT), ("repair", E.HELDOUT_TASKS[1], ".")]


def validate(model, reps=10, adopted=None, kind=None):
    """留出题上比较校准配置和默认配置。判定标准（计划里的问题 2）：不比默认差，最好明显更好。

    adopted 不给就读校准文件；kind 只跑某一类留出题（按任务类型分开校准时用）。
    """
    adopted = load_adopted(model) if adopted is None else adopted
    config = calibrated_config(adopted)
    if not config:
        print(f"{model}：校准结果和默认配置完全一样，没有可比的，不跑。")
        return None
    tasks = [t for t in HELDOUT10 if kind in (None, t[0])]
    path = _heldout_path(model, adopted)
    E.run_grid(model, {"default": {}, "calibrated": config}, tasks, reps, path)
    return validate_report(model, adopted)


def _heldout_path(model, adopted):
    return os.path.join(E.RESULTS, f"heldout-{model}-{'+'.join(sorted(adopted))}.jsonl")


def validate_report(model, adopted=None):
    adopted = load_adopted(model) if adopted is None else adopted
    rows = E._load_jsonl(_heldout_path(model, adopted))
    base = [r for r in rows if r["arm"] == "default"]
    cal = [r for r in rows if r["arm"] == "calibrated"]
    if not base or not cal:
        return None
    pct = lambda ci: f"{ci[0]:+.0%} [{ci[1]:+.0%},{ci[2]:+.0%}]"
    tok = E.bootstrap_ci(cal, base, E.median_ratio)
    cny = E.bootstrap_ci(cal, base, E.median_ratio, "cny")
    acc = E.bootstrap_ci(cal, base, E.accuracy_diff)
    a = lambda rs: sum(r["correct"] for r in rs) / len(rs)
    print(f"\n── {model} · 留出题（校准 {adopted} 对 默认，各 {len(cal)}/{len(base)} 次）")
    print(f"  token  {pct(tok)}\n  花费   {pct(cny)}\n  正确率 {a(cal):.0%} 对 {a(base):.0%}，差 {pct(acc)}")
    for task in sorted({r["task"] for r in rows}):
        t = lambda rs: [r for r in rs if r["task"] == task]
        print(f"    {task:<14} 正确率 {a(t(cal)):.0%} / {a(t(base)):.0%}")
    return tok, acc


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "offline":
        offline(args or None)
    elif cmd == "probe" and args:
        probe(args[0], int(args[1]) if len(args) > 1 else PROBE_REPS)
    elif cmd == "validate" and args:
        validate(args[0], int(args[1]) if len(args) > 1 else 10)
    elif cmd == "validate-knobs" and len(args) >= 3:     # validate-knobs <模型> <qa|repair> <开关,开关> [轮数]
        validate(args[0], int(args[3]) if len(args) > 3 else 10, args[2].split(","), args[1])
    elif cmd == "validate-report" and args:
        validate_report(args[0], args[1].split(",") if len(args) > 1 else None)
    else:
        print(__doc__)
