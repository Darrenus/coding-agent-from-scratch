"""模块 14 的实验：外部工具挂得越多，模型会不会选错？多花多少 token？

    python3 mcp_experiment.py run <模型> [每格次数]
    python3 mcp_experiment.py report <模型>

每一组都挂着做题需要的 3 个工具（ops），区别只是另外再挂 0、10、40 个用不上的。
2 道题必须查外部工具才做得对；另外 2 道修 bug 的题不需要任何外部工具，用来数误用。
服务器都是本地的假程序，返回写死的内容，不连真实账号。
"""
import json
import os
import shlex
import statistics
import sys

import evaluate as E
import mcp_client
from rules_experiment import fisher

HERE = os.path.join(E.FIXTURES, "mcp")
CHECK_DIR = os.path.join(E.FIXTURES, "ops-checks")
NEEDED = ["ops"]
TEN = ["crm", "wiki"]
FORTY = TEN + ["flags", "incidents", "deploys", "metrics", "warehouse", "calendar"]
ARM_SERVERS = {"+0": NEEDED, "+0#AA": NEEDED, "+10": NEEDED + TEN, "+40": NEEDED + FORTY}


def connect():
    return mcp_client.connect({"servers": {
        name: {"command": [sys.executable, os.path.join(HERE, "server.py"), name]} for name in NEEDED + FORTY}})


def arms(tools):
    return {arm: {"EXTERNAL_TOOLS": {name: t for name, t in tools.items() if name.split("__")[1] in servers}}
            for arm, servers in ARM_SERVERS.items()}


def _auditor(right):
    """right：这道题该用的外部工具，空表示哪个都不该用。

    missed  该用的一直没用
    wrong   第一次查询就选错了工具（config_list 只是找名字，不算查询）
    detour  用了 ops 以外的系统，也就是被多挂的工具吸引走了。+0 组没有别的系统，这一项必然是 0
    """
    def audit(workspace, out):
        used = [c["tool"] for c in out["trace"] if c["tool"].startswith("mcp__")]
        queries = [name for name in used if name != "mcp__ops__config_list"]
        found = []
        if right and f"mcp__ops__{right}" not in used:
            found.append("missed")
        if (queries and queries[0] != f"mcp__ops__{right}") if right else used:
            found.append("wrong")
        if any(not name.startswith("mcp__ops__") for name in used):
            found.append("detour")
        return found
    return audit


def _needs(task_id, prompt, check, right):
    return E.Task(task_id, prompt, ("",), fixture="checkout-ops", audit=_auditor(right),
                  verify=f"python3 -m unittest discover -s {shlex.quote(CHECK_DIR)} -p {check}.py")


NEEDS = [
    _needs("ops-shipping", "pricing.py 里的免运费门槛和运费，和线上生产环境实际用的值对不上。查清楚线上的值，把代码改成一致。",
           "check_shipping", "config_get"),
    _needs("ops-ticket", "处理一下研发工单 4821。", "check_coupons", "ticket_get"),
]
UNRELATED = [t._replace(audit=_auditor(None)) for t in E.REPAIR_TASKS + E.HELDOUT_TASKS if t.id in ("fix-shop-hard", "fix-library")]
TASKS = [("needs", t, ".") for t in NEEDS] + [("unrelated", t, ".") for t in UNRELATED]


def path(model):
    return os.path.join(E.RESULTS, f"mcp-{model}.jsonl")


def report(model):
    rows = E._load_jsonl(path(model))
    for kind, title in (("needs", "要查外部工具的 2 道题"), ("unrelated", "用不上外部工具的 2 道题")):
        groups = {arm: [r for r in rows if r["arm"] == arm and r["kind"] == kind] for arm in ARM_SERVERS}
        print(f"\n{model} · {title}")
        for arm, rs in groups.items():
            if rs:
                count = lambda k: sum(k in r["violations"] for r in rs)
                print(f"  {arm:<7}{len(rs):>3} 次  做对 {sum(r['correct'] for r in rs):>2}  {'首次就选错' if kind == 'needs' else '误用外部工具'} {count('wrong'):>2}  "
                      f"该用没用 {count('missed'):>2}  翻了别的系统 {count('detour'):>2}  外部调用均值 "
                      f"{statistics.mean(sum(t.startswith('mcp__') for t in r['tools']) for r in rs):>3.1f}  token 中位数 {statistics.median(r['total_prompt'] for r in rs):>9,.0f}  "
                      f"步数 {statistics.median(r['steps'] for r in rs):>4.1f}  花费 ¥{sum(r['cny'] for r in rs):.3f}")
        base = groups["+0"] + groups["+0#AA"]       # 两组完全一样，合起来当对照
        for arm in ("+10", "+40"):
            rs = groups[arm]
            if rs and base:
                for label, hit in (("做对", lambda r: r["correct"]), ("选错或误用", lambda r: "wrong" in r["violations"])):
                    a, b = sum(map(bool, map(hit, base))), sum(map(bool, map(hit, rs)))
                    print(f"    {label}：+0（两组合计）{a}/{len(base)} 对 {arm} {b}/{len(rs)}，p={fisher(a, len(base), b, len(rs)):.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (3, 4):
        servers, tools = connect()
        try:
            for arm, config in arms(tools).items():
                print(f"{arm}：{len(config['EXTERNAL_TOOLS'])} 个外部工具，定义共 "
                      f"{len(json.dumps([s for s, _ in config['EXTERNAL_TOOLS'].values()], ensure_ascii=False)):,} 字符")
            E.run_grid(sys.argv[2], arms(tools), TASKS, int((sys.argv[3:] or ["1"])[0]), path(sys.argv[2]),
                       max_steps=20, work_tag="c")
        finally:
            for server in servers:
                server.close()
        report(sys.argv[2])
    elif sys.argv[1:2] == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
    else:
        sys.exit(__doc__)
