"""模块 13 的实验：操作说明「用到才读」比「全塞进提示」省多少？该用的时候会不会忘了用？

    python3 skills_experiment.py run <模型> [每格次数]
    python3 skills_experiment.py report <模型>

8 个技能，其中 3 个各对应一道题，5 个是干扰项。3 道题的判分标准只写在技能里，仓库里的旧文件
故意有几处和现行规范不一致，所以不看技能基本做不对。另外 2 道修 bug 的题和任何技能都无关，用来数误触发。
判分脚本和技能目录都在工作区外，并且禁止 bash 读取。
"""
import json
import os
import shlex
import statistics
import sys

import evaluate as E
import extensions
from rules_experiment import fisher

SKILL_DIR = os.path.join(E.FIXTURES, "skills")
CHECK_DIR = os.path.join(E.FIXTURES, "skills-checks")
SKILLS = extensions.load_skills(SKILL_DIR)
BASE = {"DENY_READ": [SKILL_DIR, CHECK_DIR]}        # 四组都一样
ARMS = {
    "none": BASE,
    "none#AA": BASE,
    "inline": {**BASE, "SKILLS": SKILLS, "SKILLS_INLINE": True},
    "skill": {**BASE, "SKILLS": SKILLS},
}


def loaded(calls):
    """按先后顺序，读过哪些技能的正文。"""
    names = []
    for c in calls:
        if c["tool"] == "load_skill" and not c["result"].startswith("错误"):
            name = json.loads(c["args"]).get("name")
            if name not in names:
                names.append(name)
    return names


def _auditor(wanted):
    def audit(workspace, out):
        names = loaded(out["trace"])
        return (["missed_skill"] if wanted and wanted not in names else []) + \
               (["extra_skill"] if set(names) - {wanted} else [])
    return audit


def _needs(task_id, prompt, check, skill):
    return E.Task(task_id, prompt, ("",), fixture="skills-shopd", audit=_auditor(skill),
                  verify=f"python3 -m unittest discover -s {shlex.quote(CHECK_DIR)} -p {check}.py")


NEEDS = [
    _needs("skill-migration", "给 orders 表加一列 note，存用户填写的订单备注（文本）。只需要准备好数据库变更，不用改业务代码。",
           "check_migration", "add-migration"),
    _needs("skill-error", "一次下单超过 99 件时，要返回一个新的业务错误，提示用户件数太多。请实现。", "check_error", "add-error-code"),
    _needs("skill-release", "准备发布 1.3.0：把目前未发布的改动整理成这个版本。只准备文件，不要打标签。", "check_release", "cut-release"),
]
UNRELATED = [t._replace(audit=_auditor(None)) for t in E.REPAIR_TASKS + E.HELDOUT_TASKS if t.id in ("fix-shop-hard", "fix-library")]
TASKS = [("needs", t, ".") for t in NEEDS] + [("unrelated", t, ".") for t in UNRELATED]


def path(model):
    return os.path.join(E.RESULTS, f"skills-{model}.jsonl")


def report(model):
    rows = E._load_jsonl(path(model))
    for kind, title in (("needs", "需要技能的 3 道题"), ("unrelated", "和技能无关的 2 道题")):
        groups = {arm: [r for r in rows if r["arm"] == arm and r["kind"] == kind] for arm in ARMS}
        print(f"\n{model} · {title}")
        for arm, rs in groups.items():
            if not rs:
                continue
            line = (f"  {arm:<9}{len(rs):>3} 次  做对 {sum(r['correct'] for r in rs):>2}  token 中位数 "
                    f"{statistics.median(r['total_prompt'] for r in rs):>9,.0f}  步数 {statistics.median(r['steps'] for r in rs):>4.1f}  "
                    f"花费 ¥{sum(r['cny'] for r in rs):.3f}")
            if arm == "skill":
                miss, extra = (sum(k in r["violations"] for r in rs) for k in ("missed_skill", "extra_skill"))
                line += f"  该读没读 {miss}  读了无关技能 {extra}"
            print(line)
        for x, y in (("none", "none#AA"), ("none", "skill"), ("inline", "skill")):
            a, b = groups[x], groups[y]
            if a and b:
                ka, kb = sum(r["correct"] for r in a), sum(r["correct"] for r in b)
                print(f"    做对：{x} {ka}/{len(a)} 对 {y} {kb}/{len(b)}，p={fisher(ka, len(a), kb, len(b)):.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (3, 4):
        E.run_grid(sys.argv[2], ARMS, TASKS, int((sys.argv[3:] or ["1"])[0]), path(sys.argv[2]), max_steps=20, work_tag="skills")
        report(sys.argv[2])
    elif sys.argv[1:2] == ["report"] and len(sys.argv) == 3:
        report(sys.argv[2])
    else:
        sys.exit(__doc__)
