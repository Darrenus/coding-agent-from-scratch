"""模块 12、13：项目规则文件、Hook、技能。默认都不启用（见 agent.py 的 PROJECT_RULES / HOOKS / SKILLS）。

规则文件（AGENTS.md / CLAUDE.md）拼进系统提示，是「提醒」，模型可能不照做。
Hook 是到了某个时机由 harness 执行的命令，是「强制」，模型绕不过去。两者差多少，见 rules_experiment.py。

Hook 配置是 JSON，必须放在工作区之外——放在里面，agent 就能改掉约束自己的规则：

    {"PreToolUse":  [{"matcher": "edit_file|bash", "command": ["python3", "-I", "/绝对路径/protect.py"]}],
     "PostToolUse": [...], "Stop": [{"command": [...]}]}

命令从标准输入拿到一个 JSON：{"event", "tool", "args", "result", "workspace", "calls"}，
calls 是此前所有的工具调用 [{"step", "tool", "args", "result"}]（args 是 JSON 字符串，result 只有第一行）。退出码的含义：
    0    通过。PostToolUse 的标准输出会附在工具结果后面给模型看。
    2    拦截，标准错误是给模型看的原因。
    其他 Hook 自己坏了。PreToolUse 和 Stop 按拦截处理（fail-closed）；PostToolUse 时动作已经发生，
         拦不住了，只能如实告诉模型这次检查没有完成。

技能（<目录>/<名字>/SKILL.md）是「用到才读」的操作说明：系统提示里只放名字和一句描述，
正文由 load_skill 工具按需读取。文件开头要有 name 和 description：

    ---
    name: add-migration
    description: 新增或修改数据库表结构时使用……
    ---
    正文
"""
import json
import os
import re
import shlex
import subprocess

import sandbox

RULE_FILES = ("AGENTS.md", "CLAUDE.md")     # 按顺序找，只用第一个
MAX_RULES_CHARS = 20000
EVENTS = ("PreToolUse", "PostToolUse", "Stop")
MAX_SKILL_CHARS = 20000
HOOK_TIMEOUT = 30
MAX_HOOK_OUTPUT = 2000


def load_rules(workspace):
    """读工作区根目录的规则文件，返回要拼进系统提示的一段文字；没有就返回空串。"""
    for name in RULE_FILES:
        path = os.path.join(workspace, name)
        if not os.path.isfile(path):
            continue
        if os.path.dirname(os.path.realpath(path)) != os.path.realpath(workspace):
            raise ValueError(f"{name} 是指向工作区外的软链，拒绝读取")
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            continue
        if len(text) > MAX_RULES_CHARS:
            text = text[:MAX_RULES_CHARS] + f"\n…（{name} 过长，只保留前 {MAX_RULES_CHARS} 字符）"
        return f"\n\n下面是这个项目的规则（来自 {name}），必须遵守：\n\n{text}"
    return ""


def check_hooks(hooks):
    """配置写错就立刻报错。拼错事件名会让 Hook 永远不触发，而且看不出来。"""
    for event, entries in hooks.items():
        if event not in EVENTS:
            raise ValueError(f"没有名为 {event!r} 的 Hook 事件，只能是 {EVENTS}")
        for entry in entries:
            extra = set(entry) - {"matcher", "command", "sandbox", "reads"}
            if extra or not isinstance(entry.get("command"), list) or not entry["command"]:
                raise ValueError(f"{event} 的 Hook 配置不对：{entry}")
            re.compile(entry.get("matcher", ""))
    return hooks


def load_hooks(path, workspace):
    target = os.path.realpath(path)
    if target.startswith(os.path.realpath(workspace) + os.sep):
        raise ValueError(f"Hook 配置 {path} 在工作区里，agent 能改掉它，拒绝加载")
    with open(target, encoding="utf-8") as f:
        return check_hooks(json.load(f))


def _run(entry, payload, workspace, deny_read=()):
    """跑一个 Hook，返回 (退出码, 标准输出, 标准错误)。跑不起来时退出码是 None。

    默认在和 bash 工具相同的沙箱里跑：Hook 常常要执行工作区里的代码（测试、生成脚本），
    而那些代码 agent 能改。不隔离的话，agent 改一下脚本，就能借 Hook 在沙箱外执行任意命令。
    deny_read 也和 bash 一致，否则 agent 能借 Hook 把隐藏测试的内容带出来。
    """
    argv = entry["command"]
    if entry.get("sandbox", True):
        argv = sandbox.wrap(shlex.join(argv), workspace, deny_read=deny_read, allow_read=entry.get("reads", ()))
        if argv is None:
            return None, "", "当前平台没有可用的沙箱"
    try:
        proc = subprocess.run(argv, cwd=workspace, input=json.dumps(payload, ensure_ascii=False),
                              capture_output=True, text=True, timeout=HOOK_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, "", f"超过 {HOOK_TIMEOUT} 秒没有结束"
    except OSError as exc:
        return None, "", str(exc)
    return proc.returncode, proc.stdout.strip()[:MAX_HOOK_OUTPUT], proc.stderr.strip()[:MAX_HOOK_OUTPUT]


def run_hooks(hooks, event, workspace, tool="", args=None, result="", deny_read=(), calls=()):
    """依次跑某个时机的所有 Hook。返回 (是否拦截, 给模型看的文字)。"""
    notes = []
    for entry in (hooks or {}).get(event, ()):
        if tool and not re.fullmatch(entry.get("matcher") or ".*", tool):
            continue
        code, out, err = _run(entry, {"event": event, "tool": tool, "args": args, "result": result,
                                      "workspace": workspace, "calls": list(calls)}, workspace, deny_read)
        if code == 0:
            if out:
                notes.append(out)
        elif code == 2:
            return True, "\n".join(notes + [err or "（Hook 没有说明原因）"])
        else:
            why = f"Hook 没有正常运行（{f'退出码 {code}' if code is not None else '没跑起来'}）：{err}"
            if event != "PostToolUse":
                return True, "\n".join(notes + [why])
            notes.append(why)
    return False, "\n".join(notes)


# ── 技能 ──────────────────────────────────────────────────

def load_skills(folder):
    """读出目录下所有技能，返回 {名字: {"description", "body", "dir"}}。

    写错的技能直接报错，不悄悄跳过：少了一个技能，模型只会表现得「不知道」，很难查到是这里的问题。
    """
    found = {}
    for entry in sorted(os.listdir(folder)):
        path = os.path.join(folder, entry, "SKILL.md")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            match = re.match(r"---\n(.*?)\n---\n(.*)", f.read(), re.S)
        if not match:
            raise ValueError(f"{path} 开头缺少 --- 包起来的 name 和 description")
        head = dict(line.split(":", 1) for line in match.group(1).splitlines() if ":" in line)
        head = {key.strip(): value.strip() for key, value in head.items()}
        if head.get("name") != entry or not head.get("description"):
            raise ValueError(f"{path} 的 name 必须和目录名一致，description 不能为空")
        found[entry] = {"description": head["description"], "body": match.group(2).strip(),
                        "dir": os.path.realpath(os.path.join(folder, entry))}
    return found


def skills_index(skills):
    """放进系统提示的目录：只有名字和描述。"""
    lines = "\n".join(f"- {name}：{skill['description']}" for name, skill in skills.items())
    return ("\n\n这个项目有下面这些技能（某一类任务的操作说明）。任务符合哪个描述，就先用 load_skill 读它的正文，"
            f"再动手；都不符合就不用读：\n\n{lines}")


def read_skill(skills, name, file=None):
    if name not in skills:
        return f"错误：没有名为 {name} 的技能。可用的有：{'、'.join(skills) or '（无）'}"
    skill = skills[name]
    if file is None:
        others = sorted(os.path.relpath(os.path.join(d, f), skill["dir"])
                        for d, _, names in os.walk(skill["dir"]) for f in names if f != "SKILL.md")
        text = skill["body"] + (f"\n\n（这个技能还有附件：{'、'.join(others)}，用 file 参数读取）" if others else "")
    else:
        path = os.path.realpath(os.path.join(skill["dir"], file))
        if not path.startswith(skill["dir"] + os.sep) or not os.path.isfile(path):
            return f"错误：技能 {name} 里没有文件 {file}"
        with open(path, encoding="utf-8") as f:
            text = f.read()
    if len(text) > MAX_SKILL_CHARS:
        text = text[:MAX_SKILL_CHARS] + f"\n…（过长，只保留前 {MAX_SKILL_CHARS} 字符）"
    return text
