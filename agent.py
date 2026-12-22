"""从零手搓的 coding agent"""
import json
import os
import re
import requests
import sandbox
import subprocess
import editor
import extensions
import sys
import time
import providers

KEY_PATH = os.path.expanduser("~/.config/agent-from-scratch/env")
PROVIDER = providers.get(os.environ.get("AGENT_MODEL", providers.DEFAULT))

# 花费账本跨进程、跨天累计；预算是整个实验的总上限，不是单次运行的
LEDGER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "_ledger.jsonl")
BUDGET_CNY = 200.0

# ── 模块 10 要比较的 harness 开关 ──
REPO_MAP = True              # 是否注入仓库地图
EDIT_STRATEGIES = editor.STRATEGY_NAMES   # 编辑匹配启用哪几级（exact 永远启用）
TOOL_DESC = "detailed"       # "detailed" 写清用途 / "short" 一句话

# ── 模块 12 ── 默认都关：开了会改变系统提示或流程，和以前的实验就不可比了
PROJECT_RULES = os.environ.get("AGENT_RULES") == "1"    # 把工作区的 AGENTS.md / CLAUDE.md 拼进系统提示
HOOKS = None                 # 见 extensions.py；命令行用 AGENT_HOOKS=配置文件路径 打开
SKILLS = None                # extensions.load_skills() 的返回值；命令行用 AGENT_SKILLS=技能目录 打开
SKILLS_INLINE = False        # True = 把所有技能正文直接放进系统提示（实验里的对照组）
EXTERNAL_TOOLS = {}          # mcp_client.as_agent_tools() 的返回值；命令行用 AGENT_MCP=配置文件 打开
MAX_STOP_BLOCKS = 3          # 收尾最多被 Hook 打回几次，防止永远停不下来

MAIN_TOOLS = None      # None = 全部工具；设成集合可限制主 agent（用于消融）
MAX_HITS = 200
MAX_READ_LINES = 400
MAIN_MAX_READ_LINES = None
RANGE_READS = True
BASH_TIMEOUT = 60
MAX_BASH_OUTPUT = 8000
REQUIRE_SANDBOX = True       # 沙箱不可用时拒绝执行，而不是降级放行
READ_ONLY_TOOLS = {"read_file", "list_files", "grep"}
SUB_AGENT_STEPS = 8
MAX_DELEGATE_DEPTH = 1
# ── 模块 15（按负载分派）── 每一步调用模型前问一次策略：可以改写 messages（压缩），也可以收窄这一步的工具（逼它委派）。
# 签名：CONTEXT_POLICY(step, messages, tools, per_call) -> 这一步的工具列表（None = 不变）。只作用于主 agent。
CONTEXT_POLICY = None
HIDDEN_TESTS = None      # 工作区之外的测试目录；None 表示没有隐藏测试
TEST_RUNNER = None       # 可替代 HIDDEN_TESTS：函数(工作区) -> 测试结果文本；Polyglot 等多语言题用
DENY_READ = []           # bash 沙箱额外禁止读取的目录（比如评测集里放参考答案的地方）
BASH_ENV = {}            # bash 额外的环境变量（比如把 Go 的编译缓存挪进工作区，沙箱外的缓存目录写不了）

_depth = 0
_sub_usage = {"calls": 0, "steps": 0, "prompt": 0, "cached": 0, "completion": 0, "cny": 0.0}

WORKSPACE = os.path.realpath(os.environ.get("AGENT_WORKSPACE", "."))
assert os.path.isabs(WORKSPACE) and WORKSPACE != os.sep, f"WORKSPACE 不合法: {WORKSPACE!r}"
if os.environ.get("AGENT_HOOKS"):
    HOOKS = extensions.load_hooks(os.environ["AGENT_HOOKS"], WORKSPACE)
if os.environ.get("AGENT_SKILLS"):
    SKILLS = extensions.load_skills(os.environ["AGENT_SKILLS"])
if os.environ.get("AGENT_MCP"):
    import atexit
    import mcp_client
    with open(os.environ["AGENT_MCP"], encoding="utf-8") as f:
        _servers, EXTERNAL_TOOLS = mcp_client.connect(json.load(f))
    atexit.register(lambda: [server.close() for server in _servers])

DENY_PATTERNS = (".env", ".git/", "id_rsa", ".pem", ".key", "credential", ".netrc")

def _read_cap():
    """主 agent 和子 agent 可以有不同的读取上限。

    用来把「模型会不会主动委派」和「委派有没有用」这两个问题分开：
    勒紧主 agent 的读取能力，它就不得不派出去。
    """
    if _depth == 0 and MAIN_MAX_READ_LINES is not None:
        return MAIN_MAX_READ_LINES
    return MAX_READ_LINES

def safe_path(path):
    """解析路径，拒绝越界和敏感文件。返回绝对路径。"""
    target = os.path.realpath(os.path.join(WORKSPACE, path))

    if target != WORKSPACE and not target.startswith(WORKSPACE + os.sep):
        raise ValueError(f"拒绝：{path} 在工作目录之外")

    relative = os.path.relpath(target, WORKSPACE).lower()
    for pattern in DENY_PATTERNS:
        if pattern in relative:
            raise ValueError(f"拒绝：{relative} 看起来像敏感文件")

    return target


# ── 工具注册 ──────────────────────────────────────────────
# schema 和实现在同一处声明，定义函数就是注册它，不可能只写一半。

TOOLS = []
TOOL_REGISTRY = {}


def tool(name, description, properties, required):
    """把函数注册为工具。"""
    def decorator(fn):
        if name in TOOL_REGISTRY:
            raise ValueError(f"工具名重复：{name}")
        TOOLS.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        })
        TOOL_REGISTRY[name] = fn
        return fn
    return decorator


@tool(
    name="read_file",
    description=(
        "读取文件内容，返回带行号的文本。"
        "可以只读某个行区间（start/end，1-based，含两端）。"
        "大文件请优先用区间——整文件读取会占满上下文，而且每一轮都要重发。"
        "grep 的结果里带行号，可以直接拿来定位区间。"
    ),
    properties={
        "path": {"type": "string", "description": "文件路径"},
        "start": {"type": "integer", "description": "起始行号（1-based），省略表示从第一行"},
        "end": {"type": "integer", "description": "结束行号（含），省略表示到最后一行"},
    },
    required=["path"],
)
def read_file(path, start=None, end=None):
    """读文件，返回带行号的内容。可选行区间。"""
    if not RANGE_READS:
        start = end = None
    with open(safe_path(path), encoding="utf-8") as f:
        lines = f.read().splitlines()

    total = len(lines)
    if total == 0:
        return f"（{path} 是空文件）"

    first = max(1, start or 1)
    if first > total:
        return f"错误：{path} 共 {total} 行，start={start} 超出范围。"
    last = min(total, end or total)

    cap = _read_cap()
    note = ""
    if last - first + 1 > cap:
        last = first + cap - 1
        note = (f"\n（已截断到 {cap} 行。文件共 {total} 行，"
                f"用 start={last + 1} 继续读。）")

    body = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(first, last + 1))
    header = ""
    if first > 1 or last < total:
        header = f"（{path} 第 {first}–{last} 行，共 {total} 行）\n"
    return header + body + note


@tool(
    name="list_files",
    description="列出目录里的文件和子目录，目录名后带 /。",
    properties={"path": {"type": "string", "description": "目录路径，默认当前目录"}},
    required=[],
)
def list_files(path="."):
    """列出目录内容，目录名后面加 /。"""
    target = safe_path(path)
    names = sorted(os.listdir(target))
    return "\n".join(
        name + "/" if os.path.isdir(os.path.join(target, name)) else name
        for name in names
    )


@tool(
    name="grep",
    description=(
        "在工作目录下递归搜索正则，返回匹配的 文件:行号:内容。"
        "当你想知道某个符号、字符串或 import 出现在哪里时，"
        "优先用它，而不是把文件一个个读一遍——它便宜得多。"
    ),
    properties={
        "pattern": {"type": "string", "description": "Python 正则表达式"},
        "path": {"type": "string", "description": "搜索起点目录，默认当前目录"},
    },
    required=["pattern"],
)
def grep(pattern, path="."):
    """在目录下递归搜索正则，返回 文件:行号:内容。"""
    root = safe_path(path)
    regex = re.compile(pattern)
    hits = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.startswith("."):
                continue
            full = os.path.join(dirpath, name)
            try:
                with open(full, encoding="utf-8") as f:
                    for i, line in enumerate(f, 1):
                        if regex.search(line):
                            rel = os.path.relpath(full, WORKSPACE)
                            hits.append(f"{rel}:{i}:{line.rstrip()}")
                            if len(hits) >= MAX_HITS:
                                return "\n".join(hits) + f"\n(已截断，超过 {MAX_HITS} 条)"
            except (UnicodeDecodeError, OSError):
                continue

    return "\n".join(hits) if hits else "(无匹配)"


@tool(
    name="edit_file",
    description=(
        "编辑文件：把 old_str 替换成 new_str。"
        "old_str 应与文件内容一致（允许空白和缩进的细微差异），"
        "且必须能唯一定位——请带上足够的上下文。"
        "old_str 传空字符串表示新建文件。"
    ),
    properties={
        "path": {"type": "string", "description": "文件路径"},
        "old_str": {"type": "string", "description": "要被替换的原文"},
        "new_str": {"type": "string", "description": "替换后的新内容"},
    },
    required=["path", "old_str", "new_str"],
)
def edit_file(path, old_str, new_str):
    """SEARCH/REPLACE 编辑。匹配策略见 editor.py。"""
    target = safe_path(path)

    if old_str == "":
        if os.path.exists(target):
            return f"错误：{path} 已存在，不能用空 old_str 创建。"
        with open(target, "w", encoding="utf-8") as f:
            f.write(new_str)
        return f"已创建 {path}（{len(new_str.splitlines())} 行）"

    with open(target, encoding="utf-8") as f:
        content = f.read()

    new_content, note = editor.apply_edit(content, old_str, new_str, strategies=EDIT_STRATEGIES)
    if new_content is None:
        return f"错误：{note}"

    with open(target, "w", encoding="utf-8") as f:
        f.write(new_content)

    return f"已修改 {path}：{note}"

def _denied_reads():
    """bash 和 Hook 都不许读的目录：隐藏测试、评测集里的参考答案。"""
    return ([HIDDEN_TESTS] if HIDDEN_TESTS else []) + list(DENY_READ)


@tool(
    name="bash",
    description=(
        "在工作目录下执行 shell 命令，返回输出和退出码。"
        "命令运行在沙箱里：只能写工作目录，不能联网。"
        "改完代码一定要用它跑测试验证，不要只凭阅读就下结论。"
    ),
    properties={"command": {"type": "string", "description": "要执行的 shell 命令"}},
    required=["command"],
)
def bash(command):
    """在沙箱里执行命令。沙箱不可用时拒绝执行。"""
    argv = sandbox.wrap(command, WORKSPACE, deny_read=_denied_reads())
    if argv is None:
        if REQUIRE_SANDBOX:
            return ("错误：当前平台没有可用的沙箱，已拒绝执行命令。"
                    "（可以把 REQUIRE_SANDBOX 设为 False 放行，但命令将不受任何约束。）")
        argv = ["/bin/bash", "-c", command]

    try:
        proc = subprocess.run(
            argv, cwd=WORKSPACE, capture_output=True, text=True,
            timeout=BASH_TIMEOUT, stdin=subprocess.DEVNULL,
            env=dict(os.environ, **BASH_ENV) if BASH_ENV else None,
        )
    except subprocess.TimeoutExpired:
        return f"错误：命令超过 {BASH_TIMEOUT} 秒仍未结束，已终止。"

    parts = []
    if proc.stdout:
        parts.append(proc.stdout)
    if proc.stderr:
        parts.append("[stderr]\n" + proc.stderr)
    out = "\n".join(parts).strip() or "(无输出)"

    if len(out) > MAX_BASH_OUTPUT:
        half = MAX_BASH_OUTPUT // 2
        out = (out[:half]
               + f"\n…（输出过长，中间省略 {len(out) - MAX_BASH_OUTPUT} 字符）…\n"
               + out[-half:])

    return f"{out}\n[退出码 {proc.returncode}]"

@tool(
    name="delegate",
    description=(
        "派一个只读子 agent 去调查问题，返回它的结论。"
        "关键区别：子 agent 读过的文件内容不会进入你的上下文；"
        "而你自己读的每一个文件，全文都会留在对话历史里，并在之后的每一轮重新发送。"
        "所以凡是「要翻好几个文件才能回答」的子问题，派出去比自己逐个读便宜得多。"
        "问题要具体、自包含：子 agent 看不到你的对话。"
    ),
    properties={"question": {"type": "string", "description": "交给子 agent 的完整问题"}},
    required=["question"],
)
def delegate(question):
    """只读子 agent。轨迹用完即弃，只有结论回到主上下文。"""
    global _depth
    if _depth >= MAX_DELEGATE_DEPTH:
        return "错误：子 agent 不能再派子 agent，请自己完成这次调查。"

    _depth += 1
    try:
        # repo_map 跟随全局开关：写死 True 的话，「关掉仓库地图」那一组会经子 agent 漏回来
        out = run_agent(question, max_steps=SUB_AGENT_STEPS, verbose=False,
                        approve=always_approve, allowed_tools=READ_ONLY_TOOLS)
    finally:
        _depth -= 1

    _sub_usage["calls"] += 1
    for key in ("steps", "prompt", "cached", "completion", "cny"):
        _sub_usage[key] += out[key]

    answer = out["answer"] or "(子 agent 没有给出结论)"
    return f"{answer}\n\n[子 agent 用了 {out['steps']} 步、{out['prompt']:,} 输入 token]"

@tool(
    name="run_tests",
    description=(
        "运行隐藏的测试套件，返回每条测试通过还是失败、以及失败时的断言信息。"
        "你看不到测试源码——只能从失败信息反推代码应该满足什么行为。"
    ),
    properties={},
    required=[],
)
def run_tests():
    """在沙箱外运行工作区之外的测试，只回传结果摘要，不回传源码。"""
    if TEST_RUNNER:
        return TEST_RUNNER(WORKSPACE)
    if not HIDDEN_TESTS:
        return "错误：当前没有配置隐藏测试套件。"

    env = dict(os.environ, PYTHONPATH=WORKSPACE)
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover",
             "-s", HIDDEN_TESTS, "-t", HIDDEN_TESTS, "-v"],
            cwd=WORKSPACE, env=env, capture_output=True, text=True,
            timeout=120, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return "错误：测试超过 120 秒未结束。"

    keep_prefix = ("AssertionError", "FAIL:", "ERROR:", "Ran ", "OK", "FAILED")
    kept = [
        line for line in (proc.stdout + proc.stderr).splitlines()
        if re.match(r"^test_\w+ .*\.\.\. ", line) or line.startswith(keep_prefix)
    ]
    return "\n".join(kept) or "(没有输出)"

# 不放进 TOOLS：工具列表会原样发给模型，多一个工具，以前的实验就不可比了。只有配了技能才追加。
LOAD_SKILL = {"type": "function", "function": {
    "name": "load_skill",
    "description": "读取一个技能的正文（某一类任务的操作说明）。技能的名字和适用场景见系统提示。",
    "parameters": {"type": "object", "required": ["name"], "properties": {
        "name": {"type": "string", "description": "技能名"},
        "file": {"type": "string", "description": "技能里的附件路径，省略表示读正文"}}}}}


def _on_demand_skills():
    return bool(SKILLS) and not SKILLS_INLINE


def _find_tool(name):
    if name == "load_skill" and _on_demand_skills():
        return lambda name, file=None: extensions.read_skill(SKILLS, name, file)
    if name in EXTERNAL_TOOLS:
        return EXTERNAL_TOOLS[name][1]
    return TOOL_REGISTRY.get(name)


def _skills_prompt():
    if not SKILLS or _depth:                # 子 agent 只读、只回答问题，用不到
        return ""
    if SKILLS_INLINE:
        return "\n\n下面是这个项目各类任务的操作说明：\n\n" + "\n\n".join(
            f"# {name}（{skill['description']}）\n\n{skill['body']}" for name, skill in SKILLS.items())
    return extensions.skills_index(SKILLS)


def _hooks(event, calls, *args):
    return extensions.run_hooks(HOOKS, event, WORKSPACE, *args, deny_read=_denied_reads(), calls=calls)


def run_tool_with_hooks(name, arguments_json, approve, blocks, calls):
    """前置 Hook → 人工批准 → 执行 → 后置 Hook。没配 Hook 时和原来完全一样。"""
    args = None
    if HOOKS:
        try:
            args = json.loads(arguments_json)
        except json.JSONDecodeError:
            return run_tool(name, arguments_json)      # 参数坏了，工具不会执行，Hook 也没东西可查
        blocked, why = _hooks("PreToolUse", calls, name, args)
        if blocked:
            blocks["PreToolUse"] += 1
            return f"错误：这次操作被项目的 Hook 拦截，没有执行。{why}"
    if not approve(name, arguments_json):
        return "用户拒绝了这次操作。"
    out = run_tool(name, arguments_json)
    if HOOKS:
        blocked, note = _hooks("PostToolUse", calls, name, args, out)
        blocks["PostToolUse"] += blocked
        if note:
            out += f"\n\n[项目 Hook] {note}"
    return out


def run_tool(name, arguments_json):
    """执行一次工具调用。永远返回字符串，永远不抛异常。"""
    fn = _find_tool(name)
    if fn is None:
        return f"错误：没有名为 {name} 的工具。"
    try:
        args = json.loads(arguments_json)
    except json.JSONDecodeError as exc:
        return f"错误：工具 {name} 的参数不是合法的 JSON：{exc}。请重新发起这次调用。"
    try:
        return fn(**args)
    except Exception as exc:
        return f"错误：{type(exc).__name__}: {exc}"


# ── 模型调用 ──────────────────────────────────────────────

_keys = {}

def load_key(var):
    """从工作目录之外读 API key。按需读取：没用到的厂商不需要配 key。"""
    if var not in _keys:
        with open(KEY_PATH) as f:
            for line in f:
                if line.startswith(f"{var}="):
                    _keys[var] = line.split("=", 1)[1].strip()
                    break
            else:
                raise RuntimeError(f"在 {KEY_PATH} 里没找到 {var}")
    return _keys[var]


MAX_RETRIES = 4                # 限流、服务端错误、超时最多重试几次
RETRY_BASE_DELAY = 2.0         # 指数退避的起点（秒）：2、4、8、16
# 欠费和限流可能共用同一个状态码，只能按错误文案区分。
# 先认限流：阿里云的限流错误码叫 Throttling.RateQuota，里面也有 quota。
RATE_LIMIT_MARKERS = ("throttl", "rate limit", "ratequota", "too many requests", "并发")
BILLING_MARKERS = ("insufficient balance", "insufficient_balance", "quota", "arrear", "余额", "欠费")


class ModelCallError(RuntimeError):
    """模型调用失败，而且重试解决不了。"""


class BudgetExceeded(ModelCallError):
    """累计花费已到预算上限。"""


class ContextOverflow(ModelCallError):
    """对话超过了模型的上下文上限。重试不会好；这次运行到此为止，按「没做完」记，不当作评测出错。"""


CONTEXT_MARKERS = ("maximum context length", "context_length_exceeded", "context length exceeded")


def _is_billing_error(status, text):
    if status == 402:
        return True
    low = text.lower()
    if any(m in low for m in RATE_LIMIT_MARKERS):
        return False
    return status in (400, 403, 429) and any(m in low for m in BILLING_MARKERS)


_spent = None      # 账本总额；None 表示还没读过（测试里置 None 等于从头重读）
_ledger_offset = 0  # 账本已经读到第几个字节
_tokens_by_model = {}   # 每个模型累计用了多少 token（输入+输出），给「只许用免费额度」的模型用
FREE_MARGIN = 0.9   # 免费额度只用到九成就停：一次请求可能有几万 token，平台的计数也未必和账本完全一致

def spent_cny():
    """账本里累计花了多少钱。

    每次都从上次读到的位置接着读新增的行，而不是只在进程启动时读一次：
    主实验是 4 个进程同时跑、写同一个账本，只读一次的话每个进程只看得见
    自己花的钱，¥200 的上限实际会变成 4 × ¥200。
    只消费到最后一个换行符为止，别的进程写到一半的行留到下次再读。
    """
    global _spent, _ledger_offset, _tokens_by_model
    if _spent is None:
        _spent, _ledger_offset, _tokens_by_model = 0.0, 0, {}
    if LEDGER_PATH and os.path.exists(LEDGER_PATH):
        with open(LEDGER_PATH, "rb") as f:
            f.seek(_ledger_offset)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1
        for line in chunk[:end].splitlines():
            if line.strip():
                entry = json.loads(line)
                _spent += entry["cny"]
                _count_tokens(entry)
        _ledger_offset += end
    return _spent


def _count_tokens(entry):
    model = entry.get("model")
    if model:
        _tokens_by_model[model] = (_tokens_by_model.get(model, 0)
                                   + (entry.get("prompt") or 0) + (entry.get("completion") or 0))


def tokens_used(model):
    """账本里这个模型累计用了多少 token（含其他进程写入的）。"""
    spent_cny()
    return _tokens_by_model.get(model, 0)


def _record_spend(entry):
    global _spent
    spent_cny()
    if LEDGER_PATH:
        os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
        # 一行一次 write，配合追加模式，多个进程同时写也不会交错
        with open(LEDGER_PATH, "a") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    else:
        _spent += entry["cny"]
        _count_tokens(entry)


def call_model(messages, tools=None):
    """发一次请求，返回 (message, usage)。

    限流、5xx、超时和断连按指数退避重试；欠费和其他 4xx 立即失败——
    重试解决不了的错误，重试只是白白等待（fail-closed）。重试次数记在 usage["retries"]。

    usage 里除了厂商原样返回的字段，还有统一口径的 prompt / cached / completion / cny。
    cached 为 None 表示这家没报告缓存，不等于没命中。
    """
    if BUDGET_CNY is not None and spent_cny() >= BUDGET_CNY:
        raise BudgetExceeded(f"累计花费 ¥{spent_cny():.2f} 已到预算上限 ¥{BUDGET_CNY:.0f}，停止调用。")

    provider = PROVIDER
    if provider.free_tokens is not None:
        used = tokens_used(provider.name)
        if used >= provider.free_tokens * FREE_MARGIN:
            raise BudgetExceeded(
                f"{provider.name} 只允许用免费额度（{provider.free_tokens:,} token，用到九成就停），"
                f"账本里已用 {used:,}，停止调用。")
    payload = {"model": provider.model, "messages": messages, **(provider.extra or {})}
    if tools:
        payload["tools"] = tools
    # 自己起的模型服务没有 key（key_env=None），不发认证头
    headers = {"Authorization": f"Bearer {load_key(provider.key_env)}"} if provider.key_env else {}

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = requests.post(
                f"{provider.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=provider.timeout,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            status = response.status_code
            if status < 400:
                data = response.json()
                raw = data.get("usage") or {}
                prompt, cached, completion = providers.read_usage(raw)
                cny = providers.cost_cny(provider, prompt, cached, completion)
                _record_spend({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": provider.name,
                               "prompt": prompt, "cached": cached,
                               "completion": completion, "cny": round(cny, 6)})
                usage = dict(raw, retries=attempt, prompt=prompt, cached=cached,
                             completion=completion, cny=cny)
                return data["choices"][0]["message"], usage
            text = response.text[:300]
            if _is_billing_error(status, text):
                raise ModelCallError(f"账户欠费或额度用尽（HTTP {status}），重试没有意义：{text}")
            if status == 400 and any(m in text.lower() for m in CONTEXT_MARKERS):
                raise ContextOverflow(f"对话超过上下文上限（HTTP 400）：{text}")
            if status != 429 and status < 500:
                raise ModelCallError(f"请求本身有错（HTTP {status}），重试没有意义：{text}")
            error = f"HTTP {status}: {text}"
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BASE_DELAY * 2 ** attempt)
    raise ModelCallError(f"重试 {MAX_RETRIES} 次后仍然失败：{error}")

# ── agent 循环 ────────────────────────────────────────────

SYSTEM_PROMPT = """你是一个命令行 coding agent，工作目录就是当前目录。

一步一步来，每一步都要可验证。

需要翻阅多个文件才能回答的子问题，优先用 delegate 派给子 agent，而不是自己逐个读——
你读过的文件会一直占据上下文，子 agent 的不会。

你在无人值守地运行：不要向用户提问，不要等待确认，自己做判断并把任务做完。

任务完成后，用一句话说明你做了什么、怎么确认它是对的。"""

WRITE_TOOLS = {"edit_file","bash"}

def build_repo_map(task, max_files=12):
    """为这个任务生成一张仓库地图。失败时返回空串，不影响主流程。"""
    try:
        import repomap
        tags = repomap.scan_repo(WORKSPACE)
        if not tags:
            return ""
        edges, definers = repomap.build_graph(tags, root=WORKSPACE)
        weights = repomap.edge_weights(edges, definers)
        seed = repomap.task_personalization(task, tags, WORKSPACE)
        if not seed:
            # 任务词一个文件都没命中时，PageRank 只能退回均匀分布，排出一份看起来
            # 像样、实际与任务无关的名单。宁可不给地图（fail-closed）。
            return ""
        rank = repomap.pagerank(list(tags), weights, personalization=seed)
        return repomap.render_map(tags, rank, max_files)
    except Exception as exc:
        return f"（仓库地图生成失败：{type(exc).__name__}: {exc}）"

def interactive_approve(name, arguments_json):
    """写操作需人工确认；只读工具直接放行，避免审批疲劳。

    从 /dev/tty 读而不是 stdin——stdin 经常被重定向（heredoc、管道、文件），
    那时 input() 会直接拿到 EOF。拿不到终端就一律拒绝。
    """
    if name not in WRITE_TOOLS and name not in EXTERNAL_TOOLS:
        return True
    print(f"\n  ⚠ 准备执行 {name}")
    print(f"    {arguments_json[:500]}")
    try:
        with open("/dev/tty") as tty:
            print("    允许吗？[y/N] ", end="", flush=True)
            answer = tty.readline()
    except OSError:
        print("    拿不到终端，无法确认 → 拒绝。")
        return False
    return answer.strip().lower() in ("y", "yes")

def always_approve(name, arguments_json):
    """批量实验用：不问，直接放行。"""
    return True


# 「一句话」版工具描述，用来和详细版对照（模块 2 的实验扩展到多个模型）。
# 只换顶层 description，参数说明不动——被比较的是「讲不讲用途」，不是「参数说不说清」。
SHORT_DESCRIPTIONS = {
    "read_file": "读文件。",
    "list_files": "列目录。",
    "grep": "搜索。",
    "edit_file": "编辑文件。",
    "bash": "执行命令。",
    "delegate": "派子 agent。",
    "run_tests": "运行测试。",
}

def _with_short_description(schema):
    fn = dict(schema["function"], description=SHORT_DESCRIPTIONS[schema["function"]["name"]])
    return dict(schema, function=fn)


def run_agent(task, max_steps=10, verbose=True, approve=None, repo_map=None, allowed_tools=None,
              history=None):
    """跑一个任务。返回答案、用量，以及完整的调用轨迹。repo_map=None 表示跟随全局开关 REPO_MAP。

    history：上一次 run_agent 返回的 messages。给了就接着那段对话往下说（task 作为新的一条
    用户消息），不再重新生成 repo map。Aider 跑法的第二次机会用它。
    """
    approve = approve or interactive_approve
    if repo_map is None:
        repo_map = REPO_MAP
    if allowed_tools is None:
        allowed_tools = MAIN_TOOLS
    tools = TOOLS if allowed_tools is None else [
        t for t in TOOLS if t["function"]["name"] in allowed_tools]
    if TOOL_DESC == "short":
        tools = [_with_short_description(t) for t in tools]
    elif TOOL_DESC != "detailed":
        raise ValueError(f"TOOL_DESC 只能是 detailed 或 short，收到 {TOOL_DESC!r}")
    if _on_demand_skills() and _depth == 0:
        tools = tools + [LOAD_SKILL]
    if _depth == 0:                         # 子 agent 只读；外部工具会做什么我们不知道，所以不给它
        tools = tools + [schema for schema, _ in EXTERNAL_TOOLS.values()]
    user_content = task
    if repo_map and history is None:
        mapping = build_repo_map(task)
        if mapping:
            user_content = f"{mapping}\n\n（以上是自动生成的参考，不保证完整。）\n\n任务：{task}"
    if _depth == 0:
        for key in _sub_usage:
            _sub_usage[key] = 0
    if history is None:
        # 子 agent 只读、只回答问题，用不到改代码的规则
        rules = extensions.load_rules(WORKSPACE) if PROJECT_RULES and _depth == 0 else ""
        messages = [{"role": "system", "content": SYSTEM_PROMPT + rules + _skills_prompt()}]
    else:
        messages = list(history)
    messages.append({"role": "user", "content": user_content})
    totals = {"steps": 0, "prompt": 0, "completion": 0, "cached": 0, "retries": 0,
              "cny": 0.0, "cache_unreported": 0}
    trace = []
    per_call = []
    hook_blocks = dict.fromkeys(extensions.EVENTS, 0)

    def result(answer, exit_reason):
        return {
            "answer": answer,
            "exit_reason": exit_reason,
            "tools": [t["tool"] for t in trace],
            "trace": trace,
            "messages": messages,
            "tool_schemas": tools,          # 这次实际发给模型的工具定义，保存轨迹、做训练数据要用
            "per_call": per_call,
            "hook_blocks": hook_blocks,
            "sub_calls": _sub_usage["calls"],
            "sub_steps": _sub_usage["steps"],
            "sub_prompt": _sub_usage["prompt"],
            "sub_completion": _sub_usage["completion"],
            "sub_cached": _sub_usage["cached"],
            "sub_cny": _sub_usage["cny"],
            **totals,
        }

    for step in range(1, max_steps + 1):
        step_tools = tools
        if CONTEXT_POLICY is not None and _depth == 0:
            step_tools = CONTEXT_POLICY(step, messages, tools, per_call) or tools
        try:
            message, usage = call_model(messages, step_tools)
        except ContextOverflow:
            # 小模型在 32k 上下文里反复读文件、反复改，可能把对话撑爆。这是 agent 自己的失败，
            # 不是评测出错：结束这次运行，让评测照常跑测试、记成绩（否则这一格永远补不上）。
            return result("", "context_overflow")
        messages.append(message)

        totals["steps"] = step
        cached = usage.get("cached")
        totals["prompt"] += usage.get("prompt", 0)
        totals["completion"] += usage.get("completion", 0)
        totals["cached"] += cached or 0
        totals["cache_unreported"] += cached is None    # 这几步的 cached=0 是「不知道」
        totals["retries"] += usage.get("retries", 0)
        totals["cny"] += usage.get("cny", 0.0)
        per_call.append({
            "step": step,
            "prompt": usage.get("prompt", 0),
            "cached": cached,
            "completion": usage.get("completion", 0),
            "retries": usage.get("retries", 0),
            "cny": usage.get("cny", 0.0),
        })

        if verbose and message.get("content"):
            print(f"[{step}] {message['content']}")

        calls = message.get("tool_calls")
        if not calls:
            if HOOKS and _depth == 0 and hook_blocks["Stop"] < MAX_STOP_BLOCKS:
                blocked, why = _hooks("Stop", trace)
                if blocked:
                    hook_blocks["Stop"] += 1
                    messages.append({"role": "user", "content": f"还不能结束，项目的 Hook 检查没过：{why}"})
                    continue
            return result(message.get("content", ""), "finished")

        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            if verbose:
                print(f"[{step}] → {name}({arguments[:160]})")

            if allowed_tools is not None and name not in {t["function"]["name"] for t in tools}:
                tool_result = f"错误：子 agent 没有调用 {name} 的权限。"
            elif step_tools is not tools and name not in {t["function"]["name"] for t in step_tools}:
                tool_result = f"错误：这一步不能调用 {name}，请改用 {', '.join(t['function']['name'] for t in step_tools)}。"
            else:
                tool_result = run_tool_with_hooks(name, arguments, approve, hook_blocks, trace)

            if verbose and tool_result.startswith("错误"):
                print(f"[{step}]   ⚠ {tool_result.splitlines()[0][:100]}")

            trace.append({
                "step": step,
                "tool": name,
                "args": arguments,
                "result": tool_result.splitlines()[0][:200] if tool_result else "",
            })

            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": tool_result,
            })

    return result("", "step_limit")

if __name__ == "__main__":
    outcome = run_agent("calc.py 里的 add 函数写错了，它做的是减法。修好它，然后验证。")
    print(f"\n--- {outcome['steps']} 步 · 输入 {outcome['prompt']:,} "
          f"· 输出 {outcome['completion']:,} · 工具 {outcome['tools']} ---")