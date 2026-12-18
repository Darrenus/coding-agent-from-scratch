"""把 Aider Polyglot 评测集（225 道 Exercism 练习，6 种语言）接成本项目的修 bug 类任务。

为什么要它：模块 10 的结论受限于「题太少」——修 bug 只有 3 道自己写的题。
Polyglot 是公开、被多家用来比模型的编辑类评测，格式又和 fixtures/shop 几乎一样
（一个待补全的代码文件 + 一个测试文件），几乎不用改 agent 就能接上。

和 Aider 自己的跑法一致的地方：模型看得到题目说明和待补全的文件，**看不到测试源码**，
只能运行测试、根据失败信息改。我们用已有的 run_tests 工具实现这一点。

防作弊（这一节是整个文件最要紧的部分）：
- 每道题的 .meta/ 里放着**参考答案**。工作区只复制待补全的文件，测试、.meta、.docs 一律不复制；
  bash 沙箱还会把整个评测集目录设成不可读，免得 agent 自己 cat 到答案。
- 测试不放在工作区里，agent 改不到。每次跑测试都临时建一个目录：
  原始练习（去掉 .meta）+ 盖上 agent 改过的文件，在那里跑。复验用同一个函数。

题目本身不复制进本仓库（评测集仓库根目录没有 LICENSE 文件），
只在 reference/polyglot-benchmark 引用固定的提交，见 COMMIT。
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple, Optional

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "reference", "polyglot-benchmark")
COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"      # 2024-12-22，git clone 时的最新提交
REFERENCE = os.path.dirname(ROOT)
# 模块 11 的训练题：Exercism 官方曲目（都是 MIT 许可），固定提交，clone 到 reference/exercism-<语言>
TRAIN_COMMITS = {
    "python": "6a37e9ad0a1b7ceeb2b54a5df28fe54c6fdc4be0",
    "go": "514d499c3d7ea7e9d03fc52fbe6774cbc6a5e0b3",
    "cpp": "daca1410382af2bf13c73bb9c9487ef59b78ae96",
}
HIDDEN = {".meta", ".docs", ".approaches", ".articles"}   # 不进工作区，也不进测试目录以外的任何地方
TEST_TIMEOUT = 180

# 题目本身不能判分的，先排除，每条写明原因（由 `python3 polyglot.py` 的自检发现）：
EXCLUDED = {
    "go/counter": "已废弃的「自己写测试」题，没有可运行的测试",
    "go/ledger": "重构题：原始代码就能通过全部测试，什么都不改也判「对」",
    "go/markdown": "重构题：同上",
    "cpp/gigasecond": "测试依赖 Boost 库，本机没装",
    "cpp/meetup": "测试依赖 Boost 库，本机没装",
}

# 训练题里题目本身不能判分的（`python3 polyglot.py train` 自检发现）：
TRAIN_EXCLUDED = {
    "python/micro-blog": "参考答案用了 unicodedata.iter_graphemes，本机 Python 3.9 没有",
    "python/reverse-string-unicode-style": "同上",
}


class Exercise(NamedTuple):
    id: str                 # 例如 python/affine-cipher
    lang: str
    path: str               # 练习目录的绝对路径
    solution: tuple         # agent 要改的文件（相对路径）
    tests: tuple            # 测试文件（相对路径），工作区里没有
    example: tuple          # 参考答案（相对路径，在 .meta 下），只用于检验题目本身
    instructions: str


# 每种语言怎么跑测试、怎么从输出里数出「跑了几条、挂了几条」。
# needs：这台机器上必须有的命令；缺了就不能跑这种语言（不会自动安装）。
def _py_cmd(ex, d):
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *ex.tests]


def _go_cmd(ex, d):
    return ["go", "test", "./..."]


def _cpp_cmd(ex, d):
    # 原题用 CMake 构建，这台机器没有 cmake；Exercism 的 C++ 题只是「源文件 + catch.hpp 测试」，
    # 直接编译等价（编译选项取自各题 CMakeLists.txt 的 C++17 要求）。用系统默认的 c++：
    # macOS 上是 clang++，Kaggle 的 Linux 上是 g++。
    srcs = [f for f in os.listdir(d) if f.endswith(".cpp")]
    srcs += [os.path.join("test", f) for f in os.listdir(os.path.join(d, "test")) if f.endswith(".cpp")]
    build = "c++ -std=c++17 -DEXERCISM_RUN_ALL_TESTS -I. -Itest -o run_tests " + " ".join(srcs)
    return ["/bin/sh", "-c", f"{build} && ./run_tests"]


LANGS = {
    "python": {"needs": [], "cmd": _py_cmd},
    "go": {"needs": ["go"], "cmd": _go_cmd},
    "cpp": {"needs": ["c++"], "cmd": _cpp_cmd},
    # 下面三种要先装依赖（npm 包 / Gradle / Rust 工具链），没装就跳过。
    "javascript": {"needs": ["npm"], "cmd": None},
    "java": {"needs": ["gradle"], "cmd": None},
    "rust": {"needs": ["cargo"], "cmd": None},
}


def available_langs():
    """这台机器上能跑的语言：有测试命令、需要的程序都在。"""
    return [l for l, spec in LANGS.items()
            if spec["cmd"] and all(shutil.which(n) for n in spec["needs"])]


def _read(lang, path):
    with open(os.path.join(path, ".meta", "config.json")) as f:
        files = json.load(f)["files"]
    docs = []
    for doc in ("instructions.md", "instructions.append.md"):
        p = os.path.join(path, ".docs", doc)
        if os.path.exists(p):
            with open(p) as f:
                docs.append(f.read().strip())
    return Exercise(f"{lang}/{os.path.basename(path)}", lang, path, tuple(files["solution"]),
                    tuple(files["test"]), tuple(files.get("example", ())), "\n\n".join(docs))


def load(langs=None):
    """读出全部练习。langs 不给就是 6 种语言全部（包括本机跑不了的，方便统计）。"""
    out = []
    for lang in langs or LANGS:
        base = os.path.join(ROOT, lang, "exercises", "practice")
        if not os.path.isdir(base):
            continue
        out += [_read(lang, os.path.join(base, name)) for name in sorted(os.listdir(base))]
    return out


def _doc_key(path):
    """题目说明正文（不含各语言的附加说明），压掉空白、转小写，用来认出改了名的同一道题。"""
    p = os.path.join(path, ".docs", "instructions.md")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return " ".join(f.read().lower().split())


def load_train(langs=None):
    """训练题：Exercism 曲目里、在 Polyglot 的 6 种语言里都没出现过的练习，去掉已废弃的。

    同一道题换一种语言也算见过：Go 的 two-bucket 在测试集里，Python 的 two-bucket 就不能拿来训练，
    否则等于提前学了解法。除了按题名排除，再按题目说明正文排除一遍，防止改了名的同一道题。
    题号格式和 Polyglot 一样（python/two-fer），两边题名不重叠，所以不会撞。
    """
    test = load()
    test_slugs = {ex.id.split("/", 1)[1] for ex in test}
    test_docs = {_doc_key(ex.path) for ex in test} - {None}
    out = []
    for lang in langs or TRAIN_COMMITS:
        track = os.path.join(REFERENCE, f"exercism-{lang}")
        base = os.path.join(track, "exercises", "practice")
        if not os.path.isdir(base):
            continue
        with open(os.path.join(track, "config.json")) as f:
            status = {e["slug"]: e.get("status", "active")
                      for e in json.load(f)["exercises"]["practice"]}
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if name in test_slugs or status.get(name) == "deprecated" or _doc_key(path) in test_docs:
                continue
            out.append(_read(lang, path))
    return out


_BY_ID = {}


def get(exercise_id):
    if not _BY_ID:
        _BY_ID.update((e.id, e) for e in load())
        _BY_ID.update((e.id, e) for e in load_train())
    return _BY_ID[exercise_id]


def prompt(ex):
    files = "、".join(ex.solution)
    return (f"{ex.instructions}\n\n---\n\n请修改 {files}，实现上面的要求。"
            f"测试文件不在工作目录里，你看不到它的源码：用 run_tests 运行测试，根据失败信息修改，"
            f"直到全部通过。不要改函数名、类名和文件名。")


# Aider 跑法（照 Aider 的 benchmark/benchmark.py 和 prompts.py）：模型拿到题目说明和要改的文件，
# 不能执行任何命令（Aider 设了 suggest_shell_commands=False）；改完由评测程序跑测试，
# 没过就把完整报错发回去，再给一次机会，一共两次。
AIDER_TRIES = 2
AIDER_TOOLS = {"read_file", "list_files", "grep", "edit_file"}     # 没有 bash、run_tests、delegate


def aider_prompt(ex):
    """题目说明 + Aider 的 instructions_addendum（译成中文）+ 文件当前内容（Aider 会把文件放进对话）。"""
    intro = ""
    p = os.path.join(ex.path, ".docs", "introduction.md")
    if os.path.exists(p):                        # Aider 会把 introduction.md 放在说明前面
        with open(p) as f:
            intro = f.read().strip() + "\n\n"
    files = " ".join(ex.solution)
    contents = []
    for rel in ex.solution:
        with open(os.path.join(ex.path, rel)) as f:
            contents.append(f"{rel}\n```\n{f.read()}\n```")
    return (f"{intro}{ex.instructions}\n\n####\n\n"
            f"请根据上面的说明修改这些文件：{files}\n"
            f"不要改已有函数或类的名字，单元测试等其他代码可能会引用它们。\n"
            f"只用标准库，不要安装任何包。\n\n"
            f"文件当前的内容：\n\n" + "\n\n".join(contents))


def aider_retry_prompt(ex, result):
    """第二次机会：测试报错 + Aider 的 test_failures（译成中文）。Aider 发的是完整报错，这里截到 2 万字符。"""
    files = " ".join(ex.solution)
    return (f"{summarize(result, limit=20000)}\n\n####\n\n"
            f"上面是测试报错。\n测试是对的，不要试图修改测试。\n"
            f"修改 {files} 来解决这些错误。")


def prepare_workspace(ex, dest):
    """工作区 = 练习目录减去测试、参考答案和文档。

    「测试」不只是 config.json 里列出的 test 文件：Go 练习常把测试用例表放在 cases_test.go，
    config 里把它列为 editor（给学员看的只读文件），有的还有没列出的 *_step2_test.go、bonus_test.go。
    这些都带着期望输出，一律去掉（12-17 才发现，见 README）。同样列为 editor 的 common.go、
    interface.go 等是解答要用的类型定义，必须留着，否则编译不过。
    """
    shutil.rmtree(dest, ignore_errors=True)
    tests = {os.path.normpath(t) for t in ex.tests}

    def ignore(d, names):
        rel = os.path.relpath(d, ex.path)
        drop = set()
        for n in names:
            r = os.path.normpath(os.path.join(rel, n))
            if (rel == "." and n in HIDDEN) or r in tests or n.endswith("_test.go"):
                drop.add(n)
        return drop

    shutil.copytree(ex.path, dest, ignore=ignore)
    # 测试放在子目录的语言（C++ 的 test/、Rust 的 tests/），删掉测试后可能剩下辅助文件，保留无妨；
    # 但 C++ 的 test/ 里还有 catch.hpp，属于测试框架而不是测试，留着也不泄露答案。
    return dest


def bash_env(ex, workspace):
    """agent 在沙箱里自己编译时需要的环境变量。

    沙箱只许写工作区，而 Go 默认把编译缓存放在 ~/Library/Caches/go-build：
    试跑时 agent 每次 go build 都报 operation not permitted，Go 题的 token 是 Python 题的 5 倍。
    这是 harness 的毛病，不该算到模型头上，所以把缓存挪进工作区（跑测试时只拷答案文件，不受影响）。
    """
    if ex.lang == "go":
        return {"GOCACHE": os.path.join(workspace, ".gocache"), "GOFLAGS": "-mod=mod",
                "GOTOOLCHAIN": "local"}
    return {}


class Result(NamedTuple):
    passed: bool
    ran: int                # 跑了几条测试（编译失败时为 0，这是 agent 的错，不是复验器的错）
    failed: int
    output: str


def _count(lang, out, code):
    if lang == "python":
        p = int(m.group(1)) if (m := re.search(r"(\d+) passed", out)) else 0
        f = sum(int(x) for x in re.findall(r"(\d+) (?:failed|error)", out))
        return p + f, f
    if lang == "go":
        runs = len(re.findall(r"^=== RUN", out, re.M))
        fails = len(re.findall(r"^\s*--- FAIL", out, re.M))
        if runs == 0 and code == 0 and re.search(r"^ok\s", out, re.M):
            runs = 1                    # 没加 -v 时 go 只打一行 ok；至少证明跑过
        return runs, fails
    if lang == "cpp":
        if m := re.search(r"All tests passed \(\d+ assertions? in (\d+) test cases?\)", out):
            return int(m.group(1)), 0
        if m := re.search(r"test cases:\s*(\d+)\s*\|\s*(\d+) passed\s*\|\s*(\d+) failed", out):
            return int(m.group(1)), int(m.group(3))
        return 0, 0
    return 0, 0


def run_tests(ex, workspace):
    """临时目录 = 原始练习（去掉 .meta 等）+ 盖上工作区里的答案文件，在那里跑测试。"""
    spec = LANGS[ex.lang]
    if not spec["cmd"]:
        raise RuntimeError(f"{ex.lang} 还不能跑：需要先安装 {spec['needs']}")
    missing = [n for n in spec["needs"] if not shutil.which(n)]
    if missing:
        raise RuntimeError(f"缺少 {missing}，跑不了 {ex.id}")
    with tempfile.TemporaryDirectory(prefix="polyglot-") as tmp:
        d = os.path.join(tmp, "ex")
        shutil.copytree(ex.path, d, ignore=lambda dd, names: HIDDEN if dd == ex.path else set())
        for rel in ex.solution:
            src = os.path.join(workspace, rel)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(d, rel))
        cmd = spec["cmd"](ex, d)
        if ex.lang == "go":
            cmd = cmd[:2] + ["-v"] + cmd[2:]
        env = dict(os.environ, GOFLAGS="-mod=mod", GOTOOLCHAIN="local")
        try:
            proc = subprocess.run(cmd, cwd=d, capture_output=True, text=True, env=env,
                                  timeout=TEST_TIMEOUT, stdin=subprocess.DEVNULL)
            out, code = proc.stdout + proc.stderr, proc.returncode
        except subprocess.TimeoutExpired:
            return Result(False, 0, 0, f"测试超过 {TEST_TIMEOUT} 秒未结束（可能有死循环）。")
    ran, failed = _count(ex.lang, out, code)
    return Result(code == 0 and ran > 0 and failed == 0, ran, failed, out)


def summarize(result, limit=4000):
    """给模型看的测试输出：截掉开头的噪音，保留结尾（失败信息和统计都在结尾）。"""
    out = result.output.strip()
    head = f"{'通过' if result.passed else '没有通过'}：跑了 {result.ran} 条，失败 {result.failed} 条。\n"
    return head + (out if len(out) <= limit else "……（前面省略）\n" + out[-limit:])


def check(ex):
    """题目本身对不对：原始文件应当不通过，换成参考答案应当通过。返回 (原始, 参考答案) 两个 Result。"""
    with tempfile.TemporaryDirectory() as tmp:
        ws = prepare_workspace(ex, os.path.join(tmp, "ws"))
        stub = run_tests(ex, ws)
        for ex_file, sol in zip(_pair_examples(ex), ex.solution):
            if ex_file:
                shutil.copy(os.path.join(ex.path, ex_file), os.path.join(ws, sol))
        ref = run_tests(ex, ws)
    return stub, ref


def _pair_examples(ex):
    """参考答案和答案文件一一对应：按扩展名配对（C++ 的 .h 配 .h、.cpp 配 .cpp）。"""
    pairs = []
    for sol in ex.solution:
        ext = os.path.splitext(sol)[1]
        same = [e for e in ex.example if os.path.splitext(e)[1] == ext]
        named = [e for e in same if os.path.basename(e) == os.path.basename(sol)]
        pairs.append((named or same or [None])[0])
    return pairs


if __name__ == "__main__":
    train = sys.argv[1:2] == ["train"]
    langs = sys.argv[2 if train else 1:] or available_langs()
    excluded = TRAIN_EXCLUDED if train else EXCLUDED
    print(f"{'训练题（Exercism）' if train else f'评测集提交 {COMMIT[:7]}'}；本机能跑：{', '.join(available_langs())}")
    bad = []
    for ex in (load_train(langs) if train else load(langs)):
        if ex.id in excluded:
            print(f"- {ex.id:<40} 排除：{excluded[ex.id]}")
            continue
        stub, ref = check(ex)
        ok = (not stub.passed) and ref.passed
        print(f"{'✓' if ok else '✗'} {ex.id:<40} 原始 {stub.ran:>3} 条/挂 {stub.failed:>3}   "
              f"参考答案 {ref.ran:>3} 条/挂 {ref.failed:>3}", flush=True)
        if not ok:
            bad.append(ex.id)
    print(f"\n题目本身有问题：{len(bad)} 道" + (f"：{', '.join(bad)}" if bad else ""))
