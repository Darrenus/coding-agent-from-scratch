"""模块 11 第 2 步：Kaggle 基础设施先导（在 Kaggle 的 2×T4 上运行，不在本机跑）。

要回答的只有一个问题：在免费 T4 上，用 vLLM 起 Qwen3.5-9B，本项目的 harness 能不能用 Aider 跑法
把 Polyglot 题完整跑通——工具调用能被正确解析、测试能跑、结果和轨迹能存下来。

步骤：装 vLLM → 起模型服务 → 直接发一次带工具的请求看原始返回 → clone 本仓库和评测集 →
每种语言取前几道题跑 Aider 跑法 → 把结果、轨迹、服务日志放进 /kaggle/working/out 供下载。
任何一步失败都把已有的日志留下再退出，方便在本机看原因。
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

OUT = "/kaggle/working/out"
WORK = "/tmp/w"
MODEL = os.environ.get("PILOT_MODEL", "Qwen/Qwen3.5-9B")
SERVED = os.environ.get("PILOT_SERVED", "qwen3.5-9b")
LANGS = os.environ.get("PILOT_LANGS", "python")
LIMIT = os.environ.get("PILOT_LIMIT", "6")
REPO = "https://github.com/Darrenus/coding-agent-from-scratch.git"
BENCH = "https://github.com/Aider-AI/polyglot-benchmark.git"
BENCH_COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"

os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
LOG = open(os.path.join(OUT, "pilot.log"), "a", buffering=1)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def sh(cmd, check=True, **kw):
    log(f"$ {cmd}")
    started = time.time()
    try:
        proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, **kw)
    except subprocess.TimeoutExpired:
        log(f"  → 超时（{kw.get('timeout')}s）")
        if check:
            finish(f"命令超时：{cmd}")
        return None
    tail = (proc.stdout + proc.stderr)[-3000:]
    log(f"  → 退出码 {proc.returncode}，用时 {time.time() - started:.0f}s\n{tail}")
    if check and proc.returncode != 0:
        finish(f"命令失败：{cmd}")
    return proc


def finish(reason):
    log(f"结束：{reason}")
    for src in ("/tmp/vllm.log",):
        if os.path.exists(src):
            shutil.copy(src, OUT)
    results = os.path.join(WORK, "agent-from-scratch", "results")
    if os.path.isdir(results):
        for name in os.listdir(results):
            if name.endswith((".jsonl", ".log")) and "_ledger" not in name:
                shutil.copy(os.path.join(results, name), OUT)
        traces = os.path.join(results, "traces")
        if os.path.isdir(traces):
            shutil.copytree(traces, os.path.join(OUT, "traces"), dirs_exist_ok=True)
    LOG.close()
    sys.exit(0)


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def post(url, body, timeout=600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


# 1. 机器情况
sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv", check=False)
sh("python --version; df -h /tmp /kaggle/working | tail -2; free -g | head -2", check=False)

# 2. 装 vLLM。Qwen3.5 要 vLLM 主分支（模型卡写明），用官方 nightly 轮子。
sh("pip install -q uv")
sh("uv pip install --system -q vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly")
sh("python -c 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)'", check=False)

# 3. 起模型服务。T4 不支持 bf16，用 fp16；9B 的 fp16 权重约 18GB，一张卡放不下，两张卡张量并行。
#    不加载视觉部分（--language-model-only），省显存。上下文 32k 足够 Aider 跑法两次机会的对话。
#    --max-num-seqs 8：默认同时服务 256 个请求，但 Qwen3.5 的线性注意力层每个请求要一块状态缓存，
#    T4 上只放得下 204 块，第一次先导就死在这里。评测一次只跑一个 agent，8 绰绰有余。
env = dict(os.environ, HF_HOME="/tmp/hf", VLLM_LOGGING_LEVEL="INFO")
serve = (f"vllm serve {MODEL} --served-model-name {SERVED} --dtype half --tensor-parallel-size 2 "
         f"--max-model-len 32768 --gpu-memory-utilization 0.92 --max-num-seqs 8 --language-model-only "
         f"--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --port 8000")
log(f"$ {serve} （后台）")
server = subprocess.Popen(serve + " > /tmp/vllm.log 2>&1", shell=True, env=env)
deadline = time.time() + 45 * 60          # 下载约 18GB + 编译，给足时间
while time.time() < deadline:
    if server.poll() is not None:
        finish(f"vLLM 退出了，退出码 {server.returncode}，见 vllm.log")
    try:
        get("http://localhost:8000/v1/models")
        break
    except Exception:
        time.sleep(15)
else:
    finish("45 分钟内模型服务没起来，见 vllm.log")
log("模型服务已就绪")

# 4. 直接发一次带工具的请求，看原始返回：工具调用有没有被解析成 tool_calls
tool = {"type": "function", "function": {
    "name": "read_file", "description": "读一个文件",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
try:
    started = time.time()
    reply = post("http://localhost:8000/v1/chat/completions", {
        "model": SERVED, "messages": [{"role": "user", "content": "读一下 main.py 的内容"}],
        "tools": [tool], "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7})
    log(f"工具调用测试（{time.time() - started:.1f}s）：{json.dumps(reply, ensure_ascii=False)[:1500]}")
except Exception as exc:
    log(f"工具调用测试失败：{type(exc).__name__}: {exc}")

# 5. 本仓库 + 评测集（固定提交），目录结构和本机一样：reference/ 和 agent-from-scratch/ 并列
sh(f"git clone -q {REPO} {WORK}/agent-from-scratch")
sh(f"git clone -q {BENCH} {WORK}/reference/polyglot-benchmark && "
   f"git -C {WORK}/reference/polyglot-benchmark checkout -q {BENCH_COMMIT}")
sh(f"pip install -q -r {WORK}/agent-from-scratch/requirements.txt", check=False)
sh(f"cd {WORK}/agent-from-scratch && git log --oneline -1")

# 6. 跑 Aider 跑法（agent 不执行命令，不需要 macOS 沙箱）。每种语言取前 LIMIT 道。
started = time.time()
sh(f"cd {WORK}/agent-from-scratch && python -W ignore -u evaluate.py polyglot {SERVED} {LANGS} {LIMIT} --aider",
   check=False, timeout=4 * 3600)
log(f"评测用时 {time.time() - started:.0f}s")
sh("grep -E 'Avg prompt throughput|generation throughput' /tmp/vllm.log | tail -3", check=False)
finish("完成")
