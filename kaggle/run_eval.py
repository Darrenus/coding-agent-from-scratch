"""模块 11：在 Kaggle 的 2×T4 上用 vLLM 起开源模型，用 Aider 跑法跑 Polyglot（在 Kaggle 上运行，不在本机跑）。

和 pilot.py 的区别：装 Go、C++ 用系统的 g++、先自检题目；把题目分成 SHARDS 份并行跑
（vLLM 能同时处理多个请求，单个请求只有约 18 token/s）；到 DEADLINE 无论跑到哪都收尾，
把已有结果存进 /kaggle/working/out（Kaggle 单次最长 12 小时，超时会丢掉输出）。
结果是可续跑的：下次带上上次的结果文件，已完成的格子会跳过。
"""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

# ── 这一次跑什么（推送前改这里）────────────────────────────────
CONFIG = {
    "model": "Qwen/Qwen3.5-9B",
    "served": "qwen3.5-9b",           # 必须和 providers.py 里的名字一致
    "langs": "python,go,cpp",
    "reps": 1,
    "shards": 6,
    "max_model_len": 32768,
    # 训练前后必须用同一版 agent。基线是 a7ad3fe 跑的；23ca73f 的 agent 代码和它相同，只多了微调后模型的配置
    "repo_commit": "23ca73f",
    # vLLM 也要锁：每晚版一天就变了 31 个提交，不锁的话训练前后连推理引擎都不同。这是基线那次装到的版本
    "vllm": ("0.36.0rc1.dev380+g4dbe93475", "4dbe93475803b425ffe13c73eba395571152ee62"),
    # 基线是 None。轮次都按验证损失选，没有看评测分数：
    #   第一版数据（去掉老师的思考）用第 1 轮：0.4530 / 0.4552 / 0.4713，结果在 polyglot-qwen3.5-9b-ft-aider.jsonl
    #   第二版数据（保留思考）用第 2 轮：0.7291 / 0.7199 / 0.7261，跑完改名为 polyglot-qwen3.5-9b-ft-think-aider.jsonl
    # 两版的验证集不同，损失不能互相比。名字不变，因为锁定的 agent 版本里只登记了这一个
    "lora": {"name": "qwen3.5-9b-ft", "path": "/kaggle/input/**/adapter-epoch2"},
    # None = 跑全部题。给出每种语言抽几道时，用固定种子随机抽题重跑，结果写到 …-aider-rerun.jsonl：
    #   {"python": 17, "go": 18, "cpp": 12, "seed": 20261223} 是训练前模型的重跑（lora 设为 None），量同一模型两次之间的波动
    "sample": None,
    "deadline_hours": 10.5,
}
# ────────────────────────────────────────────────────────────

OUT = "/kaggle/working/out"
WORK = "/tmp/w"
REPO = "https://github.com/Darrenus/coding-agent-from-scratch.git"
BENCH = "https://github.com/Aider-AI/polyglot-benchmark.git"
BENCH_COMMIT = "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f"
GO_URL = "https://go.dev/dl/go1.27.0.linux-amd64.tar.gz"   # 和本机同一版本
START = time.time()
DEADLINE = START + CONFIG["deadline_hours"] * 3600

os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
LOG = open(os.path.join(OUT, "run.log"), "a", buffering=1)
ENV = dict(os.environ, HF_HOME="/tmp/hf", PATH=f"/tmp/go/bin:{os.environ['PATH']}",
           GOPATH="/tmp/gopath", GOCACHE="/tmp/gocache")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")


def sh(cmd, check=True, timeout=None):
    log(f"$ {cmd}")
    started = time.time()
    try:
        proc = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=ENV, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"  → 超时（{timeout}s）")
        if check:
            finish(f"命令超时：{cmd}")
        return None
    log(f"  → 退出码 {proc.returncode}，用时 {time.time() - started:.0f}s\n{(proc.stdout + proc.stderr)[-3000:]}")
    if check and proc.returncode != 0:
        finish(f"命令失败：{cmd}")
    return proc


def finish(reason):
    log(f"结束：{reason}（总用时 {(time.time() - START) / 3600:.2f} 小时）")
    if os.path.exists("/tmp/vllm.log"):
        shutil.copy("/tmp/vllm.log", OUT)
    results = os.path.join(WORK, "agent-from-scratch", "results")
    if os.path.isdir(results):
        for name in os.listdir(results):
            if name.endswith((".jsonl", ".log")) and "_ledger" not in name and CONFIG["served"] in name:
                shutil.copy(os.path.join(results, name), OUT)
        traces = os.path.join(results, "traces")
        if os.path.isdir(traces):
            shutil.copytree(traces, os.path.join(OUT, "traces"), dirs_exist_ok=True)
    with open(os.path.join(OUT, "config.json"), "w") as f:
        json.dump(CONFIG, f, ensure_ascii=False, indent=1)
    LOG.close()
    sys.exit(0)


def ready():
    try:
        urllib.request.urlopen("http://localhost:8000/v1/models", timeout=10).read()
        return True
    except Exception:
        return False


log(f"配置：{json.dumps(CONFIG, ensure_ascii=False)}")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; c++ --version | head -1; python --version", check=False)

# 1. vLLM（Qwen3.5 需要主分支，用 nightly 轮子），装完马上后台起服务
sh(f"pip install -q uv && uv pip install --system -q 'vllm=={CONFIG['vllm'][0]}' --torch-backend=auto "
   f"--extra-index-url https://wheels.vllm.ai/{CONFIG['vllm'][1]}")
sh("pip list 2>/dev/null | grep -iE '^(vllm|torch|transformers) '", check=False)
serve = (f"vllm serve {CONFIG['model']} --served-model-name {CONFIG['served']} --dtype half "
         f"--tensor-parallel-size 2 --max-model-len {CONFIG['max_model_len']} --gpu-memory-utilization 0.92 "
         f"--max-num-seqs {max(CONFIG['shards'], 2)} --language-model-only "
         f"--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --port 8000")
if CONFIG["lora"]:
    found = glob.glob(CONFIG["lora"]["path"], recursive=True)     # 训练那次运行的输出，挂载路径带用户名，用通配
    if len(found) != 1:
        finish(f"应当正好找到一个适配器，实际 {found}")
    CONFIG["lora"]["path"] = found[0]
    serve += f" --enable-lora --max-lora-rank 64 --lora-modules {CONFIG['lora']['name']}={CONFIG['lora']['path']}"
log(f"$ {serve} （后台）")
server = subprocess.Popen(serve + " > /tmp/vllm.log 2>&1", shell=True, env=ENV)

# 2. 等服务的同时：Go、本仓库、评测集、自检题目（原始文件不过、参考答案能过）
sh(f"curl -sSL {GO_URL} | tar -xz -C /tmp && go version")
sh(f"git clone -q {REPO} {WORK}/agent-from-scratch && cd {WORK}/agent-from-scratch && "
   f"git checkout -q {CONFIG['repo_commit']} && git log --oneline -1")
sh(f"git clone -q {BENCH} {WORK}/reference/polyglot-benchmark && "
   f"git -C {WORK}/reference/polyglot-benchmark checkout -q {BENCH_COMMIT}")
sh(f"pip install -q -r {WORK}/agent-from-scratch/requirements.txt", check=False)
for prev in ("/kaggle/input",):                      # 续跑：上次的结果文件放进 results/ 就会被跳过
    if os.path.isdir(prev):
        for root, _, files in os.walk(prev):
            for name in files:
                if name.startswith("polyglot-") and name.endswith(".jsonl") and CONFIG["served"] in name:
                    shutil.copy(os.path.join(root, name), f"{WORK}/agent-from-scratch/results/")
                    log(f"续跑：带上了 {name}")
check = sh(f"cd {WORK}/agent-from-scratch && python -W ignore polyglot.py {CONFIG['langs'].replace(',', ' ')}",
           check=False, timeout=1800)
if check is None or "题目本身有问题：0 道" not in check.stdout:
    finish("题目自检没过（工具链问题？），见上面的输出")

while not ready():
    if server.poll() is not None:
        finish(f"vLLM 退出了，退出码 {server.returncode}，见 vllm.log")
    if time.time() > START + 3600:
        finish("一小时内模型服务没起来，见 vllm.log")
    time.sleep(15)
log("模型服务已就绪")

# 3. 分片并行跑
model_name = CONFIG["lora"]["name"] if CONFIG["lora"] else CONFIG["served"]
n = CONFIG["shards"]
procs = []
if CONFIG["sample"]:
    # 6 个进程从同一个队列领题，谁空谁领：固定分片会让一份拖到最后，别的闲着
    seed = CONFIG["sample"]["seed"]
    counts = {k: v for k, v in CONFIG["sample"].items() if k != "seed"}
    runner = f'''
import os, random, sys
import evaluate
slot = sys.argv[1]
rng = random.Random({seed})
tasks = {{t.id: t for t in evaluate.polyglot_tasks({list(counts)}, "aider")}}
picked = [i for lang, n in {counts}.items() for i in rng.sample(sorted(t for t in tasks if t.startswith(lang + "/")), n)]
rng.shuffle(picked)
path = evaluate._polyglot_path("{model_name}", "aider-rerun")
os.makedirs("/tmp/claims", exist_ok=True)
for i in picked:
    try:
        os.close(os.open("/tmp/claims/" + i.replace("/", "__"), os.O_CREAT | os.O_EXCL))   # 建得出文件才算领到
    except FileExistsError:
        continue
    evaluate.run_grid("{model_name}", {{"default": {{}}}}, [("polyglot", tasks[i], ".")], 1, path, 20,
                      protocol="aider", work_tag="rerun" + slot)
'''
    with open(f"{WORK}/agent-from-scratch/rerun.py", "w", encoding="utf-8") as f:
        f.write(runner)
for k in range(1, n + 1):
    cmd = (f"cd {WORK}/agent-from-scratch && python -W ignore -u evaluate.py polyglot {model_name} "
           f"{CONFIG['langs']} --aider --reps {CONFIG['reps']} --shard {k}/{n} "
           f"> results/polyglot-{model_name}-shard{k}.log 2>&1")
    if CONFIG["sample"]:
        cmd = (f"cd {WORK}/agent-from-scratch && python -W ignore -u rerun.py {k} "
               f"> results/polyglot-{model_name}-rerun{k}.log 2>&1")
    # 各自一个进程组：到截止时间要连同 shell 下面的 python 一起停掉
    procs.append(subprocess.Popen(cmd, shell=True, env=ENV, start_new_session=True))
    log(f"第 {k}/{n} 份已开始")
while any(p.poll() is None for p in procs):
    if time.time() > DEADLINE:
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        log("到了截止时间，停下所有分片（已完成的格子都已写入结果文件）")
        break
    time.sleep(60)
sh(f"cd {WORK}/agent-from-scratch && python -W ignore evaluate.py polyglot-report {model_name} "
   f"{'aider-rerun' if CONFIG['sample'] else 'aider'}", check=False)
sh("grep -E 'generation throughput' /tmp/vllm.log | tail -2", check=False)
finish("完成")
