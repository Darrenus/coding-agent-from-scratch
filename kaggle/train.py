"""模块 11：在 Kaggle 的 2×T4 上用 QLoRA 微调（在 Kaggle 上运行，不在本机跑）。

数据来自 sft_data.py，作为私有数据集挂载。两张卡各放一份 4 比特模型，各算各的样本，再把 LoRA 梯度相加。
CONFIG["smoke"] = True 时：先跑最长的几条样本量显存和速度，再训几步，最后用 vLLM 加载适配器，
确认「训练产物能被评测脚本用」——整条链路通了才值得花几小时正式训练。

T4 的三个限制决定了写法：
- 只支持 fp16：LoRA 参数保持 float32，用 GradScaler，出现 nan / inf 的那一步跳过并计数；
- 每张卡约 15GB：开梯度检查点；词表有 24.8 万，只对要算损失的位置过 lm_head，而且分块算；
- 单次最长 12 小时：每轮存一次，到 deadline 主动收尾。
"""
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

CONFIG = {
    "model": "Qwen/Qwen3.5-9B",
    "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "smoke": False,
    "epochs": 3,
    "batch": 4,                 # 每次更新用几条样本（两张卡合计）
    "lr": 1e-4,
    "warmup": 10,
    "rank": 16,
    "alpha": 32,
    "seed": 0,
    "deadline_hours": 9.0,
}
# 只在 MLP 和普通注意力上加 LoRA；线性注意力的投影层不加（vLLM 对它的 LoRA 支持不确定）
TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
OUT = "/kaggle/working/out"
START = float(os.environ.get("TRAIN_START", time.time()))


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(f"  → 退出码 {proc.returncode}\n{(proc.stdout + proc.stderr)[-2500:]}", flush=True)
    if check and proc.returncode != 0:
        sys.exit(f"命令失败：{cmd}")
    return proc


def launch():
    """外层：装依赖，用 torchrun 起两个进程；试训时最后用 vLLM 验证适配器。"""
    os.makedirs(OUT, exist_ok=True)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv; python --version; free -g | head -2", check=False)
    sh("pip install -q -U transformers peft bitsandbytes accelerate")
    # 线性注意力的 GPU 实现；没有它 transformers 会退回逐 token 的 Python 循环，慢几十倍
    sh("pip install -q flash-linear-attention", check=False)
    sh("pip list 2>/dev/null | grep -iE '^(torch|transformers|peft|bitsandbytes|flash|triton|causal)'", check=False)
    env = dict(os.environ, TRAIN_START=str(START), TOKENIZERS_PARALLELISM="false", HF_HOME="/tmp/hf",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    sh(f"HF_HOME=/tmp/hf python -c \"from huggingface_hub import snapshot_download as d; "
       f"d('{CONFIG['model']}', revision='{CONFIG['revision']}')\"")
    script = "/tmp/train_worker.py"             # Kaggle 上 __file__ 不一定可用，存一份给子进程
    with open(script, "w") as f:
        f.write(open(globals().get("__file__") or sys.argv[0]).read())
    code = subprocess.run(["torchrun", "--nproc_per_node=2", script, "worker"], env=env).returncode
    print(f"训练进程退出码 {code}", flush=True)
    if code:
        sys.exit(code)
    if CONFIG["smoke"]:
        check_adapter()


def check_adapter():
    """vLLM 能不能加载这个适配器，加载后输出是否真的变了。"""
    import urllib.request
    adapter = sorted(glob.glob(f"{OUT}/adapter-*"))[-1]
    sh("pip install -q uv && uv venv -q /tmp/v && uv pip install --python /tmp/v/bin/python -q vllm "
       "--torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly")
    log = open(f"{OUT}/vllm.log", "w")
    server = subprocess.Popen(
        ["/tmp/v/bin/vllm", "serve", CONFIG["model"], "--revision", CONFIG["revision"], "--served-model-name", "base",
         "--dtype", "half", "--tensor-parallel-size", "2", "--max-model-len", "8192", "--max-num-seqs", "2",
         "--gpu-memory-utilization", "0.92", "--language-model-only", "--enable-lora", "--max-lora-rank", "16",
         "--lora-modules", f"ft={adapter}", "--port", "8000"],
        stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, HF_HOME="/tmp/hf", PATH=f"/tmp/v/bin:{os.environ['PATH']}"))
    sample = load_data()["val"][0]
    prompt = sample["text"][:sample["spans"][0][0]]
    begin = time.time()
    while time.time() < begin + 1500:
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5).read()
            break
        except Exception:
            if server.poll() is not None:
                sys.exit(f"vLLM 退出了：{server.returncode}，见 vllm.log")
            time.sleep(10)
    else:
        sys.exit("vLLM 25 分钟没起来，见 vllm.log")
    for name in ("base", "ft"):
        body = json.dumps({"model": name, "prompt": prompt, "max_tokens": 200, "temperature": 0, "logprobs": 1}).encode()
        req = urllib.request.Request("http://localhost:8000/v1/completions", body, {"Content-Type": "application/json"})
        choice = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]
        print(f"[{name}] 前 5 个 logprob {choice['logprobs']['token_logprobs'][:5]}\n{choice['text'][:500]}\n", flush=True)
    server.terminate()


def register_attention(log=print, block=512):
    """接管普通注意力，注册成 "lowmem"。返回一个字典，记录实际用了哪种实现。

    第一次试训时，1.15 万 token 的样本走了 PyTorch 的通用实现，要一次申请「头数 × 长度²」共 8GB，显存不够。
    这里先用省显存的内核；这张卡上用不了，就按查询位置分块算，每块单独做检查点，显存只和「块 × 长度」成正比。
    每次只喂一条样本、没有填充，所以只需要因果掩码，不需要 transformers 传进来的掩码。
    """
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.checkpoint import checkpoint
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface
    state = {"mode": None}

    def one_block(q, k, v, start):
        n, total = q.shape[-2], k.shape[-2]
        score = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        future = torch.ones(n, total, dtype=torch.bool, device=q.device).triu(start + 1)
        return (score.masked_fill(future, float("-inf")).softmax(-1) @ v.float()).to(v.dtype)

    def blocks(q, k, v):
        out = []
        for a in range(0, q.shape[-2], block):
            b = min(a + block, q.shape[-2])
            out.append(checkpoint(one_block, q[..., a:b, :], k[..., :b, :], v[..., :b, :], a, use_reentrant=False))
        return torch.cat(out, dim=-2)

    def attend(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, **kwargs):
        groups = module.num_key_value_groups
        key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
        query, key = query.to(value.dtype), key.to(value.dtype)
        with torch.autocast(query.device.type, enabled=False):
            if state["mode"] is None:
                # 试探不能留下梯度记录：第一次前向在检查点里，重算时不再试探，保存的张量数会对不上
                try:
                    with torch.no_grad(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                        F.scaled_dot_product_attention(query[..., :8, :], key[..., :8, :], value[..., :8, :], is_causal=True)
                    state["mode"] = "efficient"
                except RuntimeError as exc:
                    state["mode"] = "blocks"
                    log(f"省显存内核用不了，改成分块：{str(exc)[:200]}")
            if state["mode"] == "efficient":
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            else:
                out = blocks(query, key, value)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("lowmem", attend)
    AttentionMaskInterface.register("lowmem", lambda *args, **kwargs: None)
    return state


def slim(model):
    """省显存：词嵌入（24.8 万 × 4096，约 1.9GB）放到内存里查，图像部分用不到，直接去掉。两者都不训练。"""
    import torch

    class HostEmbedding(torch.nn.Module):
        def __init__(self, old):
            super().__init__()
            self.weight = torch.nn.Parameter(old.weight.data.cpu(), requires_grad=False)

        def forward(self, ids):
            return torch.nn.functional.embedding(ids.cpu(), self.weight).to(ids.device)

    model.set_input_embeddings(HostEmbedding(model.get_input_embeddings()))
    if hasattr(model.model, "visual"):
        model.model.visual = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_data():
    data = {}
    for split in ("train", "val"):
        found = glob.glob(f"/kaggle/input/**/{split}.jsonl", recursive=True)
        if len(found) != 1:
            sys.exit(f"应当正好找到一个 {split}.jsonl，实际 {found}")
        with open(found[0], encoding="utf-8") as f:
            data[split] = [json.loads(line) for line in f]
    return data


def worker():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    logf = open(f"{OUT}/train.log", "a", buffering=1) if rank == 0 else None

    def log(msg):
        if rank == 0:
            line = f"[{(time.time() - START) / 60:6.1f} 分] {msg}"
            print(line, flush=True)
            logf.write(line + "\n")

    def total(x):
        t = torch.tensor(float(x), device=device, dtype=torch.float64)
        dist.all_reduce(t)
        return t.item()

    tok = AutoTokenizer.from_pretrained(CONFIG["model"], revision=CONFIG["revision"])

    def encode(sample):
        enc = tok(sample["text"], add_special_tokens=False, return_offsets_mapping=True)
        mask = [any(a <= s and e <= b for a, b in sample["spans"]) for s, e in enc["offset_mapping"]]
        assert sum(mask) == sample["trained"], f"{sample['id']}：和 sft_data.py 数出的 token 不一致"
        return {"id": sample["id"], "ids": enc["input_ids"], "mask": mask, "n": sum(mask)}

    data = {k: [encode(s) for s in v] for k, v in load_data().items()}
    log(f"训练 {len(data['train'])} 条，验证 {len(data['val'])} 条；配置 {json.dumps(CONFIG)}")

    attention = register_attention(log)
    model = AutoModelForImageTextToText.from_pretrained(
        CONFIG["model"], revision=CONFIG["revision"], dtype=torch.float16, device_map={"": rank},
        attn_implementation="lowmem",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    model.requires_grad_(False)
    slim(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=CONFIG["rank"], lora_alpha=CONFIG["alpha"], lora_dropout=0.0,
                                             target_modules=TARGETS))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
        dist.broadcast(p.data, 0)               # 两张卡从同一份初始参数开始
    full = model.base_model.model
    log(f"可训练参数 {sum(p.numel() for p in params):,}；加载后显存 {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    def piece(hidden, labels):
        return F.cross_entropy(full.lm_head(hidden).float(), labels, reduction="sum")

    def loss_sum(sample):
        ids = torch.tensor([sample["ids"]], device=device)
        where = torch.tensor(sample["mask"], device=device).nonzero().squeeze(1)
        with torch.autocast("cuda", dtype=torch.float16):
            hidden = full.model(input_ids=ids, use_cache=False).last_hidden_state[0, where - 1]
            labels = ids[0, where]
            return sum(checkpoint(piece, h, y, use_reentrant=False)
                       for h, y in zip(hidden.split(512), labels.split(512)))

    def evaluate(samples):
        model.eval()
        with torch.no_grad():
            got = sum(loss_sum(s).item() for s in samples[rank::world])
        model.train()
        return total(got) / sum(s["n"] for s in samples)

    def save(name):
        if rank == 0:
            model.save_pretrained(f"{OUT}/adapter-{name}")
        dist.barrier()

    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 9)      # 试训从 4096 起步，连跳 3 步降到 512 才稳
    train, val = data["train"], data["val"]
    epochs = CONFIG["epochs"]
    if CONFIG["smoke"]:
        longest = sorted(train, key=lambda s: -len(s["ids"]))
        train, val, epochs = longest[:4] + random.Random(0).sample(longest[4:], 36), val[:8], 1
    steps = epochs * (len(train) // CONFIG["batch"])
    model.train()
    # 先拿最长的一条走一遍前向和反向：显存不够就现在报错，而不是训到一半才撞上
    probe = max(train, key=lambda s: len(s["ids"]))
    scaler.scale(loss_sum(probe) / probe["n"]).backward()
    opt.zero_grad(set_to_none=True)
    log(f"最长样本 {len(probe['ids']):,} token 装得下，显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    log(f"训练前验证损失 {evaluate(val):.4f}（注意力实现：{attention['mode']}）")
    done = skipped = 0
    for epoch in range(epochs):
        order = list(range(len(train)))
        if not CONFIG["smoke"]:                 # 试训时最长的 4 条固定放第一步，先撞显存上限
            random.Random(CONFIG["seed"] + epoch).shuffle(order)
        for b in range(len(train) // CONFIG["batch"]):
            began = time.time()
            batch = [train[i] for i in order[b * CONFIG["batch"]:(b + 1) * CONFIG["batch"]]]
            tokens = sum(s["n"] for s in batch)
            lr = CONFIG["lr"] * min(1, (done + 1) / CONFIG["warmup"]) * 0.5 * (1 + math.cos(math.pi * done / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            got = 0.0
            for s in batch[rank::world]:
                loss = loss_sum(s) / tokens
                scaler.scale(loss).backward()
                got += loss.item()
            for p in params:                    # 损失已按整批 token 数归一，所以各卡梯度直接相加
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
            before = scaler.get_scale()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            done += 1
            skipped += scaler.get_scale() < before
            log(f"第 {done}/{steps} 步 损失 {total(got):.4f} 梯度 {norm:.2f} lr {lr:.1e} "
                f"最长 {max(len(s['ids']) for s in batch):,} token 用时 {time.time() - began:.0f}s "
                f"显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB 跳过 {skipped}")
            late = total(time.time() > START + CONFIG["deadline_hours"] * 3600)
            if late:
                break
        log(f"第 {epoch + 1} 轮结束，验证损失 {evaluate(val):.4f}")
        save(f"epoch{epoch + 1}")
        if late:
            log("到了截止时间，提前收尾")
            break
    log(f"训练结束，跳过 {skipped} 步")
    dist.destroy_process_group()


if __name__ == "__main__":
    worker() if sys.argv[1:] == ["worker"] else launch()
