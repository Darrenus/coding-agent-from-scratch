"""模块 11：核对评测用的 vLLM 有没有把适配器用对（在 Kaggle 上运行）。

微调后分数大跌，可能是模型真的学坏了，也可能是推理引擎把适配器加载错了。
办法：用和评测同一版 vLLM、同样的精度，重算 27 条验证样本的损失，和训练时记录的比。
训练时用 4 bit 底座，这里是 fp16，所以允许差一点，但顺序和大小应当对得上。
"""
import glob
import json
import math
import os
import subprocess
import sys
import traceback

VLLM = ("0.36.0rc1.dev380+g4dbe93475", "4dbe93475803b425ffe13c73eba395571152ee62")     # 和 run_eval.py 一致
MODEL, REVISION = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
TRAINING = {"训练前": 0.6403, "第 1 轮": 0.4530, "第 3 轮": 0.4713}
OUT = "/kaggle/working/out"


def only(pattern):
    found = glob.glob(pattern, recursive=True)
    if len(found) != 1:
        sys.exit(f"{pattern} 应当正好找到一个，实际 {found}")
    return found[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    samples = []
    with open(only("/kaggle/input/**/val.jsonl"), encoding="utf-8") as f:
        for s in map(json.loads, f):
            enc = tok(s["text"], add_special_tokens=False, return_offsets_mapping=True)
            mask = [any(a <= b0 and e0 <= b for a, b in s["spans"]) for b0, e0 in enc["offset_mapping"]]
            assert sum(mask) == s["trained"], s["id"]
            samples.append((s["id"], enc["input_ids"], mask))
    longest = max(len(ids) for _, ids, _ in samples)
    # 要整段提示的概率，每次只算 1024 个 token，否则词表 24.8 万列的概率表放不下
    llm = LLM(model=MODEL, revision=REVISION, dtype="half", tensor_parallel_size=2, max_model_len=longest + 8,
              max_num_batched_tokens=1024, max_num_seqs=1, gpu_memory_utilization=0.85, language_model_only=True,
              enable_lora=True, max_lora_rank=64, enable_prefix_caching=False)
    params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1)
    found = {}
    for k, (name, expected) in enumerate(TRAINING.items()):
        lora = None if k == 0 else LoRARequest(name, k, only(f"/kaggle/input/**/adapter-epoch{name.split()[1]}"))
        outs = llm.generate([{"prompt_token_ids": ids} for _, ids, _ in samples], params, lora_request=lora)
        loss, n = 0.0, 0
        for (_, ids, mask), out in zip(samples, outs):
            assert list(out.prompt_token_ids) == list(ids)
            for i, use in enumerate(mask):
                if use:
                    loss -= out.prompt_logprobs[i][ids[i]].logprob
                    n += 1
        assert math.isfinite(loss)
        found[name] = loss / n
        print(f"核对：{name} vLLM 损失 {loss / n:.4f}，训练时记录 {expected:.4f}（{len(samples)} 条，{n} 个 token）", flush=True)
        with open(f"{OUT}/check.json", "w") as f:
            json.dump({"vllm": found, "training": TRAINING, "tokens": n}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if sys.argv[1:] != ["worker"]:
        # 装完再开新进程：vLLM 会换掉已经加载的库
        subprocess.run(f"pip install -q uv && uv pip install --system -q 'vllm=={VLLM[0]}' --torch-backend=auto "
                       f"--extra-index-url https://wheels.vllm.ai/{VLLM[1]}", shell=True, check=True)
        with open(os.path.abspath(__file__) if "__file__" in globals() else sys.argv[0], encoding="utf-8") as f:
            source = f.read()
        with open("/tmp/check_worker.py", "w", encoding="utf-8") as f:
            f.write(source)
        sys.exit(subprocess.run([sys.executable, "/tmp/check_worker.py", "worker"]).returncode)
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
