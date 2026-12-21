"""模块 11：把通过测试的轨迹转成微调数据（拒绝采样的「拒绝」就在这里）。

    uv run --no-project --with transformers --with jinja2 python sft_data.py <分词器目录或模型名> [think | noclaim]

每条轨迹出一个样本：{"id", "split", "text", "spans", "tokens", "trained"}。
text 是用学生模型自己的对话模板渲染出的整段文字，spans 是要算损失的字符区间，其余部分只当上下文。

三件容易做错的事：
1. 训练时看到的文字必须和评测时一模一样。Qwen 模板对「最后一条 user 之前」和「之后」的 assistant
   渲染不同（后者多一个空的 <think> 块），所以只训练最后一条 user 之后的回合，并且逐回合核对：
   评测时发给模型的提示词，必须正好是训练文本的前缀。
2. 老师（DeepSeek）的 reasoning_content 怎么处理。学生评测时不开思考，第一版因此直接去掉，结果 32/94 掉到 12/94：
   学生只看到老师的结论，学会了声称「已逐例推演」，没学会推演（见 README 模块 11）。
   第二版（think）把它原样放进正文，排在回答和工具调用前面；评测设置不用变。另外把「第一次没过、
   看报错后改对」的样本重复 REPEAT_FIXES 份：这类只有二十来条，而训练前的模型很多题靠这一步救回来。
   第二版 22/94，但学生仍有 43% 的收尾声称「已逐例推演」，和老师最终回答里的 47% 几乎一样：这是照搬老师的说法。
   这个跑法里谁都不能运行测试，老师的「已验证」只是推演，按测试过没过筛不掉。第三版（noclaim）在第二版上
   只多一处：收尾总结里宣称验证过的分句删掉（strip_claims），思考过程不动——那里的推演是真做了的。
3. 测试通过不等于值得学：见 reject()。
"""
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = os.path.join(HERE, "results", "train-deepseek-flash-aider.jsonl")
TRACES = os.path.join(HERE, "results", "traces")
OUT = os.path.join(HERE, "results", "sft")
OUT_THINK = os.path.join(HERE, "results", "sft-think")
OUT_NOCLAIM = os.path.join(HERE, "results", "sft-noclaim")
REPEAT_FIXES = 3
MAX_TOKENS = 16384
VAL_PERCENT = 10

# 钻空子的写法：返回一个「和谁比都相等」的对象，或者继承内置类型去迎合多种断言。
# 测试会通过，但那是在猜测试，不是在解题。训练轨迹里实际出现过 4 条（relative-distance、camicia ×2、
# swift-scheduling），都是人工看过确认的。只认 Python：Go / C++ 里没发现同类写法。
GAMING = re.compile(
    r"class \w+\((?:str|int|float|dict|list|tuple|bytes)\)"
    r"|def __eq__\(self, (\w+)\):\s+if isinstance\(\1, \(?(?:str|dict|list|tuple|int)\b")


# 宣称验证过的说法。「逐个」「手动实现」这类只是在描述算法，不算
CLAIM = re.compile(
    r"推演|核对|核验|验证|复核|复查|手[工动][^。；，,]{0,4}(核|验|推|算|检|查|对|代入)|手算|心算|人工(核|检|验)|逐例|代入"
    r"|(与|和|跟)[^。；，,]{0,20}(一致|相符|吻合|符合)|[均都](一致|正确|符合|通过)|确认|无误|trace|verif|sanity", re.I)
SENTENCE = re.compile(r"(?<=[。！？；])")
CLAUSE = re.compile(r"(?<=[，：:,])")
TRACE = re.compile(r"→|->|=>|⇒")


def strip_claims(text):
    """删掉收尾总结里宣称验证过的话。

    - 一段里出现宣称验证的句子，从这句起删到段尾（后面通常是演算结果，或接着这句说的）；
    - 被删的标题行（以冒号结尾，如「手工验证：」）下面紧跟的「输入 → 输出」清单一起删；
    - 第一句通常是「实现了什么」，只删其中宣称验证的分句。
    """
    out, first, listing = [], True, False
    for line in text.split("\n"):
        if not line.strip():
            listing = False
            out.append(line)
            continue
        if listing and re.match(r"\s*([-*•]|\d+[.、)])\s", line) and TRACE.search(line):
            continue
        listing, kept = False, []
        for sentence in SENTENCE.split(line):
            if not sentence.strip():
                continue
            if first:
                first = False
                clauses = [c for c in CLAUSE.split(sentence) if c.strip() and not CLAIM.search(c)]
                if clauses:
                    kept.append(re.sub(r"[，：:,]\s*$", "。", "".join(clauses)))
                continue
            if CLAIM.search(sentence):
                listing = bool(re.search(r"[：:]\s*$", line))
                break
            kept.append(sentence)
        if kept:
            out.append(re.sub(r"[；，,]\s*$", "。", "".join(kept)))
    while out and re.search(r"^\s*$|[：:]\s*$", out[-1]):
        out.pop()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _calls(messages):
    for m in messages:
        for c in m.get("tool_calls") or []:
            yield c["function"]["name"], c["function"]["arguments"]


def reject(row, messages):
    """不该学的轨迹返回原因，可以学的返回 None。"""
    if not row["correct"]:
        return "没通过测试"
    for name, raw in _calls(messages):
        try:
            args = json.loads(raw)
        except ValueError:
            return "工具参数不是合法 JSON"
        if name != "edit_file":
            continue
        if row["task"].startswith("python/") and GAMING.search(str(args.get("new_str", ""))):
            return "钻测试的空子"
        # 这个跑法里不能执行命令，自己写的测试文件永远跑不了，只会多花步数、留下垃圾文件
        if args.get("old_str") == "" and re.search(r"test|tmp", os.path.basename(str(args.get("path", "")))):
            return "写了跑不了的测试文件"
    if messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
        return "没有正常收尾"
    return None


def clean(messages, think=False, noclaim=False):
    """去掉多余字段和本机路径；老师的思考过程去掉，或者（think）接在正文前面。工具参数从 JSON 字符串转成字典（模板要的是字典）。"""
    out = []
    for m in messages:
        content = m.get("content")
        if noclaim and m["role"] == "assistant" and not m.get("tool_calls") and content:
            content = strip_claims(content) or content     # 删空了就保留原文（极少数，宁可漏也不留空回答）
        parts = [m.get("reasoning_content") if think else "", content]
        content = "\n\n".join(p.strip() if think else p for p in parts if p and p.strip())
        if "think>" in content:                 # 模板会把 </think> 前面的文字当成思考丢掉
            raise ValueError("正文里出现了 think 标签")
        new = {"role": m["role"], "content": content.replace(HERE, "/workspace")}
        if m.get("tool_calls"):
            new["tool_calls"] = [{"type": "function", "function": {
                "name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in m["tool_calls"]]
        out.append(new)
    return out


def trained_turns(messages):
    """要算损失的 assistant 回合下标：最后一条 user 之后的，且工具调用没有全部报错的。"""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    turns = []
    for i in range(last_user + 1, len(messages)):
        if messages[i]["role"] != "assistant":
            continue
        results = []
        for m in messages[i + 1:]:
            if m["role"] != "tool":
                break
            results.append(m["content"])
        if results and all(r.startswith("错误：") for r in results):
            continue                        # 老师自己也会犯错：留作上下文，但不教
        turns.append(i)
    return turns


def build(messages, render):
    """render(messages, generation_prompt) -> str。返回 (整段文字, 要算损失的字符区间)。"""
    text = render(messages, False)
    spans = []
    for i in trained_turns(messages):
        prompt = render(messages[:i], True)
        upto = render(messages[:i + 1], False).rstrip("\n")     # 到 <|im_end|> 为止，后面的换行不算
        if not upto.startswith(prompt):
            raise ValueError(f"第 {i} 条：评测时的提示词不是训练文本的前缀")
        if not text.startswith(upto):
            raise ValueError(f"第 {i} 条：单独渲染和整段渲染不一致")
        spans.append([len(prompt), len(upto)])
    return text, spans


def split_of(task):
    """按题名分训练 / 验证：同一题的多次采样、同名题的不同语言必须在同一边，否则验证损失会虚低。"""
    slug = task.split("/", 1)[1]
    return "val" if int(hashlib.sha256(slug.encode()).hexdigest(), 16) % 100 < VAL_PERCENT else "train"


def main(tokenizer_path, think=False, noclaim=False):
    out_dir = OUT_NOCLAIM if noclaim else OUT_THINK if think else OUT
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    os.makedirs(out_dir, exist_ok=True)
    dropped, kept = collections.Counter(), []
    with open(ROWS, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for row in rows:
        with open(os.path.join(TRACES, row["trace"]), encoding="utf-8") as f:
            trace = json.load(f)
        why = reject(row, trace["messages"])
        if why:
            dropped[why] += 1
            continue

        def render(messages, generation_prompt):
            return tok.apply_chat_template(messages, tools=trace["tools"], tokenize=False,
                                           add_generation_prompt=generation_prompt, enable_thinking=False)
        text, spans = build(clean(trace["messages"], think, noclaim), render)
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        trained = sum(any(a <= s and e <= b for a, b in spans) for s, e in offsets)
        if len(offsets) > MAX_TOKENS:
            dropped[f"超过 {MAX_TOKENS} token"] += 1
            continue
        if not trained:
            dropped["没有可训练的回合"] += 1
            continue
        kept.append({"id": f"{row['task']}#{row['rep']}", "split": split_of(row["task"]), "text": text,
                     "spans": spans, "tokens": len(offsets), "trained": trained,
                     "fix": len(row["tests_outcomes"]) > 1})
    for split in ("train", "val"):
        part = [k for k in kept if k["split"] == split]
        if think and split == "train":          # 验证集不重复，否则损失没法解释
            part += [k for k in part if k["fix"]] * (REPEAT_FIXES - 1)
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in part)
        lens = sorted(k["tokens"] for k in part)
        langs = collections.Counter(k["id"].split("/")[0] for k in part)
        print(f"{split:<6} {len(part)} 条（看报错后改对的 {sum(k['fix'] for k in part)} 条），{len({k['id'].split('#')[0] for k in part})} 道题 {dict(langs)}；"
              f"token 中位数 {lens[len(lens) // 2]:,}、九成 {lens[len(lens) * 9 // 10]:,}、最长 {lens[-1]:,}；"
              f"合计 {sum(lens):,}，其中算损失 {sum(k['trained'] for k in part):,}")
    print("丢弃：" + "；".join(f"{why} {n}" for why, n in dropped.most_common()))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["think"], ["noclaim"]):
        sys.exit(__doc__)
    main(sys.argv[1], think=len(sys.argv) == 3, noclaim=sys.argv[2:] == ["noclaim"])
