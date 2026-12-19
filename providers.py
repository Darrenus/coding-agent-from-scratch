"""模型厂商配置：接口地址、模型名、key、单价，以及各家用量字段的差异。

这几家都提供 OpenAI 兼容的 /chat/completions，所以主循环不需要知道在和谁说话。
真正的差异藏在两处，而且两处出错都不会报错，只会让数字悄悄变错：

1. 缓存命中的字段名各家不同。读错了，「未缓存输入」和花费都会算错。
2. 单价和计价规则不同（DeepSeek 分高峰/非高峰）。

单价来自各家官方价格页（DeepSeek 2026-11-27、通义新加坡 2026-11-28 读取），
单位统一为 元 / 百万 token。免费额度不计入——账本记的是「如果付费要花多少」，宁可高估。
"""
import os
from datetime import datetime, timezone
from typing import NamedTuple, Optional, Tuple

USD_CNY = 7.2      # DeepSeek 按美元标价；汇率取整，误差远小于实验噪声


class Price(NamedTuple):
    miss: float        # 输入，未命中缓存
    hit: float         # 输入，命中缓存
    out: float         # 输出


class Provider(NamedTuple):
    name: str                      # 实验里用的名字
    base_url: str
    model: str                     # 发给接口的模型 ID
    key_env: str                   # env 文件里 key 的变量名
    price: Price                   # 高峰价（没有分时的厂商就是唯一价格）
    off_peak: Optional[Price] = None
    verified: bool = False         # 是否已经真实调通过一次（试跑后改成 True）
    # None = 允许付费。整数 = 只许用平台赠送的这么多 token（输入+输出，按账本累计），
    # 到了就由代码拒绝调用。不能只靠平台的「用完即停」：没有免费额度的模型根本没有这个开关，
    # 而且开关要约 30 分钟才生效——2026-12-03 qwen-flash 就这样被扣了约 ¥0.8。
    free_tokens: Optional[int] = None
    extra: Optional[dict] = None   # 每次请求额外带上的参数（比如关掉思考模式、采样参数）
    timeout: int = 120             # 单次请求最多等几秒；T4 上生成慢，本地模型要放宽


def _usd(miss, hit, out):
    return Price(miss * USD_CNY, hit * USD_CNY, out * USD_CNY)


_DEEPSEEK = "https://api.deepseek.com/v1"
_ZHIPU = "https://open.bigmodel.cn/api/paas/v4"
# 阿里云国际站（alibabacloud.com）的新加坡地域。key 按地域发放、不能混用：
# 国际站的 key 只能打新加坡地址，打北京地址（dashscope.aliyuncs.com）会报 key 无效。
_DASHSCOPE = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
_LOCAL = os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1")
_QWEN_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False},
                  "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0}

# 同一家内比较（deepseek-flash 对 v4-pro）看「模型强弱」的影响，
# 同一档跨家比较（三家的弱模型）看「厂商」的影响。
PROVIDERS = {p.name: p for p in [
    # DeepSeek
    Provider("deepseek-flash", _DEEPSEEK, "deepseek-flash", "DEEPSEEK_API_KEY",
             _usd(0.30, 0.006, 1.20), off_peak=_usd(0.15, 0.003, 0.60), verified=True),
    Provider("deepseek-v4-pro", _DEEPSEEK, "deepseek-v4-pro", "DEEPSEEK_API_KEY",
             _usd(1.32, 0.044, 3.96), off_peak=_usd(0.66, 0.022, 1.98), verified=True),
    # 通义（Model Studio 新加坡地域，美元标价，≤256K 档；隐式缓存命中按输入价 20% 计）
    Provider("qwen-flash", _DASHSCOPE, "qwen-flash", "DASHSCOPE_API_KEY",
             _usd(0.05, 0.01, 0.40), verified=True, free_tokens=0),      # 没有免费额度 → 不再调用
    # 价格页标了限时 8 折，这里按原价记——宁可高估
    # 免费额度 100 万；主实验 44 次后账本已记 96.8 万（单次调用可上万，90% 闸门挡不住最后一次的超出部分）。
    # 剩下的额度不值得冒险，2026-12-03 起退役：上限改成 0，代码不再调用。
    Provider("qwen3.7-plus", _DASHSCOPE, "qwen3.7-plus", "DASHSCOPE_API_KEY",
             _usd(0.40, 0.08, 1.60), verified=True, free_tokens=0),
    # 智谱。用户规定：赠送的资源包不许用完，也绝不能产生付费。
    # glm-4.7-flash 价格页标「免费」，理论上不扣任何资源包。但没验证过之前先当它会扣
    # 「所有按 tokens 计费的基础模型」那个 200 万的通用包：上限设 100 万（代码到 90 万就停），
    # 最坏也只用掉通用包的 45%。试跑后确认资源包余额没变，再改成 None。
    Provider("glm-4.7-flash", _ZHIPU, "glm-4.7-flash", "ZHIPU_API_KEY",
             Price(0, 0, 0), free_tokens=1_000_000),
    # 有 1500 万 token 的专属赠送包（2027-01-03 到期；试跑后用户核实确实扣的是这个包）。代码到 1350 万就停；
    # 180 次预计 600–800 万。单价按 Z.ai 国际站 $0.15/$0.50 估，只用于账本，赠送包内实际不收费。
    Provider("glm-5.3-flash", _ZHIPU, "glm-5.3-flash", "ZHIPU_API_KEY",
             _usd(0.15, 0.03, 0.50), verified=True, free_tokens=15_000_000),
    # 模块 11：在 Kaggle GPU 上用 vLLM 起的开源模型，OpenAI 兼容接口，和评测程序在同一台机器上，不花钱。
    # 不开思考模式：输出短得多，T4 上跑得动；微调数据也不含思考过程。采样参数按模型卡的非思考模式，
    # 但 presence_penalty 取 0——它惩罚重复出现的词，写代码时变量名本来就要反复出现。
    Provider("qwen3.5-9b", _LOCAL, "qwen3.5-9b", None, Price(0, 0, 0),
             extra=_QWEN_NO_THINK, timeout=900),
    Provider("qwen3.5-9b-ft", _LOCAL, "qwen3.5-9b-ft", None, Price(0, 0, 0),
             extra=_QWEN_NO_THINK, timeout=900),
]}

# 2026-12-03 调整：用户只允许阿里云用免费额度，通义强模型补不齐 180 次，
# 改成「三家弱模型 + DeepSeek 强模型」。qwen-flash 保留已经跑完的约 3 轮数据。
# 同日再调整：glm-4.7-flash 平台过载（1305），换成 glm-5.3-flash（扣它的 1500 万专属包，已核实）。
MAIN = ("deepseek-flash", "deepseek-v4-pro", "qwen-flash", "glm-5.3-flash")
DEFAULT = "deepseek-flash"


def get(name):
    if name not in PROVIDERS:
        raise KeyError(f"没有名为 {name!r} 的模型配置；可选：{', '.join(PROVIDERS)}")
    return PROVIDERS[name]


def is_deepseek_peak(when=None):
    """DeepSeek 高峰：周一到周五 UTC 01:00–04:00 和 06:00–10:00。

    不处理中国法定节假日——节假日当天会被按高峰计价，算多不算少。
    """
    when = (when or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if when.weekday() >= 5:
        return False
    return 1 <= when.hour < 4 or 6 <= when.hour < 10


def price_at(provider, when=None):
    if provider.off_peak is None:
        return provider.price
    return provider.price if is_deepseek_peak(when) else provider.off_peak


def read_usage(usage):
    """把各家的 usage 统一成 (输入, 缓存命中, 输出)。

    缓存字段不存在时返回 None 而不是 0：「没命中」和「这家不报告」是两回事，
    混成 0 会让「未缓存输入」看起来等于全部输入，读表的人分不出是哪一种。
    """
    prompt = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    if "prompt_cache_hit_tokens" in usage:                          # DeepSeek
        cached = usage["prompt_cache_hit_tokens"]
    elif isinstance(usage.get("prompt_tokens_details"), dict) and \
            "cached_tokens" in usage["prompt_tokens_details"]:      # OpenAI 兼容
        cached = usage["prompt_tokens_details"]["cached_tokens"]
    elif "cached_tokens" in usage:                                  # 少数厂商放在顶层
        cached = usage["cached_tokens"]
    else:
        cached = None
    return prompt, cached, completion


def cost_cny(provider, prompt, cached, completion, when=None):
    """这一次调用花了多少钱。缓存字段缺失时按全部未命中算——宁可高估。"""
    p = price_at(provider, when)
    hit = cached or 0
    return ((prompt - hit) * p.miss + hit * p.hit + completion * p.out) / 1e6
