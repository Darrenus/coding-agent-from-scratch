# 实验原始数据

每次对照实验把**每一次运行的完整记录**存在这里，而不只是汇总统计。

这么做的理由来自一次教训：模块 2 的第一版实验只打印了平均值，等到想追问
「贵的那几次工具序列长什么样」时，原始数据已经没了，只能重新花钱跑一遍。

> **你下一步想问的问题，永远不是设计实验时预想的那个问题。**
> 存储很便宜，重跑很贵。

| 文件 | 来自 | 内容 |
|---|---|---|
| `results-*.json` | `experiment.py` | 工具描述对照实验：每次运行的工具序列、步数、token |
| `edits-*.json` | `edit_experiment.py` | 编辑策略实验：每次 `edit_file` 调用的完整参数与命中的匹配策略 |
| `main10-*.jsonl`、`heldout-*.jsonl`、`polyglot-*.jsonl` | `evaluate.py` | 模块 10、11 和 Polyglot：每行一次运行 |
| `adapter-check.json` | `kaggle/check_adapter.py` | 模块 11：在评测用的 vLLM 里重算验证损失，和训练时的记录对照 |
| `rules-*.jsonl` | `rules_experiment.py` | 模块 12：`violations` 是违反了哪些规矩，`hook_blocks` 是被拦次数 |
| `skills-*.jsonl` | `skills_experiment.py` | 模块 13 |
| `mcp-*.jsonl` | `mcp_experiment.py` | 模块 14；`-pilot` 是改指标之前的试跑，不计入结论 |
| `load-main-*.jsonl`、`load-pilot-*.jsonl` | `load_experiment.py` | 模块 15：每行一次运行，分数是原始判分；`-pilot` 只用来定门槛，不计入结论 |
| `load-fixed-*.jsonl` | `load_experiment.py fix` | 模块 15 的修正分（事后分析）：和 `load-main-*` 逐行对应，`renamed` 列出改了哪些写法 |
| `void/` | — | 作废的数据和原因 |

README 里引用的每个数字都能从这些文件重新算出来。
