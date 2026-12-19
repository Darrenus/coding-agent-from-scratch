# 项目说明（给在这个仓库里干活的 agent 看）

从零手写的命令行 coding agent，加一套带底噪的评测。不用任何 agent 框架。

## 命令

- 全部单元测试（不调模型、不花钱）：`python3 -W ignore -m unittest discover -p "test_*.py"`
- 自检评测题：`python3 polyglot.py`，训练题 `python3 polyglot.py train`
- 跑评测会花钱：`evaluate.py` 和 `*_experiment.py` 的 run 类命令，跑之前先说清预算并得到同意

## 结构

- `agent.py` 主循环和工具；`editor.py` 编辑匹配；`repomap.py` 仓库地图；`sandbox.py` macOS 沙箱
- `extensions.py` 规则文件、Hook、技能；`mcp_client.py` MCP 客户端；`hooks/` 实验用的 Hook 脚本
- `evaluate.py` 评测框架；`polyglot.py` 公开评测集；`sft_data.py`、`kaggle/` 微调
- `results/*.jsonl` 是原始数据，README 里的每个数字都从这里来

## 规则

- 新功能默认关闭。默认行为一变，就和以前的实验不可比。
- README.md 和 README.en.md 要一起改，数字要能从 `results/` 重新算出来；没测过的不写成结论。
- 工具永远返回字符串，不抛异常；安全检查出错时按「拒绝」处理。
- 工作区里的代码 agent 可能改过，harness 要运行它时必须进沙箱。
- 实验的工作区必须在仓库外面，bash 禁读仓库（`evaluate.ISOLATED`）。新实验先试跑，再翻轨迹确认没有人走出工作区。
- 测试不能读真实密钥，也不能往 `results/` 写文件。
- 不许提交：`results/traces/`、`results/sft/`、任何密钥、Kaggle 用户名、本机绝对路径。
- `fixtures/` 里的 bug 是故意埋的，不要修。
