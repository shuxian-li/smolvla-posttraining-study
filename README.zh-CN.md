# SmolVLA 中英文指令后训练与仿真评测

[English README](README.md)

这个项目从预训练 SmolVLA 出发，在 LIBERO Object 的三个抓放任务上研究中英文指令判断、规范改写和动作策略适配。主线先做语言后训练，再训练动作专家，最后追加中译英改写并在同一共享模型上串联评测。DPO 从另一个 B17 节点独立分支，用于语言对照研究。

| 实验 | 已验证结果 |
| --- | --- |
| 语言 SFT | 自建开发集判断保持 **84/84**，中文改写保义从 **0/24** 提升到 **21/24**。 |
| 动作专家 | 112 条训练轨迹，16,035 个观测，27 条指令绑定。Flow Matching LoRA 训练 6,000 步，开发集损失从 **0.2441** 降至 **0.06895**。独立重载复算 900 项。 |
| 同权重仿真 | 390 个内部配对条件中，原文直入 **273/390**，标准英文参考 **373/390**，原接口实际串联 **355/390**。 |
| 接口修复 | 仅清理动作输入首尾 ASCII 空白，完整配对评测达 **376/390（96.4%）**，23 条改善、2 条退化。 |
| 独立 DPO | 同数据、同更新步数、三种子对照，72 条新正例较匹配 SFT 平均多通过 **1.67 条**。95% 整簇区间跨零，拒绝例误放行由 0/108 增至 5/108。 |

数据、训练设置和评测身份见 [语言 SFT](docs/language-sft.md)、[动作训练](docs/action-training.md)、[闭环与接口](docs/closed-loop.md) 和 [DPO 对照](docs/dpo-ablation.md)。[简历指标索引](docs/resume-evidence.md) 对照两版简历中的每项实验与对应证据。

实际启动训练、生成和仿真请从[执行复现指南](reproduction/README.md)进入。各阶段文档记录实验设计、历史结论、新运行的验收方法及当前验证状态。

| 复现节点 | 说明与命令 |
| --- | --- |
| P0 → A10 → B15 | [A 判断 SFT](reproduction/language/A-decision.md) · [B 同语言改写](reproduction/language/B-rewrite.md) |
| B15 → C6000 | [从 LIBERO 原始数据准备训练输入](reproduction/action/rebuild-inputs.md) · [动作专家训练和独立重载](reproduction/action/C-expert.md) |
| C6000 → E9 | [英文提示基线、语言训练和真实生成](reproduction/language/E-english.md) |
| E9 闭环 | [F 三路径评测](reproduction/simulation/F-baseline.md) · [G1 接口配对诊断](reproduction/simulation/G1-interface-diagnosis.md) · [G2 完整 390 条件](reproduction/simulation/G2-trim-full390.md) |
| 独立偏好分支 | [从官方 P0 构建 B17](reproduction/dpo/B17-ancestor.md) · [2×2 训练、确认集、回归和统计](reproduction/dpo/README.md) |

发布目录附带固定实验输入、可执行代码和历史结果。模型及仿真依赖按固定版本获取，C 数据可从上游按配方重建。项目已在原运行环境验证真实训练和仿真的短路径。完整重新训练、全部仿真及新机器安装的验证状态见[实际执行记录](reproduction/validation.json)。

从本目录运行下面的命令，可以复算 A10、B15、E9 的选型和主要结果、5 个动作节点的 900 项损失、390 条件闭环、8 对接口诊断和 DPO 逐例对照。脚本同时按[核心文件清单](results/release-files.json)核对发布目录。详见[哪些结果可以复算，以及重新训练需要什么](docs/reproducibility.md)。

```sh
python tools/verify_results.py
python examples/action_interface_contract.py
python -m unittest discover -s tests
```

已有 NumPy 的环境可以运行 `python tools/verify_results.py --bootstrap`，从导出行复算闭环的 3 个区间，以及 DPO 的 6 个对比区间和 1 个交互区间。
