# Evidence for reported project results

| Claim | Exact comparison | Evidence |
| --- | --- | --- |
| Decision | On 36 negatives and 39 positives P0 completed no valid label within eight tokens. E9 correctly refused 36/36 and accepted 39/39. The development set of 84 shares the 36 negatives. | [Text rows](../results/baseline/text.csv) · [Scoring](official-baseline.md#2-can-the-model-return-an-execution-decision) |
| Same-language rewrite | P0 0/48 valid natural-language outputs → B15 44/48 accepted. P0 had 29 missing terminators and 19 JSON responses. | [Probes](official-baseline.md#3-does-the-rewrite-preserve-the-instruction) |
| English-target rewrite | P0 → E9 on Chinese 3/24 → 21/24 and English 23/24 → 21/24. The earlier 0/24 Chinese score is C6000 at E epoch 0. | [Development results](language-sft.md) · [P0 and E9 outputs](../results/baseline/text.csv) |
| Action adaptation | 112 trajectories, 16,035 observations, 27 instruction bindings and 50-step predictions. 6,000 expert updates reduced B15 → C6000 macro Flow loss by 71.7%. P0 → E9 reduced it by 71.8%. | [Training](action-training.md) · [900 original checkpoint losses](../results/action-flow.csv) · [180 paired items](../results/baseline/flow.csv) |
| Simulation | P0 direct 111/390 → E9 direct 273/390 → E9 full 376/390. Chinese 0/180 → 114/180 → 174/180. Standard English 30/30 → 30/30 → 29/30. | [Paired cases](../results/baseline/paired.csv) · [Groups and intervals](official-baseline.md) |
| E9 interface | Same weights and generated content. Removing boundary whitespace changed 355/390 to 376/390. Goal and reviewed core intent both held on 357/390. | [Interface study](closed-loop.md) · [E9 rows](../results/closed-loop.csv) |
| Text-only DPO | 40 training pairs and three seeds. Matched SFT plus DPO gained 1.67 of 72 positive cases on average. The interval included zero. Negative false execution labels rose from 0/108 to 5/108. | [B17 ablation](dpo-ablation.md) · [Confirmation rows](../results/dpo-confirmation.csv) |

The 390 conditions include only executable instructions, reuse 15 task–initialization clusters and measure goal success in simulation. No negative instruction invoked the robot. The preference experiment is a separate text branch. See the [reproduction scope](reproducibility.md) for the difference between archived evidence and a fresh model run.
