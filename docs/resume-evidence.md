# Résumé evidence index

The two December 2026 résumé variants emphasize different parts of this project. This index connects the reported claims with the experiment and its denominator.

| Résumé focus | Reported claim | Where to check |
| --- | --- | --- |
| Post-training and multimodal | Decision 84/84; Chinese-to-English rewrite fidelity 0/24 → 21/24 | [Language SFT](language-sft.md) and its [summary](../results/language-sft.json) |
| Post-training and multimodal | 70.0% direct input, 91.0% original pipeline, 96.4% after interface normalization | [Closed-loop protocol](closed-loop.md) and [paired rows](../results/closed-loop.csv) |
| Post-training and multimodal | 40 DPO preference pairs, three seeds, +1.67 core-correct cases over matched SFT on 72 new positives | [DPO ablation](dpo-ablation.md) and [confirmation rows](../results/dpo-confirmation.csv) |
| Embodied AI and VLA | 112 training trajectories, 16,035 observations, 27 instruction bindings and 50-step action chunks | [Action training](action-training.md) and [summary](../results/action-training.json) |
| Embodied AI and VLA | 6,000 action-expert updates, 71.7% development Flow loss reduction, 900 independently recomputed items | [Action training](action-training.md) and [summary](../results/action-training.json) |
| Embodied AI and VLA | 273/390 → 355/390 in the original interface comparison; 376/390 with the later interface change | [Closed-loop protocol](closed-loop.md) and [paired rows](../results/closed-loop.csv) |

Use the paired simulation denominator when quoting a goal success rate. The rewrite counts come from a text development set. The DPO result is a text-only comparison with a measured rejection trade-off. These three results measure different outcomes.
