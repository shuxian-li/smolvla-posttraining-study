# SmolVLA Post-Training Study

[中文说明](README.zh-CN.md)

A research portfolio on bilingual robot instruction understanding, action-expert adaptation, and paired simulation evaluation. The project starts from the pretrained SmolVLA LIBERO checkpoint and uses Chinese and English instructions for three pick-and-place tasks in LIBERO Object.

## Results at a glance

| Experiment | Comparison | Result |
| --- | --- | --- |
| Instruction SFT | Prompt-only vs. translation SFT | Chinese rewrite fidelity **0/24 → 21/24**. Decision accuracy **84/84** at both endpoints on the same internal development set. |
| Action expert | Before vs. after 6,000 updates | Development Flow Matching loss **0.2441 → 0.06895** (−71.7%). Independent checkpoint reload recomputed 900 evaluation items. |
| Paired simulation | Direct input vs. generated rewrites | **273/390 → 355/390** goals with the same E9 weights, initial states, and noise. Standard English reference input reached **373/390**. |
| Action input interface | Original vs. boundary-normalized rewrites | **355/390 → 376/390** goals. Removing outer ASCII whitespace from the action input changed 23 failures to successes and 2 successes to failures. |
| Text-only DPO | Matched SFT vs. SFT plus DPO | **63.67 → 65.33** core-correct cases out of 72 new positives, averaged over three seeds. The 95% paired cluster interval crosses zero. False execution on new negative instructions increased from **0/108 to 5/108** across the three seeds. |

The 390 conditions are a paired internal simulation bank with three tasks, 39 instruction expressions, five initial states per expression, and two noise settings. They share task/initial-state clusters. The DPO branch starts from a separate B17 checkpoint and remains a text experiment. The 376/390 run uses the original E9 weights plus the interface fix.

![The four simulation routes scored 273, 373, 355, and 376 out of 390. Matched DPO gained 2.31 percentage points on new text positives, with an interval crossing zero.](assets/results-overview.png)

## Execution path

```text
Pretrained P0
  -> execute/refuse SFT (A10)
  -> same-language rewrite with decision replay (B15)
  -> action-expert LoRA with Flow Matching (C6000)
  -> Chinese-to-English rewrite SFT with frozen expert (E9)
  -> shared-model decision and rewrite -> action-input normalization -> simulation

Separate B17 research branch
  -> matched SFT / SFT plus DPO -> text generation and regression analysis
```

| Stage | Method and settings | Evidence |
| --- | --- | --- |
| Language SFT | [Training and selection](docs/language-sft.md) | [Audited cases](results/language-audit.csv) · [Selection and loss evidence](results/language-selection.json) |
| Action training | [Demonstrations, action chunks, and offline evaluation](docs/action-training.md) | [Result summary](results/action-training.json) · [900 saved Flow losses](results/action-flow.csv) |
| Closed loop | [390-condition protocol and interface diagnosis](docs/closed-loop.md) | [390 paired rows](results/closed-loop.csv) · [8 diagnostic pairs](results/interface-audit.csv) |
| DPO ablation | [Preference data, matched controls, and regressions](docs/dpo-ablation.md) | [Confirmation rows](results/dpo-confirmation.csv) · [72-case regression](results/dpo-used72.csv) |

## Inspect the results locally

To train models and run new evaluations, start with the [execution guide](reproduction/README.md). Stage guides record their status and external input requirements. The commands below replay the released evidence.

Run from this directory with Python 3.10 or later. The result checks and interface contract use the standard library.

```sh
python tools/verify_results.py
python examples/action_interface_contract.py
python -m unittest discover -s tests
```

The verifier checks the [release inventory](results/release-files.json), replays the language checkpoint selections and loss summaries, and rebuilds the simulation, interface, and DPO results from the paired exports. The optional DPO objective tests use an existing PyTorch installation. See the [reproduction scope](docs/reproducibility.md) and [résumé claim index](docs/resume-evidence.md).

With NumPy available, `python tools/verify_results.py --bootstrap` also recomputes the three simulation contrasts and seven DPO intervals.

## Repository scope

The repository contains the evaluation record exports and the portable stage code. Set up the recorded CUDA environment and provide the verified external assets before executing experiments. Pretrained backbone snapshots, checkpoint weights, and the large prepared action arrays are stored separately.

## References

- [SmolVLA paper](https://arxiv.org/abs/2506.01844) and [official LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero)
- [LeRobot LIBERO demonstration dataset](https://huggingface.co/datasets/lerobot/libero)
- [Direct Preference Optimization paper](https://arxiv.org/abs/2305.18290)
