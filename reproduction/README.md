# Execute the experiments

The reproduction package contains stage inputs, a shared SmolVLA loader, training and evaluation entry points, and the original result references. Each stage document gives its design, historical conclusion, and what to measure in a new run.

For the official checkpoint before any training, use the [P0 guide](baseline/README.md). It covers offline analysis, new text generation, action loss, direct simulation and comparison to E9. [Recorded outcome and limitations](../docs/official-baseline.md)

## Mainline order

Start from the official pretrained checkpoint P0. Run execution judgment A, same-language rewrite B, and action expert C in order. Run E from the complete C6000 adapter and evaluate that unchanged adapter as the English-prompt baseline at epoch 0. Use the selected E adapter for the F/G1/G2 experiments. The preference branch starts from its own English-prompt P0 → A → B17 lineage.

## Environment and local assets

Use a CUDA-enabled Linux environment and the [recorded version set](environment.json). The historical simulation used OSMesa. Select a compatible PyTorch CUDA build for the machine and install the pinned packages and native render dependencies. The local LeRobot checkout was clean at the [recorded commit](https://github.com/huggingface/lerobot/commit/b9cb121cb7d4e3e26ec5c906d08dda68d151ba52).

For a new Linux environment, use Python 3.12, the matching CUDA PyTorch wheel and an OSMesa/FFmpeg installation. The supported extras were checked against the pinned LeRobot source.

```sh
git clone https://github.com/huggingface/lerobot.git ../lerobot-repro
git -C ../lerobot-repro checkout b9cb121cb7d4e3e26ec5c906d08dda68d151ba52
python -m pip install -c reproduction/constraints.txt -e '../lerobot-repro[smolvla,libero,peft]' imageio imageio-ffmpeg
export MUJOCO_GL=osmesa
```

These constraints record the core historical versions. A clean-install test of all transitive dependencies remains part of fresh-machine validation.

Resolve and check the two pinned model directories from the repository root.

```sh
python -m reproduction.assets models
```

Add `--download` to fetch missing snapshots from their maintainers. The command prints the two local paths to supply to training and simulation. [SmolVLA P0 revision](https://huggingface.co/lerobot/smolvla_libero/tree/31d453f7edd78c839a8bbc39744a292686daf0de) · [SmolVLM revision](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/7b375e1b73b11138ff12fe22c8f2822d8fe03467)

When using snapshots obtained separately, run `python -m reproduction.assets verify-models "$P0" "$VLM"`. It checks the 18 original model, tokenizer, and processor files. The local snapshot check passed for all 18 files.

The C stage uses ten files, including RGB observations and visual embeddings. Build them from the pinned public demonstrations or supply the checked historical archive. The simulation preflight builder uses the C data to reconstruct its own fixed observation and noise files. Pass the relevant paths explicitly. [Build C inputs](action/rebuild-inputs.md) · [Simulation preflight](simulation/README.md) · [Pinned LIBERO demonstrations](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4)

## Stage documents

| Stage | Design and run instructions |
| --- | --- |
| P0 without an adapter | [Official model and paired evaluation](baseline/README.md) |
| A decision SFT and 84-case generation | [A decision](language/A-decision.md) |
| B same-language rewrite SFT and decision replay | [B rewrite](language/B-rewrite.md) |
| C action-expert training and independent reload | [C expert](action/C-expert.md) · [Pinned source preparation](action/rebuild-inputs.md) |
| E English-prompt baseline and English rewrite SFT | [E English](language/E-english.md) |
| F, G1 and G2 model and simulation evaluation | [F paired evaluation](simulation/F-baseline.md) · [G1 diagnosis](simulation/G1-interface-diagnosis.md) · [G2 full trim evaluation](simulation/G2-trim-full390.md) |
| B17 checkpoint, reference, 2×2 training, confirmation and regression | [B17 ancestry](dpo/B17-ancestor.md) · [DPO runner and review](dpo/README.md) |

## Current validation

The [P0 validation](../results/baseline/validation.json) covers all 219 text generations, 180 flow losses, the 20-action preflight and two physical rollouts. Full 390-condition counts were recomputed from the archived evidence.

The shipped execution paths have bounded tests on the original local runtime. The complete experiments and a fresh-machine installation still need a full execution check. [Recorded tests and artifacts](validation.json)

Use a fresh output directory for each run and keep generated files outside the checkout when using the strict release inventory verifier. The execution examples use paths such as `runs/C` for readability. For checkpoint-based evaluation, start from the complete E9 adapter and verify its digest. For end-to-end retraining, pass each newly produced adapter to the next stage and keep its recorded lineage. Compare new output with the historical results after the run. Preserve every pairing and outcome, including model and environment failures.

The language reports use human-readable review rules for new semantic adjudication. Saved semantic labels can check archived answers. If a run generates a different answer, review it before assigning the new label. Comparing text tokens and comparing task-success counts answer different questions.
