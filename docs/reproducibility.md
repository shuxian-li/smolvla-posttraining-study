# Reproduction scope

## Run the included checks

From the repository root, run the following with Python 3.11 or later.

```sh
python tools/verify_results.py
python tools/verify_results.py --bootstrap
python -m reproduction.baseline.run plan --smoke
python examples/action_interface_contract.py
python -m unittest reproduction.simulation.test_contract
python -m unittest discover -s tests
```

The first command uses the standard library. The interval check uses NumPy. The interface contract uses a deterministic stand-in tokenizer. The DPO tests exercise the original objective with synthetic CPU tensors when PyTorch is available.

## Evidence replay by stage

| Stage | Replayable from the release | Input evidence |
| --- | --- | --- |
| Official P0 | Decision overlap and invalid outputs, two rewrite prompts, the four-model loss comparison, condition and noise pairing, gains and losses, 24 intervals and the c0027 failure timeline. | [Baseline manifest](../results/baseline/manifest.json), [tables and figures](official-baseline.md), [validation receipts](../results/baseline/validation.json) |
| A, B, E language SFT | Case-level decision and reviewed rewrite counts, epoch CE, early stopping and A10/B15/E9 selection. The C6000 English-prompt probe appears once as E0. | [840 audit rows](../results/language-audit.csv), [CE and selection evidence](../results/language-selection.json) |
| C action expert | 180 paired items per checkpoint across steps 0, 1,000, 3,000, 4,000 and 6,000. Recalculates every group mean and the 71.7% loss reduction. | [900 losses](../results/action-flow.csv) |
| F/G closed loop and interface | Four paired totals and category counts, improvements/regressions, core meaning and task-goal intersection, the eight diagnostic pairs, and 35 failure records grouped by executed-action digest. | [390 pairs](../results/closed-loop.csv), [8 diagnostic pairs](../results/interface-audit.csv), [failure grouping](../results/interface-audit.json) |
| B17 DPO | All 13 fixed models, six paired comparisons and the 2×2 interaction, negative routing, and the used72 regression. | [Confirmation rows](../results/dpo-confirmation.csv), [72-case regression](../results/dpo-used72.csv) |

Replay uses the original saved loss scalars, routing decisions, and locked semantic review labels. The SHA-256 comparisons verify recorded fingerprints, and the archive references identify the source files. New model generation, new semantic judgments, and simulator trajectories require the execution assets below.

The simulation intervals resample initial-state clusters within task. The DPO intervals average same-source outcomes over the three fixed seeds, then resample family/template clusters. Both procedures use 10,000 resamples with the recorded seeds.

With Matplotlib available, `python tools/plot_baseline.py` rebuilds the two baseline figures from the paired results and trajectory data. `python tools/plot_results.py` rebuilds the earlier E9 and DPO figure. The P0 and legacy E9 bootstrap scripts preserve their respective [random draw order](official-baseline.md#sampling-and-interpretation).

## Model and simulator reruns

The original pipeline used Ubuntu 24.04, a CUDA-enabled PyTorch environment, Transformers, LeRobot and a LIBERO/MuJoCo runtime. Its model entry point was the official `lerobot/smolvla_libero` revision `31d453f7edd78c839a8bbc39744a292686daf0de`. The [execution guide](../reproduction/README.md) gives the available entry points and their recorded validation status. Provide the required assets for each stage before running it.

| Rerun target | Required assets and settings |
| --- | --- |
| Official P0 evaluation | [Text, flow, simulation and fresh comparison commands](../reproduction/baseline/README.md). Text requires verified P0 and VLM snapshots. Flow needs complete C inputs. Physical evaluation needs the simulator and checked preflight files. Comparing against a new E9 also requires the complete adapter and audited F/G runs. |
| A/B/E language training or generation | Exact A/B/E train and validation text, chat template and prompts, official VLA/VLM snapshots, shared-decoder/LoRA runtime, and the exact parent checkpoint at each stage. Use the historical selection rules in [language SFT](language-sft.md). |
| C action training or offline model evaluation | The B15 adapter, pinned LIBERO demonstrations, exact episode split, 27 approved bindings, original observations and action arrays, frozen vision cache or its matching builder, and the paired exposure/noise/time schedule. See [action training](action-training.md). |
| F/G physical evaluation | The complete E9 adapter, frozen 39-instruction/standard-English bank, task definitions and initialization states, the observation preparation and simulator runtime, and the original control and noise schedules. See the [historical entry points](closed-loop.md). |
| B17 DPO retraining or model evaluation | The full B17 adapter, complete train data, original preferred/rejected continuations and repaired targets, frozen reference scores and KL teachers, all matched-control entry points, and the fixed confirmation inputs. See [training settings and evaluation](dpo-ablation.md). |

The simulation bank uses the historical ten-control-step execution interval, a 50-action prediction chunk and ten Flow Matching integration steps. The period and step budget describe simulation settings. The measurements here concern task goals and language fidelity in the recorded conditions.

## Release inventory

The [file inventory](../results/release-files.json) is checked on every replay. It includes the official P0 comparisons, the A/B/C/E weight lineage, its four same-checkpoint simulation paths and interface diagnosis, and the matched 2×2 DPO experiment with a necessary historical regression. Earlier exploratory runs and their intermediate assets are kept in the experiment archive outside this release.

## Data and attribution

The upstream demonstrations and pretrained weights can be obtained from their maintainers. Their respective terms apply. This package includes compact experiment evidence and excerpts of the project-specific implementation. It does not declare a project-wide license for further redistribution.

- [Official SmolVLA LIBERO model card](https://huggingface.co/lerobot/smolvla_libero)
- [LeRobot LIBERO dataset card](https://huggingface.co/datasets/lerobot/libero)
- [LeRobot source repository](https://github.com/huggingface/lerobot)
