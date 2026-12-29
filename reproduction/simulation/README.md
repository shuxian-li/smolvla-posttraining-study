# Fresh model and simulation evaluation

This guide runs the post-trained E9 model. The [P0 runner](../baseline/README.md) reuses this input bank, physical backend and preflight fixtures for direct execution without an adapter. To compare newly generated P0 and E9 results, complete the F, G1 and G2 stages in the same output root, then [join the two audits](../baseline/README.md#c-compare-two-newly-executed-models).

This directory contains the complete synthetic instruction inputs and a fresh-evaluation entry point. It imports the portable shared model loader in `reproduction.runtime.model`, not the private historical project. No historical model outcome or absolute machine path is needed as an input.

**Current status:** the pinned E9 model loaded in the new runtime. The 20-action GPU preflight matched bit for bit. One real trimmed LIBERO rollout reached the goal in 129 control steps and passed an independent CPU audit. Full F, G1, and G2 runs remain pending. [Smoke validation record](../validation.json)

## Inputs

| File | Contents |
| --- | --- |
| `instructions.json` | 39 exact synthetic original instructions and approved standard-English references; three tasks, original family/language identities. |
| `conditions.json` | 390 instruction/task/initialization/noise conditions, with the same portable condition IDs as the released result CSV. |
| `negative-instructions.json` | 36 original negative instructions, 18 English and 18 Chinese; text evaluation only. |
| `diagnosis-cases.json` | Eight preselected original conditions: five failed-trajectory representatives and three success controls. |
| `settings.json` | Upstream revisions, package versions, six BDDL/initial-state hashes, execution settings and reference scores. |
| `input-manifest.json` | Exact exported-file hashes and original source fingerprints. |

The bank is 3 tasks × 13 instruction expressions per task × official initialization indices 10–14 × noise variants 0/1. These are previously used conditions, not a blind test. The additional `unseen_*` category names are historical labels. Source strings are synthetic robot commands; no résumé or personal material is included.

## Execution sequence

Read [F](F-baseline.md), [G1](G1-interface-diagnosis.md) and [G2](G2-trim-full390.md) before running. From the repository root:

```sh
python -m reproduction.simulation.evaluate validate
python -m unittest reproduction.simulation.test_contract -v
python -m reproduction.simulation.evaluate plan --stage F --output runs/F-plan.json
```

The validation commands check the frozen inputs and CPU contracts. Use the following GPU execution commands after verifying local assets. The local smoke used the preflight and rollout backend directly. The complete F/G1/G2 sequences remain pending.

```sh
python -m reproduction.simulation.evaluate preflight --output runs/simulation-new --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm --checkpoint runs/E-selected --fixed-batch assets/fixed_batch.pt --fixed-noises assets/noises.npy
python -m reproduction.simulation.evaluate run --stage F --output runs/simulation-new --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm --checkpoint runs/E-selected
python -m reproduction.simulation.evaluate run --stage G1 --output runs/simulation-new --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm --checkpoint runs/E-selected
python -m reproduction.simulation.evaluate run --stage G2 --output runs/simulation-new --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm --checkpoint runs/E-selected
```

Asset paths above are examples relative to the checkout; replace them with paths resolved by the shared asset registry. `runs/E-selected` must contain the complete 126-tensor adapter. An official pretrained P0 checkpoint alone does not reproduce the E9 experiment. A newly trained E-stage adapter is allowed, but it is a new model whose outcomes are measured afresh.

The fixed preflight input is one **processed training observation dictionary**, saved as `fixed_batch.pt`, with two fixed Gaussian tensors of shape `(2,1,50,32)` in `noises.npy`. Preflight compares 20 actions under native consumption of 10 actions and the explicit 10-action cache, byte for byte, with zero environments or updates. It never imports an old model's preflight result as new evidence.

Both fixed files can be rebuilt from observation 11713 in the original C input package. The build selects task 0, episode 1152, frame 14, uses the pinned tokenizer and action processor, and generates CPU noise at steps 0 and 10. The local build matched both historical file hashes without any model forwards or simulator instances.

```sh
python -m reproduction.simulation.build_preflight --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
  --action-inputs "$ACTION_INPUTS" --output ../reproduction-runs/preflight-inputs
```

The driver calls a new CPU-only audit subprocess after each path/batch and again at stage completion. Audit reconstructs action inputs, tokens/EOS, cached action consumption and CPU noise, decodes actual videos, and checks physical-trace timing and saved task-goal evidence. It loads processors/tokenizer, not an action policy or simulator. For an explicit final audit:

```sh
python -m reproduction.simulation.evaluate audit --stage G2 --output runs/simulation-new --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm
python -m reproduction.simulation.evaluate report --stage G2 --output runs/simulation-new
```

## Exact controls and evidence

The original policy queue is configured with `n_action_steps=1`; `backend.py` implements a separate cache that consumes the first 10 actions from each full 50-action prediction. It still preprocesses each observation and updates the observation queue on cached steps. This reproduces the historical execution design; changing the native consumption parameter to 10 is not a substitute.

Each episode preserves the generated prompt/token/EOS evidence, actual action-preprocessor token IDs, all normalized 50-action prediction blocks, executed actions, actual noise tensors and hashes, two-view video, physical world coordinates, and per-step original LIBERO goal flags. A native first-action equality check is additional engineering computation and is counted separately. No output is replaced by gold or edited by a reviewer.

The seed is `(2000,12000)[noise] + initialization + 100003*absolute_control_step`; true prediction steps are 0,10,20,… . Reset uses the official initial-state row and seed `1000+initialization`. Images originate at 256×256 per view and enter the model padded to 512×512. Control is 20 Hz with settle10, maximum280 and hard reset.

Model parameters, adapter/backbone/tokenizer fingerprints, frozen inputs and source files are bound before the GPU preflight. Completed outcome markers bind saved artifact hashes. Task failures are completed outcomes. A technical exception preserves the unfinished attempt and stops; the driver does not automatically retry or overwrite a stage. Technical recovery is a separate, explicitly documented operation and is not implemented as a silent rerun switch.

## Fresh versus recorded comparison

The default sequence performs up to 1,170 F environments, 16 G1 environments, and 382 additional G2 environments: **1,568** total. The eight G2 references are current-run G1 TRIM transactions with the same model/input/state/noise/settings. Frontend failures start no environment but stay in the denominator. There are no negative environments.

Historical F used 78 earlier same-model results, and historical G2 reused eight G1 results. This new sequence does not use historical model results. If evaluating a newly trained E checkpoint, old E9 trajectories cannot be reused. Optional archived baselines may be shown as **recorded reference results**, never counted as this run's generated or simulated outcomes.

Goal counts and SHA equality are observations, not targets to force by rerunning. Matching a protocol and producing a complete audited new result is distinct from reproducing the old numerical scores. Semantic fidelity needs review of the actual new outputs under a declared rubric; this driver does not treat exact-gold string equality as a semantic score.
