# Frozen-language action expert training

This stage uses Flow Matching as a behavior-cloning objective on demonstrations. It starts from the selected **B15 same-language model**, freezes the shared language module, and updates the action expert for a fixed 6,000 steps. The resulting C6000 checkpoint is the input to the later E9 Chinese-to-English language SFT.

Settings and evidence fingerprints are in [action-training.json](../results/action-training.json). The portable [900-row action-flow.csv](../results/action-flow.csv) contains only deidentified loss scalars. Language lineage and the final translation guard are in [language-sft.md](language-sft.md).

## Demonstrations and inputs

The historical upstream dataset was `lerobot/libero`, revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`. Splits used complete trajectories.

| Internal task alias | Dataset task index | Training episodes | Training observations |
|---|---:|---:|---:|
| 0 | 24 | 36 | 5,606 |
| 1 | 22 | 37 | 5,271 |
| 2 | 26 | 39 | 5,158 |
| Total | - | 112 | 16,035 |

The table maps internal aliases to upstream task indices. Development uses 12 other episodes, four per task. The first, middle and last frames supply 36 development observations. The protocol also sets aside 12 test episodes.

Each sample contains two RGB views stored at `3 x 256 x 256`, an 8-dimensional robot state and a 50-step demonstration action window. Environment actions are 7-dimensional; the native model path pads to 32 dimensions and performs its original preprocessing, including 512-resolution image processing. Demonstration timestamps are 10 Hz.

Near an episode end, the target window repeats the final available action and carries an `action_is_pad` marker into the native policy. Historical training uses the native Flow loss.

Vision and the connector are frozen. Their checked cache has shape `16071 x 2 x 64 x 960`, float32, covering 16,035 training plus 36 development observations. It substitutes frozen visual embeddings while recomputing language conditioning and the action expert. The original-image/cache engineering equivalence checks covered eight English cases.

## Instruction-to-action binding and paired views

Only 27 approved training instructions are bound to demonstrated actions: 15 English and 12 Chinese, over the three tasks. This is 27 language bindings, not 27 physical tasks. Non-executable language examples never receive an action demonstration.

The frozen 24,000-position training schedule specifies the observation, demonstration window, instruction binding, Flow noise and Flow sampling time. It is traversed twice. For each position, a fixed hash selects original text or its approved same-language rewrite in phase one; phase two uses the opposite view at that same position. Consequently:

- Original text exposures: 24,000.
- Approved rewrite exposures: 24,000.
- Total microbatch exposures: 48,000.
- Observation, action target, noise and time are paired across the two text views.

The rewrite is frozen, approved text from the B-stage data. View exposures count repeated uses of the same demonstrations.

## Optimizer and trainable parameters

| Setting | Recorded value |
|---|---|
| Trainable | 64 action-expert LoRA tensors |
| Frozen | 62 shared-language LoRA tensors; backbone, vision, connector, embedding, language head and auxiliary text tail |
| Complete adapter saved | 126 tensors |
| LoRA | rank 32, alpha 16, dropout 0 |
| Optimizer | AdamW, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay 0 |
| Expert learning rate | `1e-4` |
| Microbatch / accumulation | 1 / 8 |
| Gradient clipping | 1 |
| Seed | `20261018` |
| Budget | two phases of 3,000 updates; 6,000 total |
| Schedule | 150-update warmup then cosine to zero in each phase |
| Optimizer restart | new AdamW at the start of each phase |

The native Flow Matching vector-field regression is the BC target. It is not action-token cross-entropy, reward optimization or PPO. Temporary engineering updates and an independent loss/optimizer reload were checked before formal training, which restarted cleanly from B15. Step 6,000 was fixed in advance, not picked from robot wins or a later test result.

## Offline Flow evaluation

Each saved checkpoint uses the same 36 development observations with five texts per observation: one official canonical instruction, two English expressions and two Chinese expressions. Flow sampling time is fixed at 0.5, with fixed per-observation audit noise reused across texts and checkpoints.

There are 180 cells per checkpoint. The reported macro gives equal weight to nine group means.

`group_mean(task, text_group) = mean(per-item Flow losses in that group)`

`macro = mean(group_mean(t, g) for t in {0,1,2}, g in {canonical,en,zh})`

Per task, canonical has 12 cells, English 24 and Chinese 24. The macro averages these three group means with equal weight.

| Expert update | Nine-group macro Flow loss |
|---:|---:|
| 0 | 0.24405490958532836 |
| 1,000 | 0.08594891132950713 |
| 3,000 | 0.07544296709561928 |
| 4,000 | 0.07092438351375879 |
| 6,000 | 0.06894846846935926 |

The relative reduction is `1 - 0.06894846846935926 / 0.24405490958532836 = 0.7174878859`, approximately **71.7%**. The step 0 checkpoint already includes B15 language training.

Task 1 canonical Flow loss rises from approximately 0.01774 to 0.03779. All nine strata at each checkpoint are in the JSON and can be reconstructed from the CSV. See the [closed-loop evaluation](closed-loop.md) for simulator goal success.

## Full-lineage comparison on the same 180 items

The [paired export](../results/baseline/flow.csv) aligns all four checkpoints by observation, episode, frame and instruction. Macro Flow loss was 0.244688 for P0, 0.244055 for B15, 0.068948 for C6000 and 0.069103 for E9. The 71.7% reduction refers to B15 → C6000, the stage with expert updates. P0 → E9 reduced macro loss by 71.8% while standard-English loss increased. The [per-language table](official-baseline.md#4-how-did-action-prediction-change) separates these effects. The [P0 inference command](../reproduction/baseline/README.md#offline-action-prediction) uses the same frozen observations, noise and time settings.

## Independent recomputation and retention checks

The historical auditor independently reloaded each of the five complete checkpoints and exactly reproduced its saved 180-cell output: **900 loss evaluations** in total. It also checked optimizer resets, all 48,000 view/observation/noise/time mappings, that all 64 expert tensors changed, and that all 62 language tensors remained equal to B15. The endpoint's 84 decision outputs, 48 rewrite outputs and 132 language CE items also matched B15. Action training did not repair B15's existing language errors.

The public CSV has the following schema:

| Field | Meaning |
|---|---|
| `step` | one of 0, 1000, 3000, 4000, 6000 |
| `item_key` | stable audit row position 1..180 across checkpoints |
| `task_id` | deidentified internal alias 0, 1 or 2 |
| `language_or_canonical` | canonical, en or zh |
| `flow_loss` | the original saved finite scalar |

The earlier five-checkpoint export uses row positions. The additional four-model export includes observation, episode, frame and text identifiers. The CSV export was checked against all five original group summaries to absolute tolerance `1e-12`; it did not execute the model. The public CPU checker can reconstruct group means and the curve, while the historical independent GPU recomputation remains hash-addressed provenance. Nine hundred correlated evaluation cells are not 900 independent trajectories or a statistical sample of 900 scenes.

## Reproduction limits

The upstream dataset, RGB/state/action arrays, cache arrays and checkpoint weights are not redistributed here. Original metadata and audit hashes use descriptive project-relative aliases with explicit availability flags. A full GPU rerun requires separately acquired upstream resources and the original approved bindings/runtime; the shipped CPU checks validate the evidence and component contracts described in [reproduction scope](reproducibility.md).

The development bank was already used. Objects, demonstrations and expression families are limited to this three-task study. The later closed loop uses a historical 20 Hz/execute-10 comparison setting, whereas demonstrations are 10 Hz; no paper-equivalent control cadence or fair end-to-end real-time speedup is claimed. The [bounded P0 check](../results/baseline/validation.json) repeated all 180 baseline loss evaluations without a training step.
