# Closed-loop evaluation and the action-text interface

## Across checkpoints

Official P0 completed **111/390** with the original commands. E9 reached **273/390** with the same input, then **376/390** after its own decision, English rewrite and whitespace normalization. This bank contains executable commands only. Refusals were assessed as a separate text task. See the [language and task breakdown](official-baseline.md), [three-path export](../results/baseline/paired.csv) and [frozen P0 runner](../reproduction/baseline/README.md).

## Within E9

The same E9 checkpoint achieved **273/390** task-goal successes with direct instruction input, **355/390** with actual decision-and-rewrite output, and **376/390** after normalizing the action-text boundary. The standard-English reference achieved **373/390**. No weights changed during the interface experiment.

These are completed historical experiments, exported from audited per-condition records. The result files record condition outcomes and artifact fingerprints. The reproduction package also contains the original synthetic instruction bank and a fresh runner. [Summary](../results/closed-loop.json) · [390 paired rows](../results/closed-loop.csv) · [Eight diagnostic pairs](../results/interface-audit.csv) · [Hash and group index](../results/interface-audit.json) · [Simulation execution](../reproduction/simulation/README.md)

## Same model, four input paths

E9 is the selected Chinese-to-English SFT checkpoint after action-expert training. Its adapter SHA256 is `eae6ec3bfbb13d8bfc614486bcb4a8bbb4af22f40441995d423e5d4dabfd3267`. The tokenizer, prompts, model parameters and physical execution settings stayed fixed across the four paths below.

| Path | Action-model input | Goal successes | Rate |
| --- | --- | ---: | ---: |
| RAW | Original instruction | 273/390 | 70.00% |
| GOLD_EN | Frozen standard-English reference | 373/390 | 95.64% |
| PIPELINE | Actual English rewrite, including its original boundary whitespace | 355/390 | 91.03% |
| TRIM | Actual English rewrite with outer ASCII whitespace removed | 376/390 | 96.41% |

GOLD_EN is an oracle reference, not an actual translation system. Both pipeline paths use a real decision followed by a real rewrite, then the same shared language/action model. There is no gold fallback. The original output tokens, EOS evidence and generated string remain preserved in the upstream audit records.

## Conditions and physical controls

The bank contains **39 instruction rows × five initializations × two noise variants = 390 conditions** across three object-transport tasks. Each task has 130 conditions. The official English instructions account for 30 conditions; ordinary English and Chinese each account for 180. There are only **15 task/initialization clusters**, not 390 independent scenes.

| Historical category | Conditions | RAW | GOLD_EN | PIPELINE | TRIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official English | 30 | 30 | 29 | 27 | 29 |
| Seen English | 120 | 104 | 116 | 109 | 116 |
| Seen Chinese | 120 | 77 | 116 | 108 | 116 |
| Additional English (`unseen_en`) | 60 | 25 | 56 | 57 | 57 |
| Additional Chinese (`unseen_zh`) | 60 | 37 | 56 | 54 | 58 |

The `seen`/`unseen` names are inherited from the original bank. All these conditions had been used by the time of the interface study; they are **historical regression evidence, not a new blind test**.

Pairing fixes the instruction identity, task, initialization, noise and initial-observation SHA. Execution predicts 50 actions, executes 10 from an explicit cache, and uses 10 Flow steps. It uses two 256-pixel views with the original model image size of 512, 20 Hz control, 10 settling steps, a 280-control-step limit and a hard reset. CPU noise follows the frozen initialization/noise/absolute-step seed rule. The 10-action interval is this historical comparison protocol; it is not a claim of reproducing a paper's execution interval of one action.

Each pipeline episode calls the decision decoder once, with an eight-token limit. An actual EXECUTE then calls the English rewrite decoder once, with a 128-token limit and a language context limit of 768. The action-text limit is 48 tokens. Refusal, incomplete generation, invalid text or overflow blocks the environment and remains a positive-denominator failure. The negative bank is text-only and never calls the action model.

## Why the interface was investigated

The original PIPELINE had **35 failed conditions**, all in one task. Those failures covered 12 original instruction rows but only **five distinct full action-array hashes**. Grouping by effective action text and task/initialization/noise produced group sizes **1, 1, 11, 11 and 11**. Thus, “35 → 5” means deduplicating repeated failures into five trajectory groups; it does **not** mean that the final system had five failures. TRIM has 14 goal failures.

The [35-record failure index](../results/interface-audit.json) contains the same anonymous condition IDs as the main CSV and the original full executed-action hashes. The group counts and five distinct action hashes can therefore be recomputed from released rows. The hashes establish repeated trajectories; they do not identify a unique internal perception or grasping cause.

Archived analysis suggested that normal chat-boundary whitespace was passing directly into action tokenization. The released eight-pair diagnostic records the same generated-text hash in both interface branches, different original/normalized action-token hashes, and corresponding reference-token/action hashes. It tests the boundary change without training the model to suppress a chat-template separator.

The boundary fix is deliberately small:

```python
action_text = generated_text.strip(" \t\r\n")
```

It removes only outer ASCII space, tab, carriage return and line feed after generation completes. It preserves internal whitespace, quotes, punctuation and instruction content. Nonempty/English-format/token-budget checks follow the transformation. The model is not trained to suppress a normal chat-template separator.

## Paired diagnosis before the full extension

Eight conditions were fixed in advance: representatives of the five known failed trajectories and three successful retention controls. Each condition was executed through both interfaces, giving **16 new environments**.

| Diagnostic result | Count |
| --- | ---: |
| Original interface success | 3/8 |
| Normalized interface success | 6/8 |
| Improved / regressed | 3 / 0 |
| Same raw generated text between interfaces | 8/8 |
| Newly executed original actions equal historical original actions | 8/8 |
| Normalized actions equal corresponding GOLD_EN actions | 8/8 |
| Normalized action tokens equal corresponding GOLD_EN tokens | 8/8 |
| Original full prediction chunks equal historical original chunks | 8/8 |
| Normalized full prediction chunks equal corresponding GOLD_EN chunks | 8/8 |

Action equality above is SHA-verified equality of the **full executed action arrays**, not only the task-goal flag. Prediction-chunk equality covers each complete saved array of 50-action predictions. Actual diagnostic token IDs were saved by the interface; historical reference token IDs come from the archived CPU tokenizer probe after removing padding. The export hashes those IDs using a declared canonical JSON encoding and does not load a tokenizer or model. Reference token reconstruction is separate from the original saved action-array evidence.

The public checks can compare the released hash pairs and recover all eight equalities. The omitted arrays are not regenerated or independently physically audited by those checks. Equality applies to each diagnostic rollout and its corresponding reference; it does not guarantee identical trajectories for arbitrary future conditions. The selected eight-condition result was a causal diagnostic, not a general success-rate estimate.

## Full-bank paired result and uncertainty

TRIM improved **23** conditions and regressed **two** relative to PIPELINE, for a net gain of **21/390, or 5.38 percentage points**. The 95% paired cluster-bootstrap interval was **[-1.03, +17.18] percentage points**. It contains zero; this experiment does not establish a statistically significant general improvement.

| Paired comparison | Improved | Regressed | Difference, pp | 95% cluster interval, pp |
| --- | ---: | ---: | ---: | --- |
| TRIM − PIPELINE | 23 | 2 | +5.38 | [-1.03, +17.18] |
| TRIM − GOLD_EN | 7 | 4 | +0.77 | [-1.54, +3.33] |
| TRIM − RAW | 114 | 11 | +26.41 | [+14.87, +38.21] |

The bootstrap keeps all expressions and both noises inside each task/initialization cluster. For each comparison, it forms a 3 × 5 matrix of paired cluster-mean differences, samples five initializations with replacement within each task, averages within tasks and then across the three tasks, and takes the 2.5th/97.5th percentiles. It uses **10,000 draws, NumPy `default_rng`, seed 20261101**, resetting the generator for each comparison. Task order is `t00,t01,t02`, and initialization order is `0..4`. This export recomputed the intervals from the CSV and matched the audited values. For TRIM versus RAW, this study samples a separate block of 10,000 draws per task. The [P0 study](official-baseline.md#sampling-and-interpretation) interleaves the tasks per draw. That changes the simulated lower endpoint from +14.87 to +15.13 points while preserving the measured effect.

The fact that TRIM slightly exceeds GOLD_EN on this bank does not establish superior semantics: different valid wording can condition different action trajectories.

## Execution and reuse accounting

No completed condition was rerun because it won or lost. Exact reuse retained its original source and marker hash.

| Stage | Logical results | Newly executed environments | Strictly reused results |
| --- | ---: | ---: | ---: |
| E9 three-path full extension | 1,170 (390 × 3) | 1,092 | 78 |
| Eight-condition, two-interface diagnosis | 16 | 16 | 0 |
| TRIM full-bank extension | 390 | 382 | 8 diagnostic TRIM results |

Within the E9 three-path extension, RAW used 384 new and six prior results; GOLD_EN and PIPELINE each used 354 new and 36 prior results. The TRIM extension read all 1,170 E9 reference results without reexecuting them. Its eight reused diagnostic results were checked for the same model, input, initialization, noise, interface and physical settings; the remaining 382 were new environments. The reused eight are part of the 390 denominator, not eight additional conditions.

The same model previously generated all 36 negative frontend records and correctly refused each one. The [JSON summary](../results/closed-loop.json) includes the anonymized routing records and their zero action calls. The historical interface studies reused these text outcomes.

## Goal success and semantic fidelity remain separate

The later core-intent review accepted 37/39 unique generated instruction variants, or **370/390 conditions**. Core intent and task goal were both satisfied on **357/390**. The released per-condition labels reproduce these totals. They come from an assistant review using a retrospective transport-task rubric that permits omission of `whole`/`once`. The original constraint-level annotation and sensitivity analyses remain in the historical archive.

## Portable evidence and verification scope

The CSV uses one-to-one instruction aliases and paired condition IDs. `task_id`, `init_index`, `noise_id`, `category` and `cluster_id` support grouped analysis without prompts or original text. Its four goal columns are `raw_success`, `gold_en_success`, `pipeline_success` and `trim_success`, encoded as 0/1. It also records the paired change, execution/reuse provenance, initial-state hash, semantic annotation and the four original completed-marker hashes. `init_index=0..4` preserves the historical initialization order; aliases do not imply new initial states.

All three stages have recorded successful independent CPU audits and final verification. Those historical checks covered original markers, source and artifact hashes, initial-state pairing, actual route tokens/EOS, action inputs, predicted/action blocks, noise evidence, video/physical traces and unchanged weights. The public result verifier checks the released source declarations, rows and hash equality/grouping evidence, not the omitted upstream files. During export, the diagnostic action/prediction files and 35 failed action files were rehashed against their recorded fingerprints; no model, tokenizer or simulator was loaded.

## What a real simulation rerun would require

The original three-path driver was `zh_to_en_full390_run_v1.py` with its `queue` stage, dispatching `zh_to_en_full390_v1.py --stage run --arm RAW|GOLD|PIPELINE --split dev|full` and independent audit stages. The diagnostic driver was `run_verification.py`; the final normalized extension was `run_full390.py`, with CPU preflight, `run --arm TRIM_INTERFACE`, independent audit and report stages. These historical drivers are not included as portable executables here, and their completed output directories must not be reused for a new experiment.

A true rerun needs the complete E9 adapter, matching official SmolVLA and SmolVLM backbone/tokenizer revisions, action normalization statistics, frozen prompts and instruction/gold bank, exact LIBERO task BDDL and initialization files, noise rule, and the original shared-language/Session/transaction runtime. It also needs the historical reference artifacts if reproducing the declared reuse plan. A fresh all-new evaluation would instead need a new output directory and protocol, and would have different execution/reuse accounting.

The recorded runtime was Ubuntu 24.04 with CUDA-enabled PyTorch 2.11.0, Transformers 5.5.4, LeRobot 0.6.2, `hf_libero` 0.1.4, MuJoCo 3.8.1 and robosuite 1.4.0, using OSMesa. The pretrained model revision was `31d453f7edd78c839a8bbc39744a292686daf0de`, the SmolVLM revision `7b375e1b73b11138ff12fe22c8f2822d8fe03467`, and the demonstration revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`. Package versions alone do not replace the custom runtime or exact assets. The [E9 guide](../reproduction/simulation/README.md) covers portable GPU execution and independent CPU audits. The [new comparison](../reproduction/baseline/README.md#c-compare-two-newly-executed-models) joins two fully executed models.

Selected source identities are below; the JSON contains the full source-hash index. Source records remain private and are not copied into this standalone repository.

| Evidence ID | SHA256 |
| --- | --- |
| `e9_paired_cases` | `27fab5f8beb8635c7ef8836190e2d33ed56486a2159860563a51cd291041dd9a` |
| `failure_analysis_summary` | `c3b8d1958d900be578bf4885e515f1e3c28ed4e5f4703c40a7fa3ec7d4b92584` |
| `paired_diagnostic_comparison` | `03969cdb0e5bb988818cf6c1bdb592503c028a5bb4d423f5c76399ca8e806e7b` |
| `trim_full390_cases` | `a90c1d51bceeccf42a3af11049b2ba21e95c0f5c33b95c79f5c448f7f1baeafe` |
| `trim_full390_summary` | `0893298a947d84bd8837e8babad6bd7aeeb43ffc0bb16867fa5b6b1f426cc08c` |
| `interface_implementation` | `0bf2ef6b7e3b35c8d0f66dd6692961273ec5db66041eac752e3739c1a7a5157c` |

The bank is small, previously used and correlated. Latency records also differ between historical runs, so these results do not support a fair end-to-end real-time speedup claim. The supported result is narrower: a controlled action-text interface change improved the observed paired goal count while leaving weights and generated semantic content unchanged.
