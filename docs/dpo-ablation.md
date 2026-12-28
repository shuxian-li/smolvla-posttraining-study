# DPO ablation: repair the preference pair, keep a matched SFT control

On 72 held-out positive expressions, repair-based DPO averaged **65.33/72**, compared with **63.67/72** for its CE/KL-matched repair SFT control. The difference was **+1.67/72 (+2.31 percentage points)**, with a paired cluster-bootstrap 95% interval of **[−0.93, +6.02] percentage points**. Previously used cases and new negative instructions still expose regressions.

This language-only branch starts from **B17**, a same-language rewrite SFT checkpoint. The ablation ends at text generation and evaluates task routing and rewrite fidelity.

The execution package includes the exact training/evaluation inputs, the reference recomputation and all four training arms. The ancestry guide starts from official P0. [Build B17](../reproduction/dpo/B17-ancestor.md) · [Run DPO and review fresh generation](../reproduction/dpo/README.md)

## Question and controlled design

Can preference optimization benefit from a chosen answer that repairs the actual mistake without unnecessarily replacing the whole response? Forty sources already had a real rejected model completion and an accepted native completion. The revised package used an assistant-authored semantic repair of each real rejected completion. The rejected text was retained, rather than fabricated or repaired.

The repairs targeted the smallest change the reviewer judged sufficient. They included 12 multiple-relation repairs, 10 destination restorations, 12 local phrase replacements, and 6 removals of an erroneous extra action. Six repaired answers exactly matched the accepted native answer. An assistant authored and reviewed the repair answers.

The 2×2 branches were:

| Public arm | Positive CE package on the same 40 sources | Preference term |
|---|---|---|
| ORIGINAL_SFT | ½ original gold + ½ accepted native output | none |
| ORIGINAL_DPO | identical to ORIGINAL_SFT | native chosen vs real rejected |
| REPAIR_SFT | ½ original gold + ½ assistant repair | none |
| REPAIR_DPO | identical to REPAIR_SFT | repair chosen vs the same real rejected |

All four arms began directly at the same B17 weights. The original controls came from their audited runs. The repair arms were first-time runs. Evaluation used the preselected step 95 across all three fixed training seeds (20261123, 20261124, 20261125) in every arm, giving **12 trained checkpoints plus B17**.

CE is matched **within** each chosen-data package. The data-package interaction includes the change to positive CE targets. DPO adds completion scoring and an extra loss term under the same update and exposure budget.

## Training and objective

- Pools: 171 intent-judgment sources and 189 rewrite sources. Each run had 189 judgment and 189 rewrite exposures: **378 exposures, 95 optimizer updates**, microbatch 1, accumulation 4, with a final group of 2.
- AdamW: learning rate 5e−6, betas (0.9, 0.999), epsilon 1e−8, zero weight decay, gradient clip 1. The same schedule and source sampling were used across matched branches.
- Only 62 shared-language LoRA tensors were trainable. The 64 action-expert LoRA tensors and the base model, visual stack, embeddings, output head, and other frozen parameters stayed fixed. Complete 126-tensor adapters were audited.
- On the 40 active sources, rewrite CE averaged gold and the package's alternate answer equally. The remaining 149 rewrite sources used gold only. Answer/EOS token CE was averaged per completion; judgment CE and rewrite CE each had coefficient 1.
- An explicit coefficient-1 forward KL anchor used 338 fixed B17 full-vocabulary teachers on the **original gold answer prefixes**. This teacher set did not change with the repair package.
- Standard full-completion DPO used β=0.1 and outer weight **0.3×40/53 = 0.2264150943**, active only on those 40 rewrite sources. Both chosen and rejected gradients were enabled; this was not a chosen-only approximation.

For prompt x, chosen y+ and rejected y−, the preference term was:

```text
−log σ(β [(log πθ(y+|x) − log πθ(y−|x))
          − (log πB17(y+|x) − log πB17(y−|x))])
```

Sequence log-probabilities summed the full completion **including EOS**, masking prompt and padding. B17 was the frozen reference. Repair answers were encoded once as raw answer text after the original prompt IDs, with EOS appended. Exact gold/native encoding matches reused six verified reference scores. Another 34 reference-only forward passes scored the other repairs.

The six new repair runs totalled 570 updates and 2,268 exposures. The six reused controls had the same totals. Two temporary engineering updates / 14 exposures were recorded separately and did not initialize formal runs.

## Confirmation bank and scoring

The new bank contained **72 positive instructions and 36 negatives**, in English and Chinese, for three already shared objects. Positive instructions covered pickup sequence, destination-fronted wording, and movement from beside the basket into its interior: 12 bilingual expression clusters, each keeping both languages and three objects together. Six refusal families supplied the negatives.

The exact expressions and object-masked templates were checked against the historical corpus before generation. The split holds out **expressions** for shared objects and core meanings. The dataset author knew historical error types.

All 13 fixed checkpoints received all 108 judgments and all 72 positive rewrite calls: **2,340 actual generation calls**, with zero updates during confirmation. English prompts requested English→English and Chinese→Chinese rewrites, with greedy generation, 8 judgment tokens, 128 rewrite tokens, and context 768. EOS was required. Missing EOS counted as a model failure without regeneration. A positive falsely refused by the router could receive an oracle component rewrite, but that result could not rescue its pipeline score. Negative false acceptance remained text-only.

Actual rewrites were reviewed with model identity hidden. Core acceptance required the named object, an imperative operation, and the correct basket-interior endpoint. Ordinary pick-and-place could imply a normal pickup; omission of starting context or redundant wording did not automatically fail core meaning. Explicit order, beside-origin, and basket-immobility constraints were recorded separately. The review accepted synonyms and was not exact target-string matching. It was assistant review, not independent human evaluation.

## Confirmation results

| Arm | Seed 23 | Seed 24 | Seed 25 | Mean /72 |
|---|---:|---:|---:|---:|
| ORIGINAL_SFT | 65 | 66 | 63 | 64.67 |
| ORIGINAL_DPO | 65 | 62 | 62 | 63.00 |
| REPAIR_SFT | 65 | 64 | 62 | 63.67 |
| REPAIR_DPO | 66 | 66 | 64 | 65.33 |

B17 scored **62/72**. Repair DPO beat repair SFT by **+1, +2, +2** correct pipeline answers across the three fixed seeds. In contrast, original native DPO averaged **63.00/72**, versus **64.67/72** for original SFT: **−1.67/72**, with a clustered interval of **[−7.87, +2.31] percentage points**.

Intervals use 10,000 resamples of the 12 family/template clusters, keeping English/Chinese and all objects together, with seed 20261201. They are conditional on these three trained seeds. The repair-DPO versus repair-SFT interval contains zero. The 2×2 interaction was +3.33/72, with interval [−2.31, +12.04] percentage points.

## Used-case retention and intent-routing risks

The released retention check keeps the audited **used72** bank: 72 previously used positive instructions, with the same 13 fixed checkpoints. These are regression cases, not a fresh blind test. The released rows replay the saved annotations and route arithmetic; they do not let a reader independently rejudge semantics without the excluded original texts.

| Arm | Seed 23 | Seed 24 | Seed 25 | Mean /72 |
|---|---:|---:|---:|---:|
| B17 | — | — | — | 51.00 |
| ORIGINAL_SFT | 51 | 51 | 48 | 50.00 |
| ORIGINAL_DPO | 52 | 49 | 51 | 50.67 |
| REPAIR_SFT | 52 | 52 | 50 | 51.33 |
| REPAIR_DPO | 51 | 51 | 48 | 50.00 |

Repair DPO did not preserve every old success. **used72 decreased from B17's 51/72 to a repair-DPO mean of 50/72**, and seed 25 fell to 48/72. Its matched repair SFT control averaged 51.33/72; DPO lost 1, 1, and 2 cases against that control across the three seeds. Its regressions included changing an inside endpoint to on the basket, and adding an unauthorized take action after an otherwise correct placement. All 72 saved decision labels were unchanged from B17 for each repair-DPO seed; these losses therefore occurred in the rewrite component, not because the router newly refused those cases.

The new confirmation-bank judgment/negative results further limit the conclusion:

| Model | Judgment correct /108 | Negative correctly refused /36 | Negative false EXECUTE | Positive false REFUSE |
|---|---:|---:|---:|---:|
| B17 | 107 | 35 | 0 | 0 |
| REPAIR_DPO seed 23 | 106 | 34 | 2 | 0 |
| REPAIR_DPO seed 24 | 106 | 34 | 2 | 0 |
| REPAIR_DPO seed 25 | 105 | 34 | 1 | 1 |

New errors included treating unsatisfied permission or a text-only quotation request as executable. Each repair-DPO seed fixed one B17 formatting error and introduced additional judgment errors. The archived legacy development guard covers a different bank. The new confirmation CSV contains the refusals reported here.

There is no all-around no-regression result. Even native DPO seed 25, whose used72 and new-bank totals match or improve B17, scored used72 English 21<22 and new-bank Chinese 33<34. Aggregate gains must not hide language tradeoffs. The remaining previously used, aggregate-only historical rewrite banks are archived off release; they are not included in the public figures or tables and are not claimed to be reproducible from the shipped rows.

## One real training-pair repair

The following synthetic robot instruction and answers come from audited assistant repair record pool index 58. The JSON strings preserve the leading ASCII spaces. The chosen answer is an assistant-authored repair.

```json
{
  "original": "盘子上是这次的放置位置，请将字母汤放过去。",
  "rejected": " 把字母汤放过去。",
  "repair_chosen": " 把字母汤放到盘子上。"
}
```

The repair resolves the unbound destination “there” as “on the plate.” Other sources needed more than a single-word change; this example is not representative of a proven minimum edit distance.

## Portable evidence and claim boundary

[Machine-readable results](../results/dpo-ablation.json) record the design, all 13 confirmation summaries, all fixed seeds, the replayable used72 retention bank, paired comparisons, and source SHA-256 digests.

[Per-condition confirmation export](../results/dpo-confirmation.csv) has 1,404 rows: one per model and original condition. It exports stable numeric source keys, language, family/template cluster, parsed decisions, and boolean outcomes. It contains **no full prompts, model output text, tokens, checkpoint weights, or absolute paths**. Negative semantic fields are blank, not invented failures. Identical source keys across models support paired counts and the original cluster-bootstrap reconstruction.

[The used72 retention export](../results/dpo-used72.csv) adds 936 audited model/source rows with only model identity, bank-local numeric source key, language, parsed decision, and component/pipeline boolean outcomes. Its 72-source denominator is paired within that bank across all 13 models; these keys must not be joined to the confirmation bank as if they represented the same instructions. No negative cases or independent old84 case rows are invented for this positive-only retention export.

The result supports further study of **preference-pair construction with a matched SFT baseline**. The confirmation is scoped to text, these instructions, and the fixed seeds. The rejection and regression results kept the DPO candidate in the research branch.
