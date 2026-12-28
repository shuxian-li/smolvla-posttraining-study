# B17 preference-pair experiment

This branch compares original and repaired answers under matched SFT and full DPO. The outcome is measured from the same model lineage and the same evaluation expressions for each arm. [B17 ancestry](B17-ancestor.md)

## Design and inputs

| Arm | CE on 40 shared positive sources | Preference loss |
| --- | --- | --- |
| `ORIGINAL_SFT` | Half gold, half accepted native answer | None |
| `ORIGINAL_DPO` | Half gold, half accepted native answer | Native vs. the actual rejected answer |
| `REPAIR_SFT` | Half gold, half assistant-repaired answer | None |
| `REPAIR_DPO` | Half gold, half assistant-repaired answer | Repair vs. the same actual rejected answer |

All branches start directly from B17. There are 171 judgment and 189 rewrite sources, 189 exposures per task, and 95 updates with the same sampled batches within each seed. AdamW uses LR `5e-6`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay zero, clip 1, and accumulation 4 with two items in the final update. The trainable scope is 62 language LoRA tensors. Save and reload all 126 adapter tensors. The full-vocabulary forward KL uses 338 original gold-prefix teachers with coefficient 1. The DPO term uses the complete answer including EOS, β `0.1`, and outer coefficient `0.3 * 40 / 53`. [Original detailed design](../../docs/dpo-ablation.md)

The exported inputs preserve the real native and rejected completion token IDs, repair text and EOS, and the original source IDs and prompts. The runner recomputes frozen B17 distributions and preference scores with actual forwards. It binds them to the parent adapter, training inputs and teacher file digests. It can use a newly trained B17 by passing its checked digest explicitly throughout the branch. [Input manifest](data/manifest.json)

## Execute

Set `P0`, `VLM`, and `B17` to the checked snapshot directories and complete parent adapter file. Set `B17_SHA` to its verified SHA-256, and `OUT` to an external results directory. All subdirectories below must start empty.

```sh
python -m reproduction.dpo.run validate
python -m reproduction.dpo.run reference --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
  --parent "$B17" --parent-sha256 "$B17_SHA" --output "$OUT/reference"

for arm in ORIGINAL_SFT ORIGINAL_DPO REPAIR_SFT REPAIR_DPO; do
  for seed in 20261123 20261124 20261125; do
    key="$arm-$seed"
    python -m reproduction.dpo.run train --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
      --parent "$B17" --parent-sha256 "$B17_SHA" --reference "$OUT/reference" \
      --arm "$arm" --seed "$seed" --output "$OUT/train/$key" || exit 1
    for bank in confirmation used72; do
      python -m reproduction.dpo.run generate --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
        --bank "$bank" --run "$OUT/train/$key" --output "$OUT/$bank/$key" || exit 1
    done
  done
done

for bank in confirmation used72; do
  python -m reproduction.dpo.run generate --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
    --parent "$B17" --parent-sha256 "$B17_SHA" --bank "$bank" --output "$OUT/$bank/BASE" || exit 1
done
```

Add `--smoke` to `reference` and `train` with different output paths to try the original seven engineering exposures and one temporary update. The smoke checks zero initial KL and the `log(2)` initial preference loss. It never feeds its resulting adapter into a formal arm.

Local verification recomputed six reference scores exactly and ran one `REPAIR_DPO` update with seven exposures. A separate generation run from the archived B17 reproduced the tokens for all 108 judgments and 72 rewrites in the confirmation bank. Full retraining of all 12 branch arms and reevaluation of both banks remain pending. [Validation record](../validation.json)

Confirmation runs 108 judgments and 72 positive rewrites per model. The used72 bank runs 72 route judgments and 72 rewrites. All models use greedy generation, budgets 8/128, context 768, original English prompts, and token verification against the input bank. Keep every reply unchanged for evaluation. Refused positives may have a rewrite for component diagnosis, and a correct diagnostic reply cannot improve the actual pipeline score. Negative examples receive no action calls.

## Review, compare and interpret

Review each actual reply under the historical rubric. Core fidelity requires the intended object, imperative action and basket-interior destination. Exact target-string equality is insufficient. Record explicit sequencing and spatial constraints separately. The original review was by an assistant, with model identity hidden. [Frozen review rules](data/review-rubric.json)

Write a JSON file indexed by `BASE` and the twelve `ARM-seed` keys. Each object contains `records_sha256` from that generation's `result.json`, `core_preserved`, and `constraints_preserved`. The latter two objects map every one of the 72 positive `source_id` values to a boolean. Keep the text and rationale for your review in its accompanying notes. Compute the paired results after closing the review.

```sh
python -m reproduction.dpo.report --bank confirmation --generation-root "$OUT/confirmation" \
  --review "$OUT/confirmation-review.json" --output "$OUT/confirmation-report.json"
python -m reproduction.dpo.report --bank used72 --generation-root "$OUT/used72" \
  --review "$OUT/used72-review.json" --output "$OUT/used72-report.json"
```

The historical repair DPO gain over matched repair SFT was **1.67/72**, with a 95% paired interval crossing zero. Its used72 mean was 50/72 versus the B17 baseline of 51/72. On the confirmation negatives the matched SFT had 0/108 false executions across three seeds, versus 5/108 for repair DPO. These findings support studying pair quality and retaining a matched control. The branch provides text evidence and has no simulator runs. [Results and limitations](../../docs/dpo-ablation.md) · [Validation record](../validation.json)
