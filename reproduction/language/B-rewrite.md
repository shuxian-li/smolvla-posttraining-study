# B: same-language rewriting with judgment replay

## Design

Restore the selected complete A10 adapter into the pinned P0 architecture. Start a new AdamW; do not inherit A's optimizer or an engineering update. Only the 62 shared-language LoRA tensors train. The expert's 64 LoRA tensors and all other model parameters remain frozen. Retain the original tokenizer and Chinese system, judgment and same-language rewrite prompts.

Training has 171 judgments and 99 positive rewrites: 270 task rows over 219 distinct original strings. Rewrites are EN 51 / ZH 48. Development has 84 judgments and 48 positive rewrites, EN 24 / ZH 24. B rewrites English to English and Chinese to Chinese. It is not the later Chinese-to-English stage.

Each epoch shuffles the judgment and rewrite pools independently, cycles the 99 rewrites to 171 exposures, and alternates the two tasks. The result is 171 judgment plus 171 rewrite exposures: 342 exposures and 86 updates per epoch. Equal task exposure does not guarantee equal gradient magnitudes.

| Setting | Historical value |
|---|---|
| Optimizer | fresh AdamW, LR 3e-5, betas (0.9, 0.999), epsilon 1e-8 |
| Weight decay / clipping | 0 / 1 |
| Microbatch / accumulation | 1 / 4; final two examples averaged by two |
| Seed / context | 20261018 / 768 |
| Supervision | reply plus EOS only; prompt/padding labels -100 |
| Stopping | maximum 50, minimum 10, patience 5, improvement 0.001 |
| Development loss | 0.5 judgment mean CE + 0.5 positive-rewrite mean CE |
| Generation | greedy; decision 8 and rewrite 128 new-token limits |

## Fresh execution

Set `A_ADAPTER` to the complete selected adapter file from A and `A_SHA` to its recorded digest. The historical A10 adapter fingerprint is `07821c5b6d3fff3dd4baca6b053aad107682fbbe8f843a9953b8794b96370e12`. Use the same pinned `P0`, `VLM`, and `RUNS` variables as in [stage A](A-decision.md).

```sh
python -m reproduction.language.run validate --stage B
python -m reproduction.language.run train --stage B --policy-snapshot "$P0" --vlm-snapshot "$VLM" --parent "$A_ADAPTER" --parent-sha256 "$A_SHA" --output "$RUNS/B"
python -m reproduction.language.run generate --stage B --policy-snapshot "$P0" --vlm-snapshot "$VLM" --run "$RUNS/B"
python -m reproduction.language.audit --run "$RUNS/B" --parent "$A_ADAPTER" --vlm-snapshot "$VLM"
python -m reproduction.language.run select --stage B --run "$RUNS/B" --review "$RUNS/B-review.json"
```

`--smoke` performs one optimizer update when appended to the training command with a separate output path. The full B run and its candidate generation remain pending.

Review every `generation/epoch*/records.json` under the B run directory before selection. For each candidate, enter the `records_sha256` from that epoch's `result.json` and one boolean per positive `source_id`, including incomplete outputs. The file is indexed by epoch as a JSON string. Replace the example values and include all candidate epochs and all 48 positive IDs for each.

```json
{"15": {"records_sha256": "<generation record SHA-256>", "strict_preserved": {"<positive source_id>": true}}}
```

Judge the actual output against the original meaning and requested language. Accept synonyms that retain the object, action, destination, spatial relationships, negation, and explicit constraints. Mark a missing action or destination relation, changed object, unpreserved explicit constraint, or incomplete generation as a failure. Keep oracle-only responses separate from the actual routed score. The review is semantic adjudication by the reviewer.

## Selection and historical conclusion

Require 84/84 correct judgments and 84/84 valid decision formats before ranking a candidate. Rank eligible nodes by actual-pipeline preserving rewrites out of 48, then lower rewrite CE, then earlier epoch. An extra correct oracle rewrite after a false refusal does not repair the actual pipeline score. Missing EOS is a failure without regeneration; negative cases never receive actions.

The original run stopped at epoch 15: **1,290 updates and 5,130 exposures**. The minimum-CE epoch was 10, while behavior-based selection chose **B15**. B15 retained judgment/format **84/84** and strict same-language preservation **44/48**, comprising EN **24/24** and ZH **20/24**. Two ambiguous Chinese outputs and other errors were retained rather than silently accepted. These scores are not the E9 translation scores.

The historical complete B15 adapter fingerprint is `574633963b882f8fac35cdee77448565e7eb6529c44a907bd4b574a0cfa5b66d`. C restores this model and trains the expert while freezing language. B17 belongs to a separate English-prompt research lineage and must not be substituted for this B15 node.

The full audit checks the parent adapter and unchanged expert tensors, all 342-exposure schedules and optimizer steps, and development-loss replay. Generation checks actual prompt boundaries and EOS from reloaded checkpoints. The loss curve and the semantic review supply separate inputs to selection. [Language SFT](../../docs/language-sft.md) · [Selection replay](../../results/language-selection.json)
