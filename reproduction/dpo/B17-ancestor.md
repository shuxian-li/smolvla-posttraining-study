# Rebuild the B17 starting checkpoint

The DPO study starts from P0 → English-prompt A14 → English-prompt B17. The mainline A10 and B15 use different prompts. B17 retains the source language when rewriting, including Chinese inputs.

## Inputs and design

| Stage | Training | Development | Update schedule |
| --- | --- | --- | --- |
| A | 171 original execute/refuse rows | 84 judgment originals | 171 exposures and 43 updates per epoch, with LR `1e-4` |
| B | Same 171 judgment rows and 117 rewrites, including 99 legacy and 18 retained additions | Same 84 judgment originals and 66 rewrites, including 48 legacy and 18 retained additions | 171 judgment and 171 rewrite exposures per epoch, 86 updates, with LR `3e-5` |

The B stage excludes the three removed new templates and the 60 new judgment rows. The 18 new development rewrite originals require a real execute/refuse route. Their judgment outputs have no gold label and stay outside the 84-case decision denominator.

The exact train and development rows, complete English prompts, deterministic schedule fingerprints, parent protocol fingerprints and checkpoint hashes are stored in [the ancestry settings](ancestry/settings.json). Each stage starts a fresh AdamW and updates the 62 shared-language LoRA tensors. All 64 expert LoRA tensors, other model parameters and buffers stay frozen. The model has the original tokenizer, LoRA rank 32 and alpha 16. Reply and EOS tokens alone contribute to CE. Seed `20261018`, microbatch 1, accumulation 4, weight decay 0, clipping at 1 and the 768-token context apply throughout. The last update uses the actual group size. The two B tasks have equal weight in the development CE. Epoch cap 50, minimum 10, patience 5 and delta `.001` determine stopping.

## Execute

Resolve the two pinned snapshots as described in the [execution guide](../README.md). From the repository root, set `P0` and `VLM` to their paths and `A_RUN` and `B_RUN` to new output directories outside the checkout.

```sh
python -m reproduction.dpo.ancestor validate --stage A
python -m reproduction.dpo.ancestor validate --stage B
python -m reproduction.dpo.ancestor train --stage A --policy-snapshot "$P0" --vlm-snapshot "$VLM" --output "$A_RUN"
python -m reproduction.dpo.ancestor generate --stage A --policy-snapshot "$P0" --vlm-snapshot "$VLM" --run "$A_RUN"
python -m reproduction.dpo.ancestor select --stage A --run "$A_RUN"
```

Set `A_ADAPTER` to the checkpoint path in the new A `selection.json`, resolved relative to `A_RUN`. Set `A_SHA` to its `selected.adapter_sha256`. The B launcher also accepts the historical A14 checkpoint file and its exact SHA when available.

```sh
python -m reproduction.dpo.ancestor train --stage B --policy-snapshot "$P0" --vlm-snapshot "$VLM" --parent "$A_ADAPTER" --parent-sha256 "$A_SHA" --output "$B_RUN"
python -m reproduction.dpo.ancestor generate --stage B --policy-snapshot "$P0" --vlm-snapshot "$VLM" --run "$B_RUN"
python -m reproduction.dpo.ancestor select --stage B --run "$B_RUN" --review "$B_REVIEW"
```

`generate` evaluates the fixed candidate schedule and saves actual prompt IDs, output IDs, EOS state and decoded text. A candidates are epochs 5, 7, 12, the lowest-CE epoch and the last epoch, deduplicated. B candidates are 0, 5, 10, lowest CE and last. Only reached epochs count. Decisions use eight new tokens, rewrites use 128. Each B epoch retains 66 positive references, including outputs after a failed decision for oracle diagnosis. The selection counts only rewrites emitted through the actual route. An incomplete output contributes zero. B epoch 0 uses fresh generation from the exact selected A weights.

`B_REVIEW` is JSON keyed by candidate epoch. Each epoch has `records_sha256` from that epoch's `generation/epochN/result.json` and `core_preserved`, an object mapping all 66 positive `source_id` values to Boolean verdicts. Review the original, actual and gold texts for the object, action, destination and central spatial or other necessary constraints. Use the same rule for every candidate and label incomplete replies false. Similar wording can carry different meanings and equivalent wording can differ from the reference string.

The selected checkpoints and fresh optimizer states live in the run directory. `--smoke` performs one real four-exposure update in its own new directory and is excluded from candidate selection.

## Historical conclusion and current verification

- A stopped at epoch 16 after 688 updates and 2,736 exposures. A14 was selected by minimum development reply CE, with 83/84 judgments correct and 84/84 in valid format. The 84/84 qualification gate applies later to B.
- B stopped at epoch 22 after 1,892 updates and 7,524 exposures. Selection required 84/84 decision accuracy and valid format, then maximized pipeline core fidelity and broke ties by lower rewrite CE and earlier epoch. B17 scored 58/66 on the actual pipeline, with 23/24 legacy English, 22/24 legacy Chinese, 4/9 new English and 9/9 new Chinese. These are development outcomes of the language checkpoint used in the subsequent DPO study. The separate sealed rewrite bank was unused in the ancestry experiment.
- The packaged CPU checks verified all four exact data files, every prompt and all 100 archived epoch schedules. The portable ancestry retraining and candidate generation require a fresh CUDA run. `selection.json` reports both the fresh and archived selected adapter identities. The B17 checkpoint used in the original DPO comparison has SHA-256 `c343a1e9b705a6232141ac648e942ec89c1cb6141975321302079d2de9bc0df0`. [DPO historical results](../../docs/dpo-ablation.md)
