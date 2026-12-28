# C. Frozen-language action expert

## Purpose and design

Start from the complete B15 adapter. Freeze the language, vision, and connector parameters. Train the 64 expert LoRA tensors against the native Flow Matching objective. The snapshot lineage, 27 approved instruction bindings, and paired training positions are fixed.

| Control | Design |
| --- | --- |
| Underlying training set | 112 episodes, 16,035 observations |
| Paired inputs | 24,000 positions with identical observation, demonstrated action, noise, and time across text views |
| Exposure schedule | Complementary original and approved rewrite views across phases, 24,000 exposures per view |
| Optimizer | 2 phases of 3,000 updates; AdamW restarts at the phase boundary; accumulation of 8; warmup 150 then cosine |
| Flow validation | 36 fixed observations × 5 text expressions at steps 0, 1,000, 3,000, 4,000, and 6,000 |

The released [binding file](action-map.json) is the original reviewed input. [The asset manifest](input-manifest.json) fixes the exact observation arrays, captions, exposure schedule, CPU noise, time, and vision cache used by the original experiment. The external asset directory must contain those ten paths with those byte digests. The original LIBERO dataset revision is pinned in the manifest. See [asset preparation](prepare-inputs.md) for verification and staging of the supplied archive.

## Run the experiment

Set these shell variables to the verified local asset paths. `P0` and `VLM` are snapshot directories. `B15` is the complete `adapter.safetensors` file. The expected historical B15 file SHA is `574633963b882f8fac35cdee77448565e7eb6529c44a907bd4b574a0cfa5b66d`. For a newly trained B15, supply the SHA reported by that run.

```sh
python -m reproduction.assets action-inputs "$ACTION_INPUTS"
python -m reproduction.action.train --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
  --parent "$B15" --parent-sha256 "$B15_SHA" --action-inputs "$ACTION_INPUTS" --output runs/C
python -m reproduction.action.audit --policy-snapshot "$P0" --vlm-snapshot "$VLM" \
  --parent "$B15" --action-inputs "$ACTION_INPUTS" --run runs/C
```

Adding `--smoke` to the train command performs one real optimizer update with the normal first eight exposures. Give the smoke run its own new output directory. Full runs retain each checkpoint and newly computed losses. The independent audit checks the exposure schedule and optimizer restart, reloads all five saved adapters, and recomputes the 900 items.

The local smoke verified the ten archived assets and completed one real update from B15 using four original and four rewrite exposures. It changed 32 expert tensors while the frozen digest stayed equal. The full 6,000-update run and 900-item reload audit remain pending in this package. [Smoke validation record](../validation.json)

If rebuilding from the pinned demonstrations, complete the input build first and pass the generated `--input-manifest` to training and to the independent audit. The run records the manifest digest and identifies those inputs as rebuilt. The historical archive remains available as a separate input mode. [Asset preparation](prepare-inputs.md)

## Historical conclusion and acceptance

The nine-group macro Flow loss fell from 0.24405491 to 0.06894847, a 71.7% relative reduction. The original audit reproduced the five checkpoint loss tables. These are action-model losses measured on fixed observations. [Archived action analysis](../../docs/action-training.md)

For a new run, report the five actual group-weighted means and the per-item audit agreement. The historical scores are comparison values. A new run from a newly trained B15 carries its own adapter SHA and may produce a different loss table.
