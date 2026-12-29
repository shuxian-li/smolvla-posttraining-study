# E: standard-English rewriting after action training

## Design and exact parent

E restores the complete **C6000** model: A10 judgment, B15 same-language rewriting, then 6,000 action-expert updates. It updates 62 shared-language LoRA tensors while freezing the 64 trained expert tensors, backbone, vision, connector, embedding, language head and auxiliary text tail. It starts a fresh optimizer. The historical C6000 adapter fingerprint is `74ad3f69843a7d79b1a7eb1505e00ae7b004e2d5c086408f9660585e5149191d`.

Do not replace C6000 with P0, A10 or B15 and call that a reproduction of this E stage. A fresh P0-to-E run needs the intervening action training, or an independently supplied matching C6000 complete adapter.

The original IDs, input strings and train/development splits match B. Training remains 171 judgments plus 99 rewrites, and development remains 84 judgments plus 48 positive rewrites. Only the 48 Chinese training rewrite targets and 24 Chinese development rewrite targets become English; English targets and judgment labels are unchanged.

The rewrite user prompt becomes English and asks for a concise, meaning-preserving English command. The historical system and judgment user prompts remain Chinese. E therefore is not an all-English-prompt model, and B-to-E is not an isolated dataset-only change: the starting checkpoint, rewrite prompt, stopping settings and action guard also differ.

## Training and generation

| Setting | Historical value |
|---|---|
| Optimizer | fresh AdamW, LR 3e-5, betas (0.9, 0.999), epsilon 1e-8 |
| Weight decay / clipping | 0 / 1 |
| Microbatch / accumulation | 1 / 4; actual-size final-group averaging |
| Seed / context | 20261018 / 768 |
| Per epoch | 171 judgment + 171 rewrite exposures; 342 / 86 updates |
| Supervision | answer plus EOS CE, prompt/padding labels -100 |
| Stopping | maximum 20, minimum 5, patience 3, improvement 0.001 |
| Development loss | 0.5 judgment mean CE + 0.5 positive-rewrite mean CE |
| Candidate audits | epoch 0, 5, 10, minimum CE and last, deduplicated |
| Greedy generation limits | judgment 8 tokens; rewrite 128 tokens |

The original 49,280-token tokenizer is retained. Actual EXECUTE triggers the rewrite used by the pipeline; a positive rewrite generated only after a false refusal remains an oracle diagnostic. Missing EOS is a model failure without regeneration. Negative examples stay text-only even if the judgment erroneously allows execution.

## Fresh execution

Set `C_ADAPTER` to the complete C6000 adapter file, `C_SHA` to its recorded digest, and `ACTION_INPUTS` to the verified C input directory. Use the same `P0`, `VLM`, and `RUNS` variables as in [stage A](A-decision.md). Pass `--input-manifest` to `generate` if C used a rebuilt, separately pinned bundle.

```sh
python -m reproduction.language.run validate --stage E
python -m reproduction.language.run train --stage E --policy-snapshot "$P0" --vlm-snapshot "$VLM" --parent "$C_ADAPTER" --parent-sha256 "$C_SHA" --output "$RUNS/E"
python -m reproduction.language.run generate --stage E --policy-snapshot "$P0" --vlm-snapshot "$VLM" --run "$RUNS/E" --action-inputs "$ACTION_INPUTS"
python -m reproduction.language.audit --run "$RUNS/E" --parent "$C_ADAPTER" --vlm-snapshot "$VLM"
python -m reproduction.language.run select --stage E --run "$RUNS/E" --review "$RUNS/E-review.json"
```

Epoch 0 is an exact copy of the supplied C6000 adapter. The full candidate generation command evaluates that untouched model with the English rewrite prompt and measures offline Flow for each candidate. If you only need the parent probe, use `generate --stage E --parent "$C_ADAPTER" --parent-sha256 "$C_SHA" --output "$RUNS/E0-probe"` with both snapshot paths and the action inputs. For an E semantic review, use the per-candidate JSON schema in [stage B](B-rewrite.md) and require an English output for both input languages.

`--smoke` performs one optimizer update when appended to the training command with a separate output path. The full E run and its fresh Flow and candidate generation audits remain pending.

## Eligibility, selection and historical result

Eligibility requires correct judgments **84/84**, valid decision formats **84/84**, and an action guard against the C6000 parent: canonical-English macro Flow ratio at most **1.05** and each task's canonical ratio at most **1.10**. Also require English strict preservation at least **21/24**, Chinese above **0/24**, and total above **21/48**. Rank eligible candidates by actual-pipeline strict preservation, lower rewrite CE, then earlier epoch. Do not raise or relax these thresholds after inspecting outputs.

The original run stopped at epoch 12 after **1,032 updates and 4,104 exposures**. Candidates 0/5/9/10/12 were audited. E9 and E12 both preserved 42/48; E9 had lower rewrite CE and was selected. The inherited E9 state represents 774 updates / 3,078 exposures, not all 12 consumed epochs.

| Same development bank | C6000 English-prompt probe / E0 | Selected E9 |
|---|---:|---:|
| Correct judgment | 84/84 | 84/84 |
| Valid decision format | 84/84 | 84/84 |
| English strict rewrite | 21/24 | 21/24 |
| Chinese-to-English strict rewrite | 0/24 | 21/24 |
| Actual-pipeline strict total | 21/48 | 42/48 |

Under the same English-target prompt the official P0 model passed **3/24 Chinese and 23/24 English**. E9 passed **21/24 in each language**. [Official P0 records](../../results/baseline/text.csv) · [Run the independent probes](../baseline/README.md#text-probes)

The Chinese **0/24 to 21/24** comparison uses C6000 with the same English rewrite prompt before E updates, not bare P0 and not B15's different same-language task. Two Chinese probe outputs lacked EOS and counted as failures. Three Chinese destination-relation failures remain at E9.

E9's canonical Flow macro ratio was **1.0169767866**; the per-task ratios were approximately 1.00787, 1.02712 and 1.01606, all inside the guard. Updating the shared language representation can still change actions even when expert parameters are frozen. Offline guard passage is not a robot-success result.

The historical E9 complete adapter fingerprint is `eae6ec3bfbb13d8bfc614486bcb4a8bbb4af22f40441995d423e5d4dabfd3267`. Raw generated text is retained. The later outer-ASCII-whitespace action interface is an inference boundary change, not E-stage retraining.

## Evidence and new-run acceptance

Original engineering/reload, training, actual generation, action guard and independent CPU audits completed. A new run must revalidate complete C6000 restoration, exact shared-object identity, frozen expert/base tensors, reply/EOS supervision, optimizer and RNG reload, balanced histories, actual independent decoding and the genuine action guard. Assistant semantic review must cover all candidate outputs; it is not exact target matching or independent human annotation.

The small development bank was used for stopping and selection, so its result is not a blind general-language test. This document records the concluded historical experiment, not an unexecuted claim that a new full GPU run has matched it. Portable historical counts and selection can already be replayed through [language-selection.json](../../results/language-selection.json); the full lineage and reproduction limits are in [language SFT](../../docs/language-sft.md).
