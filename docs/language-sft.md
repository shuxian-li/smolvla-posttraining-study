# Staged language SFT

The language experiments follow this checkpoint sequence.

`official P0 -> A10 decision -> B15 same-language rewrite -> C6000 action expert -> E9 English rewrite`

The final checkpoint uses shared language layers for execution judgment, standard-English rewriting, and action prediction. The action stage precedes Chinese-to-English SFT. The text-only DPO experiments branch from B17 and are documented in [DPO ablation](dpo-ablation.md).

Machine-readable counts, settings, selected checkpoint fingerprints, and original evidence hashes are in [language-sft.json](../results/language-sft.json). The action stage is documented in [action-training.md](action-training.md).

## Model and parameter ownership

- P0: `lerobot/smolvla_libero`, revision `31d453f7edd78c839a8bbc39744a292686daf0de`.
- VLM: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, revision `7b375e1b73b11138ff12fe22c8f2822d8fe03467`.
- The auxiliary 32-layer causal text decoder references the same lower 16 language layers used by the VLA. The additional 16 text layers remain frozen.
- LoRA rank 32, alpha 16, dropout 0. Only 62 shared-language LoRA tensors are trainable during A, B and E. The 64 action-expert LoRA tensors and the pretrained backbone, vision, connector, embedding and language head remain frozen during these language stages.
- Checkpoints save the complete 126-tensor adapter, optimizer and RNG state. The complete adapter retains the trained expert in the subsequent language checkpoint.
- The mainline uses the original 49,280-token tokenizer.

## Data and splits

| Task | Training rows | Development rows |
|---|---:|---:|
| Execution judgment | 171: EN 87 / ZH 84 | 84: EN 42 / ZH 42 |
| Positive rewrite | 99: EN 51 / ZH 48 | 48: EN 24 / ZH 24 |

Judgment training contains 99 `EXECUTE` and 72 `REFUSE` cases. Its development set contains 48 executable and 36 refusal cases. A uses judgment only. B and E use 270 training task rows over 219 distinct original strings, and 132 development task rows over 84 original strings. A positive original can have both a judgment row and a rewrite row, so task rows are not independent instructions.

B rewrites English to English and Chinese to Chinese. E preserves all original input IDs, input strings, ordering and splits: 48 Chinese training rewrite targets and 24 Chinese development rewrite targets become English. The 51 English training targets, 24 English development targets and all judgment labels stay unchanged.

Exact train/development input strings are disjoint in the recorded sets. Objects, semantic families and many answer forms are shared. The development scores come from the same split used for early stopping and checkpoint selection.

## Supervision and training

The language objective is next-token cross-entropy on the reply, including EOS. Prompt and padding labels use `-100`. Loss averages supervised answer positions. Replay balances task exposure.

Common settings are AdamW, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay 0, gradient clipping 1, microbatch 1, accumulation 4, seed `20261018`, and context length 768. Each stage starts a fresh optimizer. Temporary engineering updates and their independently reloaded states are checked, then discarded before formal training.

| Stage | Parent and objective | LR | Per epoch | Stop / selected |
|---|---|---:|---|---|
| A | P0; judgment only | `1e-4` | 171 exposures, 43 updates | stopped 14 / selected 10 |
| B | A10; same-language rewrite plus judgment replay | `3e-5` | 171 judgment + 171 rewrite exposures, 86 updates | stopped 15 / selected 15 |
| E | C6000; English rewrite plus judgment replay | `3e-5` | 171 judgment + 171 rewrite exposures, 86 updates | stopped 12 / selected 9 |

The 99 rewrite rows are shuffled and cycled to 171 rewrite exposures per B/E epoch. The final accumulation group has two examples and is averaged by its actual size.

A and B use maximum 50 epochs, minimum 10, patience 5 and minimum improvement 0.001. A stops on the mean complete-answer CE of the 84 development judgments. B uses half judgment mean CE and half rewrite mean CE. E uses maximum 20, minimum 5, patience 3 and the same 0.001 improvement threshold and two-task mean.

The consumed training budget and the selected checkpoint each have their own update and exposure counts.

| Stage | Consumed updates / exposures | Selected state updates / exposures |
|---|---:|---:|
| A | 602 / 2,394 | A10: 430 / 1,710 |
| B | 1,290 / 5,130 | B15: 1,290 / 5,130 |
| E | 1,032 / 4,104 | E9: 774 / 3,078 |

B reached its lowest CE at epoch 10. Its behavior-based selection rule selected B15.

## Prompts and actual execution

The historical system prompt and judgment user prompt were Chinese throughout A/B/E. B used a Chinese rewrite prompt requesting the same output language as the input. E changed the **rewrite user prompt** to English and requested standard-English commands for both input languages.

Decision and rewrite are two separate prompts applied to the same shared model: judgment gets at most 8 new tokens; rewriting gets at most 128. Greedy decoding uses the original chat template. Actual `EXECUTE` triggers the rewrite used by the pipeline. An additional rewrite generated after a false refusal is an oracle diagnostic and does not repair the pipeline score. Refusal examples remain text-only, including mistaken execution predictions. Missing EOS is a model failure without regeneration.

The generation records preserve raw text. The later [action interface](closed-loop.md) normalizes outer ASCII whitespace at inference.

## Direct probes of the official model

Before interpreting the checkpoint trajectory, compare P0 under each stage's own prompt. The 84-case development decision set includes the same 36 negatives used in the separate 75-case instruction-bank evaluation. P0 exhausted the eight-token allowance on every decision. A10 and E9 both returned 84/84 correct development labels. E9 also returned all 39 required execution and 36 refusal labels on the instruction bank. The negative cases were never submitted to the robot.

On 48 independent same-language prompts P0 returned 29 incomplete outputs and 19 JSON objects. B15 passed 44/48. On the separate English-target prompt P0 passed 3/24 Chinese and 23/24 English, compared with 21/24 in each language for E9. The two prompts answer different questions. [P0 token sequences and scores](../results/baseline/text.csv) · [Reproduction](../reproduction/baseline/README.md#text-probes)

## Results and checkpoint guard

| Node / task | Judgment | Valid decision format | EN rewrite | ZH rewrite |
|---|---:|---:|---:|---:|
| A10 decision | 84/84 | 84/84 | not trained here | not trained here |
| B15 same-language rewrite | 84/84 | 84/84 | 24/24 | 20/24 |
| C6000, English-prompt translation probe before E updates | 84/84 | 84/84 | 21/24 | 0/24 |
| E9 English rewrite | 84/84 | 84/84 | 21/24 | 21/24 |

The within-stage **0/24 to 21/24** comparison uses the same 24 Chinese positive development inputs under the English rewrite prompt, from the complete C6000 baseline to E9. Two baseline Chinese outputs lacked EOS and counted as failures. E9 retains three Chinese destination-relation failures. B15's 44/48 same-language score and E9's 42/48 English-rewrite score measure different tasks.

E audited epochs `0, 5, 9, 10, 12` under three eligibility checks.

1. Correct decisions and valid format on all 84 development judgments.
2. A canonical-English offline action Flow guard against C6000: macro ratio at most 1.05, and each task ratio at most 1.10.
3. English strict preservation at least 21/24, Chinese above 0/24, and total above 21/48.

Eligible candidates rank by actual-pipeline strict preservation, then lower rewrite CE, then earlier epoch. E9 and E12 both reached 42/48. E9's lower rewrite CE broke the tie. E9's canonical Flow macro ratio was **1.0169767866**. Its three task ratios were approximately **1.00787, 1.02712 and 1.01606**, all within the guard.

The expert stays frozen while its language-conditioned inputs can change. The guard measures that change through offline Flow loss. The closed-loop experiment separately measures task goals.

## Verification and public scope

Original independent audits checked the selected checkpoint hashes, optimizer steps, sampling, early stopping, frozen expert state, actual prompt/reply boundaries, EOS, decision parsing and denominators. Semantic judgments were made by the assistant reading actual outputs, with meaning-preserving synonyms allowed. They were not exact target-string matching or independent human annotation.

### Included outcome and selection replay

[language-audit.csv](../results/language-audit.csv) now exports 840 deidentified case outcomes: A10; B epochs 0, 5, 10 and 15; and E epochs 0, 5, 9, 10 and 12. Each node has the same 84 judgment cases. B and E additionally have 48 positive rewrite outcomes embedded in those case rows. This earlier CSV contains deidentified outcomes only. The separate P0 export adds source commands, P0 token sequences and the compared answers for its own probes.

The C6000 English-prompt probe and E epoch 0 reused one byte-identical original transaction. It appears once in the CSV as E0, with an explicit C-probe alias in [language-selection.json](../results/language-selection.json); it is not counted twice as new generation.

The CSV keeps decision completion and strict format flags, the parsed decision or `INVALID`, rewrite completion, actual rewrite routing and the original locked semantic label as separate fields. Optional rewrite fields are blank for cases without a positive rewrite target. Thus a correct oracle rewrite after a refusal remains outside the actual pipeline count.

The selection file pins the CSV SHA, original source fingerprints and all recorded epoch histories: 15 A loss entries, 16 B entries and 13 E entries. Deidentified per-case CE arrays permit recomputing development means, with A answer-token counts also supporting its token-weighted diagnostic. Candidate records carry decision/format counts, original strict semantic counts, rewrite CE and E's action-guard ratios. Applying the historical ranking rules reproduces A10, B15 and E9 without model execution.

This is an independently runnable **outcome aggregation and selection replay**, not a fresh semantic annotation or generation experiment. Completion and parser flags retain the historical audits' meaning. Without the original replies or token arrays, the public checker cannot independently reparse those replies, re-decode EOS or rejudge the assistant's semantic labels. These limits are separate from the numerical counts and ranking that can be recomputed from the shipped files.

The `results/` exports record fingerprints and compact facts. The runnable package adds the exact training and development texts, the fixed prompt logic and the GPU entry points. Historical checkpoint weights and full historical token dumps are external. `source_artifacts.file` values are provenance aliases. See the per-stage execution guides and the record of fresh bounded validation. [A decision](../reproduction/language/A-decision.md) · [B rewrite](../reproduction/language/B-rewrite.md) · [E English](../reproduction/language/E-english.md) · [Validation](../reproduction/validation.json)
