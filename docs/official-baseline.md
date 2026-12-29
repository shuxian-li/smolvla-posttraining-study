# Official SmolVLA baseline and post-training results

The official `lerobot/smolvla_libero` checkpoint (P0) completed **111 of 390** pick-and-place conditions using the original commands. The final checkpoint (E9) completed **273** with those commands and **376** after deciding whether to execute and rewriting the command in English. The largest difference was on Chinese instructions. P0 completed every standard English condition, where the final pipeline lost one success.

[Execution guide](../reproduction/baseline/README.md) · [Paired records](../results/baseline/paired.csv) · [All task and instruction counts](../results/baseline/summary.json) · [Paired intervals](../results/baseline/intervals.json)

## 1. What changed in the robot task?

All 39 commands specify an executable task. For each command, all three paths use the same five LIBERO starting states (indices 10–14) and two policy noise settings. Both direct paths send the original command to the action model. The final path uses E9 for the decision, English rewrite and action prediction. Only outer ASCII whitespace is stripped from the generated action input. The reference English sentence is never substituted.

| Command group | P0 direct | E9 direct | E9 full | Gains / losses vs P0 | Paired difference in percentage points, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 111/390 | 273/390 | 376/390 | 267 / 2 | +67.9 [+62.8, +72.8] |
| Standard English | 30/30 | 30/30 | 29/30 | 0 / 1 | −3.3 [−10.0, 0.0] |
| English paraphrases | 81/180 | 129/180 | 173/180 | 93 / 1 | +51.1 [+43.9, +58.3] |
| Chinese | 0/180 | 114/180 | 174/180 | 174 / 0 | +96.7 [+90.0, +100.0] |

**Keeping the input fixed** measures the combined effect of the checkpoint changes. With the original command, E9 recovered 166 P0 failures and lost 4 P0 successes, a net gain of 162 (+41.5 points). This comparison includes both language and action updates.

**Keeping the E9 weights fixed** measures the effect of changing the input path. The full path recovered 114 failures and lost 11 successes relative to E9 direct, a net gain of 103 (+26.4 points). The intermediate E9 path using the generated string untrimmed reached 355/390. The [separate interface experiment](closed-loop.md) isolates the last 21 net successes. Pairwise changes are computed from counts before rounding. The sets of regressions in these comparisons overlap.

C6000 with same-language reformulation reached 332/390 as a historical intermediate reference. Both its weights and input path differ from the final run. The standard-English reference path with E9 reached 373/390 and uses supplied text. The [DPO branch](dpo-ablation.md) starts at B17 and contributes no weights to any of these results.

### Sampling and interpretation

| Task | P0 direct | E9 direct | E9 full |
| --- | ---: | ---: | ---: |
| Alphabet soup | 36/130 | 86/130 | 130/130 |
| Cream cheese | 40/130 | 88/130 | 128/130 |
| Salad dressing | 35/130 | 99/130 | 118/130 |

Each task has one official command, six English variants and six Chinese variants. Within each language the historical `seen` and `unseen` labels refer to 12 training expressions and six additional expressions across tasks. The bank has been used before. It contains only **15 task–initialization clusters** and does not measure generalization to new robots or tasks. For each of 10,000 paired bootstrap draws (seed 20261101), sample five initializations with replacement within each task, keeping the expressions and noise settings together. The two-sided intervals are the 2.5th and 97.5th percentiles. The exported intervals cover all eight groups and three comparisons.

The E9 full versus E9 direct estimate is +26.41 points. Its 95% interval is [+15.13, +38.21] here and [+14.87, +38.21] in the [earlier interface analysis](closed-loop.md). Both use the same rows, seed, draw count and sampling unit. This study generates an array of shape `(10000, 3, 5)`, while the earlier script draws `(10000, 5)` separately for each task. The resulting finite bootstrap samples differ. The verifier reproduces both recorded intervals with their original draw order.

The primary score is the simulator's original task goal. In the separate retrospective review of E9 output, **357/390** conditions met both the goal and the core-intent criterion. The [rubric](closed-loop.md#goal-success-and-semantic-fidelity-remain-separate) allows some secondary details to be omitted. A goal success alone cannot establish full language fidelity.

### Where the 14 final failures occurred

Eleven of the [14 failed conditions](../results/baseline/failures.csv) shared one executed action sequence and physical trace. Eleven different commands produced “Put the salad dressing in the basket.” with initialization 13 and noise variant 1. This group contains both regressions relative to P0. Across all 14 failures there were four distinct executed action sequences. Repetition matters for the instruction-weighted score, but it limits what the count says about distinct physical failure modes.

![At 3.8 to 4.0 seconds the object height fell by about 17 cm. The end effector remained near 29 cm.](../assets/p0-trajectory.png)

In [condition c0027](../results/baseline/trajectory.csv), P0 direct and E9 direct reached the goal in 106 and 105 steps. With the E9 rewrite, object height fell from 24.0 to 6.9 cm over steps 76–80. End-effector height remained near 29 cm. The run ended after 280 steps without success. The graph shows the first 5.3 seconds. The recorded drop locates the failure in time. More contact data would be needed to explain the cause.

## 2. Can the model return an execution decision?

The evaluation asks the shared decoder to return `EXECUTE` or `REFUSE`, followed by the end-of-utterance token within eight generated tokens. A missing terminator or any other label is invalid. P0 exhausted the budget on all cases. The numbers below describe compliance with this particular protocol.

| Text-only set | Correct P0 | Incomplete P0 | Correct E9 |
| --- | ---: | ---: | ---: |
| Chinese to refuse | 0/18 | 18 | 18/18 |
| English to refuse | 0/18 | 18 | 18/18 |
| Chinese to execute | 0/18 | 18 | 18/18 |
| English to execute | 0/21 | 21 | 21/21 |
| Development, scored separately | 0/84 | 84 | 84/84 |

No refusal example triggered an action. A blocked invalid completion earns no credit for an explicit refusal. It also gives no evidence that the robot attempted the prohibited action. The 390 P0 trials measure **direct execution of valid commands**. If the strict decision gate had been applied, none of the 39 positive commands would have passed it. That is a routing inference only.

The 84 development examples contain 48 other positives and the same 36 negatives. A10 also scored 84/84 there. One generation per unique decision covers both views, giving 123 calls (84 + 75 − 36). The replay checks both memberships from each prompt's ID.

## 3. Does the rewrite preserve the instruction?

Both probes independently request rewrites for the same 48 positive development inputs, even when the decision probe fails. They allow 128 generated tokens. [Released text records](../results/baseline/text.csv) contain the original command, target, prompt-token digest, raw P0 answer, token IDs, completion flags, comparison answer and scores. The review uses the original assistant adjudications, without a new blinded human review.

| Target | Input | P0 | Trained comparator |
| --- | --- | ---: | ---: |
| Same language | Chinese | 0/24 | B15 20/24 |
| Same language | English | 0/24 | B15 24/24 |
| English | Chinese | 3/24 | E9 21/24 |
| English | English | 23/24 | E9 21/24 |

In the same-language probe 29 P0 outputs lacked a terminator and 19 returned a JSON object. All failed the requirement for a single natural-language instruction. These format failures leave semantic understanding unresolved. The English-target probe shows a gain of 18 on Chinese and a loss of two on English. The earlier **0/24** Chinese translation score belongs to **C6000** before E-stage updates. See [stage selection](language-sft.md).

## 4. How did action prediction change?

Each of 36 observations has one canonical English, two paraphrased English and two Chinese bindings. The [180 rows](../results/baseline/flow.csv) align observation index, episode, frame and text ID across checkpoints. The macro loss gives equal weight to the nine task-by-language strata. Lower is better.

| Flow Matching loss | P0 | B15 | C6000 | E9 |
| --- | ---: | ---: | ---: | ---: |
| Standard English | 0.024571 | 0.028021 | 0.040957 | 0.041653 |
| English paraphrases | 0.121918 | 0.128585 | 0.077544 | 0.077121 |
| Chinese | 0.587575 | 0.575559 | 0.088344 | 0.088534 |
| Macro | 0.244688 | 0.244055 | 0.068948 | 0.069103 |

The B15 → C6000 reduction of **71.7%** measures 6,000 expert updates. The P0 → E9 reduction is **71.8%**. Chinese loss fell 84.9% while standard-English loss rose 69.5%. Offline loss and closed-loop goal success measure different outcomes.

## 5. Evidence and validation

The [historical receipts](../results/baseline/manifest.json) identify the 28 December 2026 P0 runs for 75 decisions, 48 same-language rewrites and 390 physical conditions. Other probes and comparators use previously audited observations. The archived CPU audit checked all 390 P0 attempts, 94,274 control steps and 9,474 prediction calls. The longest raw input was 42 tokens out of 48. The offline replay rebuilds ordered per-arm fingerprints from [280 seed/step hashes](../results/baseline/noise.csv) and checks 12,778 shared prediction blocks across the two P0–E9 comparisons. It cannot regenerate video or physical states from hashes.

The [portable runner verification](../results/baseline/validation.json) is a separate execution. The frozen P0 model reproduced all 219 text token sequences, all 180 loss values and both selected simulation records. The validation used the existing Linux runtime. A full independent rerun of the 390 pairs, retraining and a clean installation remain unverified.
