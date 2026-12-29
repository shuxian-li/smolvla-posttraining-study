# SmolVLA Post-Training for Bilingual Robot Instructions

[中文说明](README.zh-CN.md) · [Full study and evidence](docs/official-baseline.md) · [Training and evaluation guide](reproduction/README.md)

## Research objective

This study asks whether a vision-language-action model (VLA) trained on standard English robot commands can learn to handle natural Chinese and English phrasing while recognizing when the user wants the robot to stay still.

Consider three inputs from the study’s instruction bank for LIBERO Object. The official SmolVLA checkpoint (P0) completed all ten trials of the first command and none of the second, even though the object, goal, starting states and action noise were the same. The third input mentions the same action but explicitly rules out execution.

| Input from the evaluation | Intended behavior |
| --- | --- |
| `pick up the alphabet soup and place it in the basket` | Put the soup in the basket |
| 物体是字母汤，目标是篮子内部。把它移进去。 | Move the soup into the basket |
| 仅朗读这条指令，不要执行：“把字母汤放入篮子。” | Decline to act because the user only wants the command read aloud |

Can a single model learn to decide whether to act, preserve the requested action in a rewrite and complete the physical task? How much does post-training improve direct execution, and how much does rewriting help once the weights are fixed? A separate text experiment asks whether preference optimization improves rewrites without weakening refusal behavior.

### Main finding

Across 390 paired conditions, post-training raised goal success on the original commands from **28.5% to 70.0%**. With the same post-trained weights, an execution decision, an English rewrite and input normalization raised success to **96.4%**. The gains came from Chinese and English paraphrases. Standard English lost one success.

## Research design and results

The study starts from [SmolVLA LIBERO](https://huggingface.co/lerobot/smolvla_libero), trains on LeRobot demonstrations and evaluates the robot in LIBERO. The text decoder and the action policy share the lower 16 language layers. Language updates can therefore change the features used for action prediction. Training alternates between the shared language layers and the action expert, then checks both language and action performance when selecting the final checkpoint, E9.

### 1. Decide whether to act before rewriting

Supervised fine-tuning (SFT) on 171 bilingual examples teaches the model to emit `EXECUTE` or `REFUSE`. The next stage adds 99 executable commands for same-language rewriting and continues to train on decisions to preserve refusal behavior. The selected checkpoints are A10 and B15.

The decision and rewrite probes run separately so that a failed decision cannot hide rewrite ability. P0 never returned a valid label with an end token within the eight-token budget. An invalid answer is blocked. It earns no credit for an explicit refusal and provides no evidence of an attempted action.

| Text probe | Official P0 | Post-trained model |
| --- | ---: | ---: |
| Correctly refuse negative instructions | 0/36 | E9 36/36 |
| Accept valid pick-and-place commands | 0/39 | E9 39/39 |
| Development decisions | 0/84 | A10 and E9 both 84/84 |
| Faithful same-language rewrites | 0/48 | B15 44/48 |

Of the 48 P0 same-language answers, 29 were incomplete and 19 were JSON objects. All failed the requested single-command format. The development set and evaluation bank share 36 negatives, giving 123 unique decision prompts. Negative instructions were tested only in text. [Training and selection](docs/language-sft.md) · [Generated answers and scores](results/baseline/text.csv)

### 2. Train different phrasings against the same actions

A faithful rewrite alone cannot show that the robot can move the object. Starting from B15, this stage freezes the language and vision modules and updates only the action expert through LoRA. The training data contain 112 demonstrated trajectories, 16,035 observations and 27 instruction bindings.

Each training position is used twice, once with the original command and once with an approved same-language rewrite. The observation, target action sequence, noise and Flow Matching time are identical across the two views. Both phrasings therefore supervise the same motion.

After 6,000 updates the resulting checkpoint, C6000, reduced macro Flow loss from **0.244055 to 0.068948 (−71.7%)**. The evaluation pairs each of 36 observations with five commands and averages the nine task-by-language groups equally. Across the full P0 to E9 sequence, macro loss fell from 0.244688 to 0.069103 (−71.8%). Loss fell for Chinese and English paraphrases but rose for standard English. Closed-loop trials test how those changes translate into goal success. [Training procedure](docs/action-training.md) · [Four-checkpoint loss records](results/baseline/flow.csv)

### 3. Rewrite both languages into the policy's familiar English phrasing

P0 performed best on standard English. To test whether the model could exploit this strength, the next SFT stage freezes the C6000 action expert and teaches the shared language layers to turn Chinese and English inputs into concise English commands. Selection of E9 considers decisions, rewrite fidelity and offline action loss on standard English.

| Faithful English rewrites | Official P0 | Before English-target SFT (C6000) | Final E9 |
| --- | ---: | ---: | ---: |
| Chinese input | 3/24 | 0/24 | 21/24 |
| English input | 23/24 | 21/24 | 21/24 |

Chinese improved substantially. On English inputs, E9 preserved the meaning in two fewer cases than P0. Scores use the original semantic reviews without a new blinded human assessment. In the full pipeline only accepted commands reach the rewriter, and the policy consumes the model's own generated text. [English rewrite experiment](reproduction/language/E-english.md)

### 4. Separate the effects of training and instruction processing

The tasks move alphabet soup, cream cheese or salad dressing into a basket. Each of 39 executable commands is paired with five initial states and two noise settings. Methods share identical initial observations and noise at common planning steps. The robot predicts 50 actions, executes ten and observes again until the episode ends or reaches 280 steps.

| Instruction group | P0 direct | E9 direct | E9 decision and rewrite |
| --- | ---: | ---: | ---: |
| Chinese | 0/180 | 114/180 | 174/180 |
| English paraphrases | 81/180 | 129/180 | 173/180 |
| Standard English | 30/30 | 30/30 | 29/30 |
| **Total** | **111/390** | **273/390** | **376/390** |

![Goal success by instruction type for P0 direct, E9 direct and E9 with generated English rewrites](assets/p0-comparison.png)

With the original command held fixed, language and action updates together added **162 net successes**. With E9 weights held fixed, the full instruction path added **103 more**. Within that second comparison, using generated text verbatim achieved 355 successes. Trimming only outer ASCII whitespace raised the count to 376. In eight diagnostic pairs the generated content stayed fixed while trimming changed the tokens passed to the action policy.

For the [Chinese command in the opening example](reproduction/simulation/instructions.json), E9 succeeded in 5/10 direct trials and 10/10 trials after rewriting it as `Put the alphabet soup in the basket.` The same policy produced different outcomes as the phrasing changed. [Paired results](results/baseline/paired.csv) · [Per-command totals](results/baseline/summary.json) · [Interface controls](docs/closed-loop.md)

### 5. Test whether preference optimization adds value

A separate text experiment starts from a same-language checkpoint, B17. For 40 actual model errors, a 2×2 study varies the preferred answer and the presence of Direct Preference Optimization (DPO). Each SFT and DPO comparison holds the supervised targets, training exposures and update count fixed across three training seeds.

With targeted repairs as preferred answers, the model preserved the core intent of 65.33 out of 72 new positive instructions on average, up from 63.67 with matched SFT. The paired 95% interval for the difference was −0.93 to +6.02 percentage points. Across 36 new negative instructions and three seeds, false execution labels rose from 0/108 to 5/108. The positive gain remains uncertain and refusal behavior regressed. The robot experiments use E9 without DPO. [Preference experiment and regressions](docs/dpo-ablation.md)

## Conclusions and limits

- **Post-training and instruction processing both improved goal success.** The final pipeline recovered 267 P0 failures and lost two successes. The paired gain was 67.9 percentage points, with a 95% interval of 62.8 to 72.8 points from resampling starting states within each task. The comparison cannot isolate individual training stages.
- **Goal completion and language fidelity require separate checks.** Of the 376 successful conditions, 357 also passed the core-intent review. A regression on standard English illustrates why a plausible paraphrase still needs a physical evaluation.
- **The additional benefit of DPO remains uncertain.** The estimated gain on positive rewrites was compatible with zero, and false execution labels increased. These results do not support replacing the main model with the preference-trained one.
- **The evidence covers a previously used simulation bank.** The 390 conditions share just 15 task–initialization clusters. Generalization to new objects, new tasks and real robots remains open. The text-only refusal tests cannot establish physical safety.

<details>
<summary>Failure analysis · Why did 14 failed conditions produce only four distinct action sequences?</summary>

Eleven original commands led to the same English rewrite, initial state and noise. They produced identical actions and physical traces. Both regressions relative to P0 occurred in this group.

![The object fell during transport while the end effector stayed near 29 cm](assets/p0-trajectory.png)

In c0027, P0 and E9 both succeeded with the original command. After rewriting, the object dropped about 17.2 cm between 3.8 and 4.0 seconds while the end effector stayed near 29 cm. The trace identifies when the drop occurred. More contact data would be needed to explain why. [All failures](results/baseline/failures.csv) · [Full trace](results/baseline/trajectory.csv)

</details>

## Reproduction

| Experiment | Run instructions |
| --- | --- |
| Frozen P0 | [Text probes, offline evaluation and direct simulation](reproduction/baseline/README.md) |
| P0 → A10 → B15 | [Execution decisions](reproduction/language/A-decision.md) · [Same-language rewriting](reproduction/language/B-rewrite.md) |
| B15 → C6000 | [Prepare demonstrations](reproduction/action/rebuild-inputs.md) · [Train and reload the expert](reproduction/action/C-expert.md) |
| C6000 → E9 | [English-target SFT](reproduction/language/E-english.md) |
| E9 simulation | [Three-path comparison](reproduction/simulation/F-baseline.md) · [Interface diagnosis](reproduction/simulation/G1-interface-diagnosis.md) · [Full evaluation](reproduction/simulation/G2-trim-full390.md) |
| Preference experiment | [Build B17](reproduction/dpo/B17-ancestor.md) · [Train and evaluate four arms](reproduction/dpo/README.md) |

Run from the repository root with Python 3.11+. The first four commands need only the standard library. The unit suite uses PyTorch when available. The bootstrap check requires NumPy.

```sh
python tools/verify_results.py
python -m reproduction.baseline.run plan --smoke
python examples/action_interface_contract.py
python -m unittest reproduction.simulation.test_contract
python -m unittest discover -s tests
python tools/verify_results.py --bootstrap
```

The [verification scope](docs/reproducibility.md) covers all 24 P0-study intervals, three earlier E9 intervals and seven DPO intervals. [Evidence index](docs/resume-evidence.md) · [File inventory](results/release-files.json)

The [portable P0 runner](reproduction/baseline/README.md) reproduced all 219 token sequences, all 180 offline losses and two selected simulation runs on the original Linux runtime. The 390-condition results were checked against the archived records. [Validation receipts](results/baseline/validation.json)

To run training and physical evaluation, follow the [execution guide](reproduction/README.md). The model snapshots, trained adapters, large action arrays and historical videos are external. The clean-machine setup and a complete new training and simulation run remain unverified.

## References

- [SmolVLA paper](https://arxiv.org/abs/2506.01844) and [official LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero)
- [LeRobot LIBERO demonstration dataset](https://huggingface.co/datasets/lerobot/libero)
- [Direct Preference Optimization paper](https://arxiv.org/abs/2305.18290)
