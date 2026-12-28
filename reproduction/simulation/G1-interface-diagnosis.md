# G1: eight paired interface conditions

**Verification status:** CPU bank validation and tests passed. The shared backend has a verified GPU preflight and one audited TRIM rollout. The complete eight-pair G1 comparison remains pending. The historical G1 ran 16 environments and found 3/8 → 6/8, with three improvements and zero regressions. [Smoke validation record](../validation.json)

## Fixed diagnostic bank

`diagnosis-cases.json` references eight existing390 condition IDs, not new expressions. The first five cover five known failed full-action trajectories; the last three are successful retention controls:

1. `train_direct_deposit_en_t2/init14/noise0`
2. `train_direct_deposit_en_t2/init14/noise1`
3. `canonical_t2/init13/noise1`
4. `canonical_t2/init14/noise0`
5. `canonical_t2/init14/noise1`
6. `canonical_t0/init14/noise1`
7. `canonical_t1/init14/noise1`
8. `canonical_t2/init10/noise0`

The cases were selected from an already used bank. They are a mechanism diagnostic, not an unbiased estimate of390-condition performance. They stay fixed when evaluating a newly trained model; do not replace them with whichever new cases fail.

## Single changed variable

Both branches really call the shared decoder for judgment and English rewriting. ORIGINAL_INTERFACE passes the generated string unchanged. TRIM_INTERFACE removes only outer ASCII space/tab/CR/LF after completion, preserving original output evidence, punctuation, quotes, internal whitespace and content. The actual action text is then checked for format and the48-token limit. Refused, invalid or incomplete outputs never enter the environment.

All weights, prompts, tokenizer, initial observations, noise and physics settings are otherwise shared. Fresh F PIPELINE and GOLD_EN are the references; no old trajectory or model score is imported. The actual original/trim generations may be equal or differ, and that observation is reported rather than assumed.

## Verification and interpretation

The historical diagnostic found identical raw generated text8/8, new-original versus prior PIPELINE full-action hashes8/8, and TRIM versus GOLD_EN action-token/full-action/full-prediction-chunk hashes8/8. “35→5” in the preceding failure analysis means35 failed conditions deduplicated into five action trajectories; it never meant five remaining failures.

The new stage completes only with16 unique outcomes, fresh same-model reference binding, all executed initial states paired, unchanged weights and passed independent token/physical/action/noise/video audits. To claim that the **bitwise diagnostic result** was reproduced, all eight corresponding token/action/chunk comparisons and generated-text identities must actually match. A complete new experiment with different comparisons remains a measured result and must be reported as different; do not rerun it until a desired comparison passes.

Historical3/8→6/8 is not an acceptance score threshold. A new model can produce different failures, successes or wording. Frontend failures retain their positive denominator and are listed without invented trajectories.

Run with `python -m reproduction.simulation.evaluate run --stage G1` plus the local arguments in the simulation README, after this same run's F completion and real cache preflight.
