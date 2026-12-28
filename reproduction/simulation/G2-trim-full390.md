# G2: full390 normalized pipeline

**Verification status:** CPU bank validation and tests passed. One real TRIM rollout passed the independent CPU audit on the new backend. The complete G2 bank remains pending. The historical E9 result was 376/390 with TRIM and 355/390 with the original interface, with 23 improvements and two regressions (+5.38 pp). The 15-cluster 95% interval was [−1.03, +17.18] pp. [Smoke validation record](../validation.json)

## Design and current-run reuse

Use the identical390 original conditions and the same frozen adapter/backbone/tokenizer as F and G1. Each episode really judges, then on EXECUTE rewrites into English using the same language objects as the action model. Preserve the raw reply; normalize only its outer ASCII boundary before checking the action text. There is no gold substitution or reviewer editing.

Reuse exactly the eight completed TRIM_INTERFACE transactions from **this run's** G1 after checking adapter/backbone/tokenizer/input/source identity and their original completed-marker hashes. Their success and failure outcomes are both retained. Execute the remaining382 conditions once. F RAW, GOLD_EN and PIPELINE are read-only references from this same fresh run, not extra new environments or old E9 trajectories.

The complete four-path matrices contain1,560 results. The full sequential design has up to1,568 environments because G1 also performs eight additional original-interface reproduction controls. The eight G1 TRIM transactions are already included in the390 G2 denominator.

## Verification and acceptance

Completion requires390 unique results (382 new scheduled environments plus eight exact current-run references), unchanged weights, real route/token/EOS evidence, initial-state pairing, preserved full prediction/action/noise/video/physical evidence, and passed independent CPU audits. Blocked positive inputs remain failures with no environment. Negatives remain the36 text-only F records for this same model; they are not regenerated or executed in G2.

Report TRIM−PIPELINE (net interface effect), TRIM−GOLD_EN (reference gap) and TRIM−RAW (net rewrite/interface difference), with per-category and per-task counts and paired improvements/regressions. The implementation resamples five initialization clusters within each of the three tasks, keeping all expressions and both noises together,10,000 draws with NumPy `default_rng(20261101)`, and resets the RNG for each comparison.

No pass rule requires376 successes, a positive difference or statistical significance. Those are empirical findings, not engineering completion criteria. An interval crossing zero must be shown. Goal success remains distinct from semantic review of generated instructions and from independent physical certification of whole/once constraints. The bank is historical and correlated, and latency measurements do not establish fair real-time end-to-end acceleration.

Run with `python -m reproduction.simulation.evaluate run --stage G2` plus local arguments in the simulation README, after this run's F and G1 have completed and passed their independent audits. Old completed archives must not be used as a new output directory.

## Review actual action text

After G2 passes its independent audit, export each original instruction and distinct text actually sent to the action model. Review those pairs for object, imperative action and basket-interior destination. Record explicit constraints such as whole/once separately. Accept meaning-preserving wording. Use the actual text for review and keep any rationale alongside the verdict. Frontend blocks stay in the physical and semantic denominator.

```sh
python -m reproduction.simulation.semantic extract --run "$SIM_RUN" --output "$SIM_RUN/core-candidates.json"
python -m reproduction.simulation.semantic summarize --candidates "$SIM_RUN/core-candidates.json" \
  --review "$SIM_RUN/core-review.json" --output "$SIM_RUN/core-summary.json"
```

Provide `core-review.json` with `candidates_sha256` of the exported file and `labels` indexed by `review_id`. Each label contains `core_preserved`, `explicit_constraints_preserved` and a `reason`. The historical review found core meaning preserved in 370/390 conditions and both core meaning and goal success in 357/390. [Historical review](../../docs/closed-loop.md)
