# F: same-checkpoint RAW / GOLD_EN / PIPELINE

**Verification status:** CPU bank validation and tests passed. The shared backend has a verified GPU preflight and one audited TRIM rollout. The full F stage remains pending. Historical E9 reference values are RAW 273/390, GOLD_EN 373/390 and PIPELINE 355/390. [Smoke validation record](../validation.json)

## Design

Use the same complete, frozen E-stage adapter and official P0/VLM snapshots for every path:

- RAW sends the exact original instruction to the action preprocessor. Preserve the native 48-token handling and record the untruncated encoding and actual processed tokens; do not manually shorten Chinese.
- GOLD_EN sends the approved standard English from `instructions.json`. This is an oracle input reference, not a real translator.
- PIPELINE calls the real shared language decoder first for EXECUTE/REFUSE (8 tokens), then on actual EXECUTE for an English command (128 tokens). The original generated string, including boundary whitespace, enters the action model. No gold fallback.

Each path evaluates the exact390 bank. The original first30 batch contains official6 and the two historical additional families24, all at init10/11 and noise0. The remaining360 follow. This is a scheduling split only; the full bank is authorized in advance and is not expanded or truncated according to the first batch's score.

All task/initial-state/noise pairs are fixed by `conditions.json`. Fresh RAW transactions establish their own initial-observation hashes; GOLD_EN and PIPELINE must match those hashes. No old baseline trajectory is required to establish the new pairing. The36 negatives are generated once with the real frontend and receive zero action/environment calls, even after an incorrect EXECUTE.

## Historical accounting and fresh accounting

Historical F had1,170 complete path results but1,092 new environments: RAW384+6 prior, GOLD354+36 prior, PIPELINE354+36 prior. The reused RAW cases were official commands at init10/11/noise0; the two36-case sets were Chinese commands at those initializations. Historical negative records were reused.

Fresh F imports none of these old outputs. It schedules1,170 positive path results and36 new negative-text records. Actual environments can be fewer than1,170 if the frontend blocks positive cases; those cases remain failures in the390 denominator.

## Verification and acceptance

Completion requires390 unique outcomes per path; unchanged model parameters; the same fresh RAW initial-observation hash for corresponding executed paths; actual prompt/output token and EOS verification; complete prediction/action/noise/video/physical evidence for every environment;36 unique negative-text records with zero action calls; and independent CPU audit subprocess exits of zero.

REFUSE, invalid decision, missing EOS, empty/non-English rewrite and action-token overflow count as model failures, with zero environments. A technical exception is not relabeled as a model refusal and stops the stage with its evidence preserved. Success counts273/373/355 are not asserted, and no completed failure is retried. Original task-goal success does not certify extra whole/once language constraints.

Run with `python -m reproduction.simulation.evaluate run --stage F` plus the local asset/output arguments in the simulation README. A real passed cache preflight for the same adapter, sources and inputs is required first.
