# Reproduce the official P0 comparison

[Study results](../../docs/official-baseline.md) · [Evidence manifest](../../results/baseline/manifest.json) · [Local validation](../../results/baseline/validation.json) · [Model and runtime setup](../README.md)

Run from the repository root. The commands below use Bash. Choose a new output directory outside the checkout for each execution. The release inventory rejects unexpected files. No command needs the private experiment archive.

## A. Replay the archived results on CPU

Python 3.11+ suffices for the first three commands. The last two use NumPy. The plotter additionally needs Matplotlib.

```sh
RUNS="../smolvla-runs"
python -m reproduction.baseline.run plan --smoke
python -m reproduction.baseline.analysis
python -m unittest discover -s tests -p 'test_official_baseline.py'
python -m reproduction.baseline.analysis --bootstrap
python -m reproduction.baseline.analysis --bootstrap --output "$RUNS/rebuilt"
python tools/plot_baseline.py --output "$RUNS/figures"
```

Omit `--smoke` from `plan` to list the full set of 390 condition IDs. A plan uses the fixed [input bank](../simulation/README.md) without selecting cases by their outcomes. With no `--output`, the analysis checks data digests, joins to the old E9 rows, reconstructs scores and compares them to the archived summaries. With `--output` it writes new JSON files and refuses to overwrite existing folders. `python tools/verify_results.py --bootstrap` checks this comparison along with the original studies.

| File in [results/baseline](../../results/baseline) | What the replay checks |
| --- | --- |
| `text.csv` | Rebuilds the 219 inputs, both decision memberships, EOS boundaries and scores. Reuses stored semantic judgments for rewrites. |
| `flow.csv` | Matches 180 observation and instruction keys per model. Checks B15 and C6000 against the historical action curve and computes nine equally weighted strata. |
| `paired.csv` | Matches each unique condition to its original E9 markers, initial observation, task and instruction. `init` uses 10–14, while `init_index` in the older CSV uses 0–4. `c6000_same` is an extra historical control. |
| `noise.csv` | Rebuilds each arm's SHA-256 over the concatenated lowercase hexadecimal hashes in control-step order. The two arm comparisons use the common prediction prefix. |
| `failures.csv` and `trajectory.csv` | Links all 14 final failures to their inputs and physical fingerprints. Replays the complete three-path c0027 heights and distances from the initial frame. |
| `summary.json` and `intervals.json` | Compares group, task and instruction totals and the 24 paired bootstrap intervals. |
| `manifest.json` and `validation.json` | Separates the archived 390-run audit from the smaller fresh execution. The checked-in receipts record code and input identities at verification time. |

Six incomplete P0 outputs end in the Unicode replacement character U+FFFD. The token budget cut off four decision answers and two same-language rewrites in the middle of a decoded character. The released CSV preserves the tokenizer output and token IDs. The live audit reproduced all six strings.

The replay does not infer new semantic ratings, execute a GPU model, decode historical videos or reconstruct original tensors from their hashes.

## B. Run the frozen model

Use the [recorded Linux environment](../environment.json) with CUDA and the [pinned models](../README.md#environment-and-local-assets). The official P0 loader freezes all parameters. It loads no adapters, performs no optimizer steps, and compares the full parameter digest before and after execution. The default lookup uses only the local cache. If using explicit snapshots, pass both paths to each run and to the text and simulation audits.

```sh
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
RUNS="../smolvla-runs"
python -m reproduction.assets models
# Set P0 and VLM to the two verified snapshot directories printed above.
python -m reproduction.assets verify-models "$P0" "$VLM"
models=(--policy-snapshot "$P0" --vlm-snapshot "$VLM")
```

### Text probes

```sh
python -m reproduction.baseline.run text "${models[@]}" --output "$RUNS/p0-text"
python -m reproduction.baseline.audit "${models[@]}" --run "$RUNS/p0-text"
```

`text.json` stores prompt and output IDs, decoded strings and completion flags. The 123 decision calls cover 84 development and 75 evaluation cases with 36 shared refusal prompts. Each positive development input also receives a same-language and an English-target prompt independently. These 96 calls bypass the decision gate. There are zero action calls. The CPU audit decodes with the pinned tokenizer and reports changed rewrites in `changed_rewrites_for_review`. Review a changed answer before assigning credit. Historical scores are reference observations, never a pass threshold for a fresh model.

### Offline action prediction

Set `ACTION_INPUTS` to the complete ten-file [action dataset](../action/rebuild-inputs.md). The commands use the archived manifest by default. When using a complete rebuild, set `INPUT_MANIFEST` to the new `input-manifest.json` before creating the `inputs` array. A small cache smoke sample cannot supply the full evaluation.

```sh
inputs=(--action-inputs "$ACTION_INPUTS")
if [[ -n "${INPUT_MANIFEST:-}" ]]; then
  inputs+=(--input-manifest "$INPUT_MANIFEST")
fi
python -m reproduction.baseline.run flow "${models[@]}" "${inputs[@]}" --output "$RUNS/p0-flow"
python -m reproduction.baseline.audit --run "$RUNS/p0-flow"
```

`flow.json` records the original paired loss schedule for 36 observations and five texts per observation. The audit checks all keys, the macro mean, exact matches and maximum absolute deviation.

### Closed-loop simulation

Use the same `models` and `inputs` arrays from above. If an already verified pair of fixture files is available, point `FIXTURES` to that directory and skip the builder.

```sh
FIXTURES="$RUNS/preflight-inputs"
python -m reproduction.simulation.build_preflight "${models[@]}" "${inputs[@]}" --output "$FIXTURES"
python -m reproduction.baseline.run simulate "${models[@]}" --fixtures "$FIXTURES" \
  --smoke --output "$RUNS/p0-smoke"
python -m reproduction.baseline.audit "${models[@]}" --run "$RUNS/p0-smoke"
```

The 20-action GPU check compares native execution against the explicit cache before starting the simulator. The smoke plan pairs c0000 (standard English) and c0300 (Chinese) on task 0, initialization 10 and noise 0. Start a **separate** full run to obtain a rate.

```sh
python -m reproduction.baseline.run simulate "${models[@]}" --fixtures "$FIXTURES" \
  --output "$RUNS/p0-all"
python -m reproduction.baseline.audit "${models[@]}" --run "$RUNS/p0-all"
```

The full run uses the raw instruction without a decision gate. It checks each initial observation against the existing control fingerprint. Input and environment IDs, processor settings, P0 weights and source digests are bound in `protocol.json`. The archived scores never select an action, skip a condition or replace a failed outcome. The independent CPU audit checks tokens, goal traces, action consumption, timing, videos and noise blocks. It writes `cpu-audit.json` with a `fresh_P0_vs_archived_E9` section for full runs.

To continue after an interruption between conditions, add `--resume` to the identical simulation command. The protocol must match. Both successes and failures count as completed. A partially written attempt stops the run for inspection. A completed run cannot be resumed. Use a separate output root for a new experiment.

## C. Compare two newly executed models

Finish [E9 preflight and stages F, G1 and G2](../simulation/README.md#execution-sequence) using `"$RUNS/e9-sim"` for their common output directory. The full E9 adapter is required for those stages. The join below uses F/RAW and G2/TRIM_INTERFACE, following the eight G1 references within the same execution.

```sh
python -m reproduction.baseline.compare --p0 "$RUNS/p0-all" --e9 "$RUNS/e9-sim" \
  --output "$RUNS/fresh-pairs" --bootstrap
```

The join requires complete audited runs, compatible backbone and tokenizer fingerprints, identical start states and matching noise at common planning steps. A front-end block on an executable input is scored as a failed condition with zero environment calls. The output contains `fresh-paired.csv`, `fresh-summary.json` and `fresh-c0027.csv`. It reports the actual adapter hash. New training can produce different outcomes.

## Validation boundary

On the original CUDA/OSMesa installation the portable P0 runner reproduced 219/219 text token sequences, 180/180 loss scalars and the exact action, physics and result files for two rollouts. The two trials ended at steps 136 and 280. The archived 390 results were recomputed from the released rows. The unit test of the fresh-run join uses controlled file fixtures with historical outcomes. No fresh full P0/E9 pairing, weight training or clean-machine installation was performed in this verification.
