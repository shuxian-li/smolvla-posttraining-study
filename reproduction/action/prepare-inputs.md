# Preparing the C-stage action inputs

**Status:** a portable CPU-only inventory, exact-byte verifier and optional staging tool is implemented. Its tiny synthetic header/copy/safety tests have run. Symlink/hardlink modes and a real ten-file bundle have not been exercised during this packaging task. No policy, CUDA operation, training update, installation or bulk data copy was performed.

This tool is deliberately a **historical-input acquisition path**, not a claim to rebuild original frames and embeddings from the upstream dataset. It verifies the complete frozen data used by `train.py`, then either consumes it in place or creates an explicitly requested new bundle directory. Original inputs are never edited.

## Required bundle

The supplied root must contain exactly these required inputs; extra archival files are ignored:

| File | Required contents |
| --- | --- |
| `records.json` | 16,035 complete training observations plus36 fixed validation observations; numeric offsets and episode boundaries. |
| `numeric.npz` | Original float32 state/action arrays, shapes17,746×8 and17,746×7. Validation episodes retain all numeric labels so50-action windows never cross an episode. |
| `images.npy` | uint8 pixels, shape16,071×2×3×256×256, about6.32GB. |
| `language.json` | Three official commands,24 training paraphrases and12 validation paraphrases. |
| `order.npy` | 24,000 shared observation indices; deterministic full random permutations of16,035 train frames. |
| `A2/exposures.json` | 24,000 exact source/task/episode/frame/text assignments corresponding to `order.npy`. |
| `flow_noise.npy` | Original float32 CPU Gaussian values, shape24,000×50×32. |
| `flow_times.npy` | Original float32 CPU Flow sampling times,24,000 values. |
| `vision.npy` | Original float32 frozen P0 encoder/connector outputs, shape16,071×2×64×960, about7.90GB. |
| `vision_cache.json` | Shape/dtype, P0 model revision, original image and visual-cache SHA linkage. |

The authoritative hashes are the ten entries in `input-manifest.json`. Together these inputs occupy roughly14.4GB decimal (13.4GiB), excluding historical training outputs. The default staging mode does not duplicate this payload.

## Use an available archive without copying it

Use the recorded Python3.12 environment (the standard-library implementation needs at least3.11). From the repository root, substitute a locally supplied input root. None of these commands downloads data or loads a model:

```sh
python -m reproduction.action.prepare_inputs inspect --historical-root inputs/action-historical
python -m reproduction.action.prepare_inputs verify --historical-root inputs/action-historical
python -m reproduction.action.prepare_inputs self-test
```

`inspect` reads metadata/NumPy headers and byte sizes only. It explicitly reports that full SHA verification was not performed. `verify` streams all ten files, checks their exact original digests, and checks observation/episode counts, exposure-to-text identity, array shapes/dtypes and cache/image linkage. Reading all bytes can take time; verification does not copy or alter them.

The C training command can take this verified directory directly as `--action-inputs`; staging is optional. These are data and frozen P0 visual features, not a previously trained C adapter or optimizer state. Reusing them must be described as consuming a verified precomputed input bundle, not as decoding the upstream dataset afresh.

## Optional new staging directory

```sh
python -m reproduction.action.prepare_inputs stage --historical-root inputs/action-historical --target inputs/action-ready
```

Default `--mode symlink` creates file links and a receipt in a **new** target, with zero copied payload bytes. The source must remain accessible and immutable. On Windows, symbolic-link creation may require an appropriate system configuration; the tool fails clearly and preserves its incomplete target rather than requesting privilege or silently copying14GB. On a suitable same-filesystem location, `--mode hardlink` is an explicit alternative. Hard-linked files share bytes with the source and must be treated as immutable.

An actual full copy is opt-in:

```sh
python -m reproduction.action.prepare_inputs stage --historical-root inputs/action-historical --target inputs/action-copy --mode copy --allow-large-copy
```

Without `--allow-large-copy`, copy mode refuses payloads above64MiB before creating a target. The tool rejects an existing target or a target inside the frozen source. It does not overwrite files, recursively delete partial targets, retry failed staging, or fall back to copying. A receipt records verified source/target bytes, mode, copy volume and completion status. The tool never creates a new “passed live vision equivalence” claim.

## What the original upstream preparation did

The pinned source is `lerobot/libero` revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`. Original preparation used three task parquet indices24/22/26,112 train episodes and12 validation episodes. It loaded only those numerical episodes and never decoded held-out test frames. Training used every frame, while each validation episode supplied its first, middle and last observation:36 in total. States/actions remained at original scale, with contiguous full-episode numeric storage and explicit terminal padding.

`prepare_action_sft.py` originally read the pinned parquet tables, episode metadata and reviewed split/language files. For each camera, it decoded the exact shared-video timestamps `episode_start + frame/10` using the original PyAV backend, tolerance0.04s, converted pixels by `(decoded*255).round().to(uint8)`, and stored the two camera arrays. `order.npy` used NumPy `default_rng(20261019)` concatenated permutations, truncated to24,000 indices.

`cache_action_sft_vision.py` then loaded the pinned official P0 policy with vision and connector frozen. It embedded each observation at **batch size1**, preserving the original float32 values and camera ordering. It cached only encoder/connector outputs; language and action-expert computation remained live. After setting the original Flow seed20261020, it called the model's CPU `sample_noise((24000,50,32))` followed by `sample_time(24000)` and saved both streams. The original A2 exposure generator assigned official/English/Chinese language at50/25/25 and rotated the four training families, producing `A2/exposures.json`.

The C6000 stage subsequently reused these same24,000 observations/noises/times in two opposite instruction views, for48,000 total exposures. It did not generate new rewrites during action training. The old preparation config's learning rates/LoRA rank belong to its earlier A1/A2 comparison and must not replace the current C6000 training settings.

## Remaining requirements for a true upstream rebuild

A portable full builder would need the exact per-task episode split manifests; parquet/video fingerprints; reviewed canonical/train/validation language files; correct camera metadata and PyAV/FFmpeg decode behavior; and a real pinned P0 encoder/connector GPU pass with original image preprocessing. The upstream dataset revision alone does not define this project's episode split, source-language assignment or original decoder/cache bytes.

That builder is not implemented by `prepare_inputs.py`. A separately labeled [component rebuild guide](rebuild-inputs.md) is now available: its six-episode CPU decode smoke passed, with18/18 selected image pairs and state/action rows bitwise equal to the archive. GPU visual caching and full reconstruction remain pending. The stager does not substitute arbitrary episodes, a different video decoder, random visual embeddings, recomputed approximate statistics or newly sampled Flow times for missing inputs. Frozen visual-cache byte equality must be checked against the original digest; a new implementation also needs a real image-versus-cache loss/prediction/gradient equivalence check before claiming live execution equivalence. Passing file hashes establishes archival identity, not a newly performed GPU equivalence test.

Concrete original preparation entry points were `data_tools/preparation/prepare_action_sft.py`, `data_tools/caching/cache_action_sft_vision.py`, and the A2 exposure expansion in `experiments/training/train_action_sft.py`. They are not invoked by this tool and contain dependencies on the original project layout. Use the verified archive path for the current portable C runner, or complete and separately validate the component rebuild before declaring the entire data pipeline rebuilt from scratch.
