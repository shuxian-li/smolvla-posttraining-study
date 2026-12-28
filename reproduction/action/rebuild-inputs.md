# Rebuild C inputs from the pinned official dataset

**Current execution status:** the real CPU smoke has passed using six original episodes from the pinned official parquet/video snapshot:832 numeric frames and18 double-view observations. Comparison with the historical cache found **18/18 image pairs and18/18 selected state/action rows bitwise equal**. The source hashes were checked; model calls and environments were zero. This is `smoke_not_training_ready`, not a full reconstruction or training result.

Recipe, split and sampler checks also passed. The reconstructed 24,000 source assignments agree with archived positions and exposure metadata. In the smoke, the actual P0 GPU visual cache matched all 18 archived observations bit for bit. The 24 sampled CPU noise rows matched the prefix of the original full stream. The 24 Smoke Flow times passed range checks. Their RNG offset differs from the full build because the preceding noise stream has 24 rows. The full 16,071-observation rebuild remains pending. [Validation record](../validation.json)

`rebuild_inputs.py` reconstructs inputs rather than staging the old14.4GB directory. It uses only an explicit local pinned dataset snapshot, a small project-owned recipe, and optionally explicit pinned P0/VLM snapshots for visual caching. It never imports the private historical project. It does not overwrite an existing or interrupted component, install dependencies, automatically retry, or implicitly download.

## Frozen recipe

`rebuild-spec.json` releases the necessary metadata without demonstrations or image arrays:

- `lerobot/libero` revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`;
- exact per-task112 train,12 validation and12 excluded test episode IDs, original parquet task indices24/22/26;
-377 original numeric-shard hashes, the episode metadata hash, and20 selected camera-shard hashes;
- exact source strings for the three official commands,24 train paraphrases and12 validation paraphrases;
- original per-task/language candidate order, sampler seed20261019, Flow seed20261020,10Hz timestamps, PyAV backend and0.04s tolerance.

The recipe's language JSON uses a portable metadata schema. It does not claim the archived `language.json` has been copied byte-for-byte. It preserves the actual original training strings and candidate order: all24,000 regenerated exposure entries were compared with the archived exposure metadata and matched exactly. The C runner still gets its27 approved same-language rewrites from the unchanged `action-map.json`; this builder does not translate Chinese to English or generate new targets.

Episode IDs here are upstream `episode_index` values, not the simulation task indices or LIBERO initialization rows. They must not be substituted for one another.

## CPU inspection and source acquisition

Use the recorded Python3.12 environment and its existing dependencies. Run from the repository root:

```sh
python -m reproduction.action.rebuild_inputs recipe
python -m reproduction.action.rebuild_inputs self-test
python -m reproduction.action.rebuild_inputs source-plan --dataset-root assets/libero
```

`source-plan` verifies the pinned episode metadata and lists required numeric/video shards. Where metadata has `data/chunk_index` and `data/file_index`, only the selected episodes' numeric shards are needed; otherwise the original complete377-shard read is used. Hash verification precedes actual numeric and video consumption.

An optional acquisition command materializes the pinned selected files in a **new** target:

```sh
python -m reproduction.action.rebuild_inputs fetch --output assets/libero-smoke
python -m reproduction.action.rebuild_inputs fetch --output assets/libero-full --full --download
```

Without `--download`, Hugging Face retrieval is cached-only. With it, network access is explicitly permitted by the operator. Smoke is the default. Video files are shared shards, so acquiring a few episodes can still retrieve a sizeable file containing other episodes. Acquisition is not pixel/feature generation, and does not mean those other episodes enter training. To avoid duplicate acquisition, pass an already verified dataset snapshot directly as `--dataset-root`.

## Default smoke: six episodes,18 observations

```sh
python -m reproduction.action.rebuild_inputs numeric --dataset-root assets/libero-smoke --output runs/C-input-smoke
python -m reproduction.action.rebuild_inputs pixels --dataset-root assets/libero-smoke --output runs/C-input-smoke
```

The default selects one training and one validation episode per object. It retains first/middle/last observations for each selected episode,18 total, and makes a24-exposure sampler. Full numeric action labels remain inside those selected episodes so horizon padding can be checked. The small output is labeled `smoke_not_training_ready`; it is never promoted into a C6000 input manifest.

The numeric command checks each source shard hash; exact episode lengths, task indices, contiguous frame numbers and10Hz timestamps; and builds original float32 state8/action7 arrays. It preserves whole-episode boundaries. Pixel decoding uses only selected timestamps, exactly `episode_video_start + frame/10`, the original PyAV function, shape `(N,3,256,256)`, and `(decoded*255).round().to(uint8)`. It requires CPU-decoded tensors and verifies the round-trip pixel conversion. No action policy is loaded.

## Explicit full data preparation

```sh
python -m reproduction.action.rebuild_inputs numeric --dataset-root assets/libero-full --output runs/C-input-full --full
python -m reproduction.action.rebuild_inputs pixels --dataset-root assets/libero-full --output runs/C-input-full --full
```

Full mode uses all112 training episodes/all16,035 training frames,12 validation episodes/36 first-middle-last observations, and17,746 numeric frames including complete validation-episode labels. `order.npy` concatenates deterministic full permutations before truncating to24,000 exposures. No test episode is selected. Shared source shards may contain other episodes, but only selected rows and timestamps are written into the bundle.

Full RGB output alone is about6.32GB; repeating `--full` on later components is required. A forgotten flag fails instead of accidentally building a large cache or promoting smoke. Interrupted arrays and progress records remain for diagnosis; they are not silently overwritten.

## Optional real P0 visual cache and CPU Flow streams

This command enters the real GPU. The smoke variant completed for 18 observations. The full command is:

```sh
python -m reproduction.action.rebuild_inputs vision --output runs/C-input-full --full --allow-gpu --policy-snapshot assets/smolvla --vlm-snapshot assets/smolvlm
```

For a small real GPU check, use the smoke output and omit `--full`. It still requires explicit `--allow-gpu`. Both official backbone fingerprints are verified, no parent adapter is loaded, all parameters are frozen, and every image is embedded at batch size1 using the original preprocessing and camera order. Only vision/connector embeddings are cached. The new descriptor records the **actual** dtype, file hashes and elapsed time; it does not borrow an old cache timestamp.

The expected pinned-model embedding shape is two cameras ×64 tokens ×960 channels. Float32 gives approximately7.90GB for the full cache. BF16, if actually returned, is preserved as raw uint16 storage and labeled by the actual descriptor; it is not falsely described as the historical float32 cache.

After visual caching, the command resets the CPU Flow seed20261020 and calls the actual original model APIs `sample_noise((24000,50,32), "cpu")` then `sample_time(24000, "cpu")`. It saves their real arrays. Smoke uses its24-exposure count. There is no optimizer or model-weight update. This is real frozen-model feature computation, not a new action-training run.

## Publish a fresh ten-file manifest only when complete

```sh
python -m reproduction.action.rebuild_inputs finalize --output runs/C-input-full --full
```

Finalize requires completed full numeric/pixel/real-vision/Flow components, rechecks their recorded output digests, and verifies that all ten real inputs exist. Only then does it publish `input-manifest.json` with the C runner's schema:

```json
{
  "schema": 1,
  "dataset_repo": "lerobot/libero",
  "dataset_revision": "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
  "action_map_sha256": "actual_sha256_of_the_unchanged_action_map",
  "precomputed_inputs": {"each_of_the_ten_relative_files": "its_actual_sha256"},
  "input_kind": "fresh_pinned_source_rebuild",
  "scope": "full"
}
```

The actual emitted file contains all ten real SHA values, recipe/source provenance and per-file `historical_byte_matches`. The illustration above is a schema example, not a ready manifest. The C runner must be explicitly given this fresh manifest; the default historical manifest remains unchanged. A smoke run cannot publish one.

Exact historical equality is measured, never invented. Numeric/order/image/cache bytes may match when versions and numerical behavior match. Fresh language metadata and a descriptor with new elapsed time normally have different JSON fingerprints even if model-visible data are equivalent. Differing files stay separately labeled; the builder never edits them to make the historical hash appear to pass.

## Acceptance and remaining verification

1. Check source fingerprints and episode/task/frame/timestamp identity before using each input.
2. Keep source selections, camera ordering, original labels, terminal padding, sampler and Flow RNG order fixed.
3. The six-episode CPU decode and small real P0 cache build both passed. Full arrays and the full input finalization remain pending.
4. Before claiming live-cache equivalence in C training, compare real-image versus cached loss, predictions and all relevant gradients under the actual loaded training model. The builder records `live_train_model_cache_equivalence=not_run_by_builder`; saving frozen features is not that test.
5. Let a fresh manifest identify actual rebuilt bytes and report original-hash matches separately. Do not relabel saved historical arrays, old model preflights or synthetic tests as a fresh reconstruction.

`status --output ...` reads the component record without running a model. The current proof covers the sampled observations and the smoke cache and noise results. Use the training and validation evidence separately when reporting C or robot performance.
