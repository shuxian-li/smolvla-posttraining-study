"""Rebuild C inputs from the pinned official dataset in explicit components.

Default scope is a small real-data smoke subset, never a training-ready bundle.
No component silently downloads, overwrites an old output or enters the GPU.
Full visual caching additionally requires --allow-gpu. Historical equivalence
is reported per file; fresh bytes receive their own complete input manifest.
"""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from .prepare_inputs import read, require, sha, relative_name

HERE = Path(__file__).resolve().parent
SPEC_PATH = HERE / "rebuild-spec.json"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_spec():
    spec = read(SPEC_PATH)
    require(spec["dataset_revision"] == "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4", "Dataset revision differs")
    train = [ep for r in spec["episode_splits"].values() for ep in r["train"]]
    val = [ep for r in spec["episode_splits"].values() for ep in r["validation"]]
    test = [ep for r in spec["episode_splits"].values() for ep in r["test"]]
    require(len(train) == len(set(train)) == 112 and len(val) == len(set(val)) == 12, "Episode recipe differs")
    require(not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test)), "Split overlap")
    require([len(spec["project_language"][k]) for k in ("canonical.jsonl", "train.jsonl", "validation.jsonl")] == [3, 24, 12], "Project language pools differ")
    return spec


def selected_episodes(spec, full):
    result = {}
    for split in ("train", "validation"):
        pairs = [(ep, int(task)) for task, rows in spec["episode_splits"].items()
                 for ep in (rows[split] if full else rows[split][:1])]
        result[split] = dict(sorted(pairs))
    return result


def episode_metadata(dataset, spec):
    import pyarrow.parquet as pq
    path = Path(dataset) / spec["episode_metadata"]["file"]
    require(path.is_file() and sha(path) == spec["episode_metadata"]["sha256"], "Pinned episode metadata is missing or changed")
    return pq.read_table(path).to_pandas().set_index("episode_index")


def source_files(dataset, spec, full):
    meta = episode_metadata(dataset, spec)
    selected = selected_episodes(spec, full)
    episodes = sorted(ep for rows in selected.values() for ep in rows)
    if all(k in meta.columns for k in ("data/chunk_index", "data/file_index")):
        numeric = sorted({f"data/chunk-{int(meta.loc[ep, 'data/chunk_index']):03d}/file-{int(meta.loc[ep, 'data/file_index']):03d}.parquet" for ep in episodes})
    else:
        numeric = sorted(spec["source_files_sha256"])
    require(all(p in spec["source_files_sha256"] for p in numeric), "Metadata selected an unpinned numeric shard")
    videos = sorted({f"videos/{camera}/chunk-{int(meta.loc[ep, f'videos/{camera}/chunk_index']):03d}/file-{int(meta.loc[ep, f'videos/{camera}/file_index']):03d}.mp4"
                     for ep in episodes for camera in spec["cameras"]})
    require(all(p in spec["video_files_sha256"] for p in videos), "Metadata selected an unpinned video shard")
    return meta, selected, numeric, videos


def source_plan(args):
    spec = load_spec()
    _, selected, numeric, videos = source_files(args.dataset_root, spec, args.full)
    return dict(scope="full" if args.full else "smoke_not_training_ready", dataset_repo=spec["dataset_repo"],
                dataset_revision=spec["dataset_revision"], selected_episode_counts={s: len(v) for s, v in selected.items()},
                numeric_shards=[dict(file=n, sha256=spec["source_files_sha256"][n]) for n in numeric],
                video_shards=[dict(file=n, sha256=spec["video_files_sha256"][n]) for n in videos],
                numeric_and_video_hashes_checked=False, model_calls=0, environments=0)


def fetch(args):
    """Explicit pinned dataset acquisition; only --download permits network."""
    from huggingface_hub import snapshot_download
    spec = load_spec()
    target = Path(args.output)
    require(not target.exists(), "Acquisition target exists; choose a new directory or use an existing snapshot directly")
    snapshot_download(spec["dataset_repo"], repo_type="dataset", revision=spec["dataset_revision"],
                      local_dir=target, allow_patterns=[spec["episode_metadata"]["file"]], local_files_only=not args.download)
    _, _, numeric, videos = source_files(target, spec, args.full)
    snapshot_download(spec["dataset_repo"], repo_type="dataset", revision=spec["dataset_revision"],
                      local_dir=target, allow_patterns=numeric + videos + [spec["episode_metadata"]["file"]], local_files_only=not args.download)
    save(target / "acquisition.json", dict(dataset_repo=spec["dataset_repo"], revision=spec["dataset_revision"],
         scope="full" if args.full else "smoke", requested_numeric_shards=len(numeric), requested_video_shards=len(videos),
         network_permitted=args.download, verification_pending=True))


def schedule(size, count, seed):
    import numpy as np
    require(size > 0 and count > 0, "Empty sampler")
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(size) for _ in range((count + size - 1) // size)])[:count]


def expand_exposures(records, order, language):
    canonical = {r["gold_task_id"]: r for r in language["canonical.jsonl"]}
    result = []
    for position, index in enumerate(order):
        record = records[int(index)]
        require(record["split"] == "train", "Sampler included a held-out observation")
        category = ("canonical", "canonical", "en", "zh")[position % 4]
        if category == "canonical":
            text = canonical[record["task_id"]]
        else:
            candidates = [r for r in language["train.jsonl"] if r["gold_task_id"] == record["task_id"] and r["language"] == category]
            text = candidates[(position // 4) % len(candidates)]
        result.append(dict(position=position, index=int(index), task_id=record["task_id"], episode=record["episode"],
                           frame=record["frame"], text_id=text["id"], text=text["text"]))
    return result


def numeric(args):
    """Build real state/action records, schedule and texts without model loading."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    spec = load_spec()
    dataset, output = Path(args.dataset_root), Path(args.output)
    require(not output.exists(), "Numeric target exists; do not overwrite a completed or interrupted rebuild")
    meta, selected, paths, videos = source_files(dataset, spec, args.full)
    selected_ids = set(ep for rows in selected.values() for ep in rows)
    tables, verified = [], {}
    for relative in paths:
        path = dataset / relative_name(relative)
        require(path.is_file() and sha(path) == spec["source_files_sha256"][relative], f"Missing/changed numeric shard: {relative}")
        frame = pq.read_table(path).to_pandas()
        tables.append(frame.loc[frame.episode_index.isin(selected_ids)])
        verified[relative] = spec["source_files_sha256"][relative]
    data = pd.concat(tables)
    records, states, actions, offset = [], [], [], 0
    for split, mapping in selected.items():
        for ep, task in mapping.items():
            rows = data.loc[data.episode_index == ep].sort_values("frame_index")
            length = len(rows)
            require(length == int(meta.loc[ep, "length"]) and length > 0, f"Episode length differs: {ep}")
            require(np.array_equal(rows.frame_index, np.arange(length)), f"Episode frame order differs: {ep}")
            require((rows.task_index == spec["task_indices"][str(task)]).all(), f"Wrong dataset task: {ep}")
            np.testing.assert_allclose(rows.timestamp.to_numpy(), np.arange(length) / 10, atol=2e-5, rtol=0)
            states.append(np.stack(rows["observation.state"]).astype(np.float32))
            actions.append(np.stack(rows.action).astype(np.float32))
            frames = list(range(length)) if args.full and split == "train" else [0, length // 2, length - 1]
            for frame in frames:
                records.append(dict(split=split, task_id=task, episode=int(ep), frame=frame, length=length,
                                    numeric_index=offset + frame, episode_end=offset + length))
            offset += length
    if args.full:
        require(Counter(r["split"] for r in records) == {"train": 16035, "validation": 36} and offset == 17746, "Full preparation counts differ")
    output.mkdir(parents=True)
    state = dict(scope="full" if args.full else "smoke_not_training_ready", spec_sha256=sha(SPEC_PATH),
                 dataset_revision=spec["dataset_revision"], selected_episode_counts={s: len(v) for s, v in selected.items()},
                 numeric_sources_verified=verified, episode_metadata_sha256=spec["episode_metadata"]["sha256"],
                 components=dict(numeric="building", pixels="not_run", vision="not_run", flow="not_run"),
                 model_calls=0, environments=0)
    save(output / "rebuild.json", state)
    np.savez(output / "numeric.npz", state=np.concatenate(states), action=np.concatenate(actions))
    save(output / "records.json", records)
    save(output / "language.json", spec["project_language"])
    train_count = sum(r["split"] == "train" for r in records)
    order = schedule(train_count, 24000 if args.full else 24, spec["sampler_seed"])
    np.save(output / "order.npy", order)
    save(output / "A2/exposures.json", expand_exposures(records, order, spec["project_language"]))
    state["components"]["numeric"] = "completed"
    state.update(observations=len(records), numeric_frames=offset, exposures=len(order),
                 numeric_output_sha256={name: sha(output / name) for name in ["numeric.npz", "records.json", "language.json", "order.npy", "A2/exposures.json"]})
    save(output / "rebuild.json", state)
    print(json.dumps(dict(scope=state["scope"], observations=len(records), numeric_frames=offset, training_ready=False)))


def state_for(args):
    root = Path(args.output)
    state = read(root / "rebuild.json")
    require(state["spec_sha256"] == sha(SPEC_PATH), "Rebuild recipe changed mid-run")
    require((state["scope"] == "full") == args.full, "Repeat --full for full-size components; smoke cannot be promoted")
    require(state["components"]["numeric"] == "completed", "Numeric inputs have not completed")
    for name, value in state["numeric_output_sha256"].items():
        require(sha(root / name) == value, f"Prepared numeric/text input changed: {name}")
    return root, state


def pixels(args):
    """Decode only selected real train/validation timestamps with pinned PyAV."""
    import numpy as np
    import torch
    from lerobot.datasets.video_utils import decode_video_frames
    spec = load_spec()
    output, state = state_for(args)
    require(not (output / "images.npy").exists(), "Pixel output exists; preserve interrupted output instead of overwriting")
    dataset = Path(args.dataset_root)
    meta, _, _, _ = source_files(dataset, spec, args.full)
    records = read(output / "records.json")
    images = np.lib.format.open_memmap(output / "images.npy", mode="w+", dtype=np.uint8, shape=(len(records), 2, 3, 256, 256))
    verified = {}
    try:
        for ep in sorted({r["episode"] for r in records}):
            indices = [i for i, r in enumerate(records) if r["episode"] == ep]
            frames = [records[i]["frame"] for i in indices]
            for camera_id, camera in enumerate(spec["cameras"]):
                relative = f"videos/{camera}/chunk-{int(meta.loc[ep, f'videos/{camera}/chunk_index']):03d}/file-{int(meta.loc[ep, f'videos/{camera}/file_index']):03d}.mp4"
                path = dataset / relative
                if relative not in verified:
                    require(path.is_file() and sha(path) == spec["video_files_sha256"][relative], f"Missing/changed video shard: {relative}")
                    verified[relative] = spec["video_files_sha256"][relative]
                start = float(meta.loc[ep, f"videos/{camera}/from_timestamp"])
                times = [start + frame / 10 for frame in frames]
                require(max(times) < float(meta.loc[ep, f"videos/{camera}/to_timestamp"]) + .04, "Requested timestamp exceeds episode video")
                decoded = decode_video_frames(path, times, tolerance_s=.04, backend="pyav")
                require(tuple(decoded.shape) == (len(indices), 3, 256, 256) and decoded.device.type == "cpu", "Decoded observation shape/device differs")
                pixels = (decoded * 255).round().to(torch.uint8).numpy()
                np.testing.assert_allclose(pixels.astype(np.float32) / 255, decoded.numpy(), rtol=0, atol=1e-7)
                images[indices, camera_id] = pixels
            images.flush()
            save(output / "pixel-progress.json", dict(last_episode=ep, decoded_observations=len(indices), full_mode=args.full))
        state["components"]["pixels"] = "completed"
        state.update(images_sha256=sha(output / "images.npy"), video_sources_verified=verified,
                     decode_versions={name: importlib.metadata.version(name) for name in ["numpy", "torch", "lerobot", "av"]})
        save(output / "rebuild.json", state)
    except Exception as error:
        images.flush()
        state["components"]["pixels"] = "interrupted_preserved"
        state["error"] = dict(type=type(error).__name__, message=str(error), automatic_retry=False)
        save(output / "rebuild.json", state)
        raise


def vision(args):
    """Optional real P0 GPU cache and original model CPU Flow random streams."""
    require(args.allow_gpu, "Vision caching enters the real GPU; supply --allow-gpu explicitly")
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from reproduction.assets import MODEL_FILES, verify_files
    from reproduction.runtime.model import load_model, parameter_digest
    from .data_runtime import FormalData
    output, state = state_for(args)
    spec = load_spec()
    require(state["components"]["pixels"] == "completed" and sha(output / "images.npy") == state["images_sha256"], "Real pixels are missing or changed")
    require(not any((output / name).exists() for name in ["vision.npy", "vision_cache.json", "flow_noise.npy", "flow_times.npy"]), "Cache/Flow outputs exist; no silent overwrite")
    require(args.policy_snapshot and args.vlm_snapshot, "Explicit pinned P0 and VLM snapshots are required")
    verify_files(args.policy_snapshot, MODEL_FILES["policy"])
    verify_files(args.vlm_snapshot, MODEL_FILES["vlm"])
    runtime, auxiliary, _ = load_model(args.policy_snapshot, args.vlm_snapshot, parent=None, seed=20261018, train="frozen", n_action_steps=10)
    policy, pre = runtime[:2]
    policy.requires_grad_(False)
    auxiliary.requires_grad_(False)
    policy.eval()
    before = parameter_digest(policy, frozen_only=False)
    data = FormalData(output)
    cache = None
    started = time.perf_counter()
    try:
        with torch.no_grad():
            for index, row in enumerate(data.records):
                batch = pre(default_collate([data.sample(index, data.canonical[row["task_id"]]["text"])]))
                images, masks = policy.prepare_images(batch)
                require(len(images) == 2 and all(bool(mask.all()) for mask in masks), "Camera/mask convention differs")
                embeddings = [policy.model.vlm_with_expert.embed_image(image) for image in images]
                stacked = torch.cat(embeddings, dim=0).cpu().contiguous()
                if cache is None:
                    dtype = str(stacked.dtype)
                    require(dtype in ("torch.bfloat16", "torch.float32"), "Unsupported visual cache dtype")
                    require(tuple(stacked.shape) == (2, 64, 960), "Pinned P0 visual embedding shape differs")
                    shape = (len(data.records), *stacked.shape)
                    cache = np.lib.format.open_memmap(output / "vision.npy", mode="w+", dtype=np.uint16 if dtype == "torch.bfloat16" else np.float32, shape=shape)
                cache[index] = stacked.view(torch.uint16).numpy() if dtype == "torch.bfloat16" else stacked.numpy()
                if index % 250 == 0:
                    cache.flush()
                    save(output / "vision-progress.json", dict(completed=index + 1, total=len(data.records), scope=state["scope"]))
        cache.flush()
        require(parameter_digest(policy, frozen_only=False) == before, "P0 cache generation changed model parameters")
        save(output / "vision_cache.json", dict(dtype=dtype, shape=list(shape), file_sha256=sha(output / "vision.npy"),
             model_repo="lerobot/smolvla_libero", model_revision="31d453f7edd78c839a8bbc39744a292686daf0de",
             frozen_model_sha256=before, images_sha256=state["images_sha256"], batch_size=1,
             cache_seconds=time.perf_counter() - started, scope="Fresh frozen P0 encoder/connector cache; live language/expert layers are not cached"))
        count = 24000 if args.full else len(np.load(output / "order.npy"))
        torch.manual_seed(spec["flow_seed"])
        noise = policy.model.sample_noise((count, 50, 32), "cpu").numpy()
        times = policy.model.sample_time(count, "cpu").numpy()
        np.save(output / "flow_noise.npy", noise)
        np.save(output / "flow_times.npy", times)
        state["components"].update(vision="completed_real_P0_GPU", flow="completed_original_CPU_model_sampler")
        state.update(vision_sha256=sha(output / "vision.npy"), cache_dtype=dtype, actual_model_execution_for_cache=True,
                     optimizer_updates=0, flow_noise_sha256=sha(output / "flow_noise.npy"), flow_times_sha256=sha(output / "flow_times.npy"))
        state["vision_descriptor_sha256"] = sha(output / "vision_cache.json")
        state["cache_build_versions"] = {name: importlib.metadata.version(name) for name in ["torch", "numpy", "transformers", "lerobot"]}
        save(output / "rebuild.json", state)
    except Exception as error:
        if cache is not None:
            cache.flush()
        state["components"]["vision"] = "interrupted_preserved"
        state["error"] = dict(type=type(error).__name__, message=str(error), automatic_retry=False)
        save(output / "rebuild.json", state)
        raise


def finalize(args):
    output, state = state_for(args)
    require(args.full and state["scope"] == "full", "Smoke outputs can never become a training input manifest")
    require(state["components"]["pixels"] == "completed" and state["components"]["vision"] == "completed_real_P0_GPU"
            and state["components"]["flow"] == "completed_original_CPU_model_sampler", "The full real rebuild has not completed")
    for name, key in [("images.npy", "images_sha256"), ("vision.npy", "vision_sha256"), ("vision_cache.json", "vision_descriptor_sha256"),
                      ("flow_noise.npy", "flow_noise_sha256"), ("flow_times.npy", "flow_times_sha256")]:
        require(sha(output / name) == state[key], f"A generated component changed after its recorded build: {name}")
    expected = read(HERE / "input-manifest.json")
    require(not (output / "input-manifest.json").exists(), "Rebuild manifest already published")
    hashes = {name: sha(output / name) for name in expected["precomputed_inputs"]}
    manifest = dict(schema=1, dataset_repo=expected["dataset_repo"], dataset_revision=expected["dataset_revision"],
                    action_map_sha256=sha(HERE / "action-map.json"), precomputed_inputs=hashes,
                    input_kind="fresh_pinned_source_rebuild", scope="full", status="all_ten_real_inputs_ready",
                    rebuild_spec_sha256=sha(SPEC_PATH), rebuild_record_sha256=sha(output / "rebuild.json"),
                    builder_sha256=sha(Path(__file__)),
                    historical_byte_matches={name: value == expected["precomputed_inputs"][name] for name, value in hashes.items()},
                    historical_byte_identity_required=False, live_train_model_cache_equivalence="not_run_by_builder",
                    source_identity="Pinned official numeric/video bytes and frozen project episode/text recipe; actual regenerated bytes hashed independently")
    save(output / "input-manifest.json", manifest)
    print(json.dumps(dict(status=manifest["status"], input_kind=manifest["input_kind"],
                         historical_files_matching=sum(manifest["historical_byte_matches"].values()), files=10)))


def self_test():
    import numpy as np
    spec = load_spec()
    full, small = selected_episodes(spec, True), selected_episodes(spec, False)
    require([len(full[k]) for k in ("train", "validation")] == [112, 12], "Full split differs")
    require([len(small[k]) for k in ("train", "validation")] == [3, 3], "Smoke split differs")
    first, second = schedule(10, 24, 7), schedule(10, 24, 7)
    require(np.array_equal(first, second) and set(first[:10]) == set(range(10)), "Permutation schedule differs")
    records = [dict(split="train", task_id=t, episode=t, frame=0) for t in range(3)]
    order = np.asarray([0, 1, 2] * 8)
    exposures = expand_exposures(records, order, spec["project_language"])
    require(len(exposures) == 24 and all(r["position"] == i and r["index"] == order[i] for i, r in enumerate(exposures)), "Synthetic exposure expansion differs")
    require(Counter(spec["project_language"]["canonical.jsonl"][r["task_id"]]["language"] for r in records) == {"en": 3}, "Canonical source differs")
    print("CPU recipe/split/sampler/exposure contracts passed; no official data, model or GPU was loaded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["recipe", "source-plan", "fetch", "numeric", "pixels", "vision", "finalize", "status", "self-test"])
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full", action="store_true", help="Explicitly allow the full 112+12 episode / 16,071 observation rebuild")
    parser.add_argument("--download", action="store_true", help="Only fetch: explicitly permit Hugging Face network retrieval")
    parser.add_argument("--allow-gpu", action="store_true", help="Only vision: explicitly run the real pinned P0 GPU encoder")
    parser.add_argument("--policy-snapshot", type=Path)
    parser.add_argument("--vlm-snapshot", type=Path)
    args = parser.parse_args()
    if args.command == "recipe":
        spec = load_spec()
        print(json.dumps(dict(dataset_repo=spec["dataset_repo"], dataset_revision=spec["dataset_revision"],
                             full_counts=spec["expected_counts"], project_text_counts={k: len(v) for k, v in spec["project_language"].items()},
                             smoke_is_default=True, real_data_build_executed=False, GPU_executed=False), indent=2))
    elif args.command == "self-test":
        self_test()
    elif args.command == "source-plan":
        require(args.dataset_root, "An existing local pinned dataset snapshot is required")
        print(json.dumps(source_plan(args), indent=2))
    elif args.command == "status":
        require(args.output, "--output is required")
        print(json.dumps(read(args.output / "rebuild.json"), indent=2))
    else:
        require(args.output, "An explicit new --output or existing component output is required")
        if args.command in ("numeric", "pixels"):
            require(args.dataset_root, "--dataset-root is required; no automatic download")
        globals()[args.command](args)


if __name__ == "__main__":
    main()
