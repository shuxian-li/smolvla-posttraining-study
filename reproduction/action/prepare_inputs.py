"""Inspect, verify or stage the exact ten-file historical action-input bundle.

This is a CPU-only archive staging/checking tool, not an upstream video or
vision-cache builder. It never loads a policy, calls CUDA or installs packages.
The default staging mode links inputs instead of copying roughly 14.4 GB.
"""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DEFAULT_COPY_LIMIT = 64 * 1024 * 1024


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def relative_name(name):
    portable = PurePosixPath(name.replace("\\", "/"))
    require(not portable.is_absolute() and ".." not in portable.parts and ":" not in name,
            f"Unsafe manifest input name: {name}")
    require(name and name not in (".", ""), "Empty input filename")
    return Path(*portable.parts)


def expected_inputs():
    manifest = read(HERE / "input-manifest.json")
    require(manifest["dataset_repo"] == "lerobot/libero" and manifest["dataset_revision"] == "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4", "Unexpected source dataset revision")
    expected = manifest["precomputed_inputs"]
    require(len(expected) == 10, "Expected the ten exact inputs used by C training")
    for name, digest in expected.items():
        relative_name(name)
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"Bad input digest: {name}")
    return manifest, expected


def npy_header(stream):
    """Read only a NumPy header, without importing NumPy or mapping array data."""
    require(stream.read(6) == b"\x93NUMPY", "Not a NumPy .npy file")
    version = stream.read(2)
    require(len(version) == 2 and version[0] in (1, 2, 3), "Unsupported NumPy header version")
    size = 2 if version[0] == 1 else 4
    length_bytes = stream.read(size)
    require(len(length_bytes) == size, "Truncated NumPy header")
    length = struct.unpack("<H" if size == 2 else "<I", length_bytes)[0]
    require(0 < length <= 1024 * 1024, "Invalid NumPy header size")
    header = ast.literal_eval(stream.read(length).decode("utf-8" if version[0] == 3 else "latin1").strip())
    require(set(header) == {"descr", "fortran_order", "shape"}, "Unexpected NumPy header fields")
    require(isinstance(header["shape"], tuple) and all(isinstance(n, int) and n >= 0 for n in header["shape"]), "Invalid NumPy shape")
    require(isinstance(header["descr"], str) and not header["descr"].endswith("O"), "Object/structured arrays are not action inputs")
    return dict(dtype=header["descr"], shape=list(header["shape"]), fortran_order=header["fortran_order"])


def inventory(root, expected):
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), "Historical root must be a directory")
    files = []
    for name, digest in expected.items():
        path = root / relative_name(name)
        require(path.is_file(), f"Missing historical input: {name}")
        row = dict(file=name, bytes=path.stat().st_size, expected_sha256=digest)
        if path.suffix == ".npy":
            with path.open("rb") as stream:
                row["array"] = npy_header(stream)
        files.append(row)
    return dict(root_name=root.name, files=files, total_bytes=sum(r["bytes"] for r in files),
                full_SHA256_verification_performed=False, model_loads=0, CUDA_calls=0, copied_bytes=0)


def structural_checks(root, verified_digests):
    """Check metadata correspondence; cryptographic hashes remain mandatory."""
    root = Path(root)
    records = read(root / "records.json")
    exposures = read(root / "A2/exposures.json")
    language = read(root / "language.json")
    vision = read(root / "vision_cache.json")
    require(len(records) == 16071 and Counter(r["split"] for r in records) == {"train": 16035, "validation": 36}, "Observation split differs")
    train_episodes = {r["episode"] for r in records if r["split"] == "train"}
    validation_episodes = {r["episode"] for r in records if r["split"] == "validation"}
    require(len(train_episodes) == 112 and len(validation_episodes) == 12 and not train_episodes & validation_episodes, "Episode split differs")
    require(all(0 <= r["numeric_index"] < r["episode_end"] <= 17746 and 0 <= r["frame"] < r["length"] for r in records), "Observation/episode boundary differs")
    require(len(exposures) == 24000 and [r["position"] for r in exposures] == list(range(24000)), "Exposure schedule differs")
    with (root / "order.npy").open("rb") as stream:
        header = npy_header(stream)
        require(header["shape"] == [24000] and header["dtype"].endswith("i8"), "Observation order header differs")
        order = [r[0] for r in struct.iter_unpack((">" if header["dtype"].startswith(">") else "<") + "q", stream.read())]
    require(len(order) == 24000, "Observation order payload differs")
    source_rows = {r["id"]: r for name in ("canonical.jsonl", "train.jsonl") for r in language[name]}
    require(len(source_rows) == 27 and len(language["validation.jsonl"]) == 12, "Language pools differ")
    for entry in exposures:
        require(entry["index"] == order[entry["position"]], "Exposure/order mapping differs")
        record = records[entry["index"]]
        source = source_rows[entry["text_id"]]
        require(record["split"] == "train" and record["task_id"] == source["gold_task_id"] == entry["task_id"], "Exposure includes a wrong split/task")
        require((record["episode"], record["frame"]) == (entry["episode"], entry["frame"]) and source["text"] == entry["text"], "Exposure observation/text identity differs")
    required_headers = {"images.npy": ([16071, 2, 3, 256, 256], "u1"), "vision.npy": ([16071, 2, 64, 960], "f4"),
                        "flow_noise.npy": ([24000, 50, 32], "f4"), "flow_times.npy": ([24000], "f4"), "order.npy": ([24000], "i8")}
    for name, (shape, suffix) in required_headers.items():
        with (root / name).open("rb") as stream:
            header = npy_header(stream)
        require(header["shape"] == shape and header["dtype"].endswith(suffix) and not header["fortran_order"], f"Unexpected shape/dtype/layout: {name}")
    require(vision["dtype"] == "torch.float32" and vision["shape"] == [16071, 2, 64, 960], "Cached-vision descriptor differs")
    require(vision["file_sha256"] == verified_digests["vision.npy"] and vision["images_sha256"] == verified_digests["images.npy"], "Vision descriptor/input linkage differs")
    with zipfile.ZipFile(root / "numeric.npz") as archive:
        require(set(archive.namelist()) == {"state.npy", "action.npy"}, "Numeric archive fields differ")
        for name, width in [("state.npy", 8), ("action.npy", 7)]:
            with archive.open(name) as stream:
                header = npy_header(stream)
            require(header["shape"] == [17746, width] and header["dtype"].endswith("f4"), f"Numeric shape/dtype differs: {name}")
    return dict(status="passed", observations=16071, training_observations=16035, validation_observations=36,
                training_episodes=112, validation_episodes=12, numeric_frames=17746, exposures=24000,
                demonstrated_instruction_bindings=27, live_vision_equivalence_checked=False)


def verify_bundle(root, expected, *, structure=True):
    result = inventory(root, expected)
    for row in result["files"]:
        actual = sha(Path(root) / row["file"])
        require(actual == row["expected_sha256"], f"SHA-256 mismatch: {row['file']}")
        row["verified_sha256"] = actual
    result["full_SHA256_verification_performed"] = True
    result["status"] = "verified_historical_input_bytes"
    if structure:
        result["structural_checks"] = structural_checks(root, {r["file"]: r["verified_sha256"] for r in result["files"]})
    return result


def stage_bundle(root, target, expected, *, mode="symlink", allow_large_copy=False, copy_limit=DEFAULT_COPY_LIMIT, structure=True):
    root = Path(root).resolve(strict=True)
    target = Path(target)
    require(not target.exists() and not target.is_symlink(), "Target exists; staging never overwrites it")
    target = target.resolve(strict=False)
    require(target != root and root not in target.parents, "Target must not be inside the frozen historical root")
    preview = inventory(root, expected)
    require(mode in ("symlink", "hardlink", "copy"), "Unknown staging mode")
    if mode == "copy":
        require(allow_large_copy or preview["total_bytes"] <= copy_limit,
                f"Copy would duplicate {preview['total_bytes']} bytes; use a link mode or explicitly pass --allow-large-copy")
    source_proof = verify_bundle(root, expected, structure=structure)
    target.mkdir(parents=True, exist_ok=False)
    receipt = dict(status="staging_started", mode=mode, total_bytes=preview["total_bytes"], copied_bytes=0,
                   original_files_modified=False, model_loads=0, CUDA_calls=0, source_verification=source_proof,
                   note="Linked bundles require the supplied frozen source to remain accessible and immutable.")
    save(target / "staging-receipt.json", receipt)
    try:
        for name in expected:
            source = root / name
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if mode == "symlink":
                os.symlink(source.resolve(), destination)
            elif mode == "hardlink":
                os.link(source, destination)
            else:
                shutil.copyfile(source, destination)
                receipt["copied_bytes"] += source.stat().st_size
        receipt["target_verification"] = verify_bundle(target, expected, structure=structure)
        receipt["status"] = "passed_historical_bundle_staging"
        save(target / "staging-receipt.json", receipt)
        return receipt
    except Exception as error:
        if mode == "copy":
            receipt["copied_bytes"] = sum((target / name).stat().st_size for name in expected if (target / name).is_file())
        receipt.update(status="staging_incomplete", error_type=type(error).__name__, error=str(error),
                       automatic_cleanup=False, automatic_copy_fallback=False)
        save(target / "staging-receipt.json", receipt)
        raise


def self_test():
    """Exercise safety and identity with tiny synthetic files, not real caches."""
    header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }\n"
    parsed = npy_header(io.BytesIO(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header))
    require(parsed["shape"] == [2, 3] and parsed["dtype"] == "<f4", "Synthetic NumPy-header parsing failed")
    with tempfile.TemporaryDirectory(prefix="action-input-staging-test-") as temp:
        base = Path(temp)
        source = base / "source"
        (source / "nested").mkdir(parents=True)
        (source / "a.txt").write_bytes(b"abc")
        (source / "nested/b.txt").write_bytes(b"xyz")
        expected = {n: sha(source / n) for n in ["a.txt", "nested/b.txt"]}
        require(verify_bundle(source, expected, structure=False)["status"] == "verified_historical_input_bytes", "Synthetic verification failed")
        for unsafe in ["../bad", "..\\bad", "/bad", "C:/bad"]:
            try:
                relative_name(unsafe)
            except ValueError:
                pass
            else:
                raise AssertionError("Unsafe path accepted")
        try:
            stage_bundle(source, base / "too-large", expected, mode="copy", copy_limit=1, structure=False)
        except ValueError:
            require(not (base / "too-large").exists(), "Copy guard wrote a target")
        else:
            raise AssertionError("Large-copy guard did not fire")
        target = base / "staged"
        proof = stage_bundle(source, target, expected, mode="copy", structure=False)
        require(proof["copied_bytes"] == 6 and all(sha(source / n) == h for n, h in expected.items()), "Copy or source-immutability check failed")
        for bad in [target, source / "nested/new-target"]:
            try:
                stage_bundle(source, bad, expected, mode="copy", structure=False)
            except ValueError:
                pass
            else:
                raise AssertionError("Unsafe target accepted")
        (target / "a.txt").write_bytes(b"changed")
        try:
            verify_bundle(target, expected, structure=False)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed bytes were accepted")
    print("Synthetic CPU header/copy/safety contracts passed; real cache staging, link modes and rebuilding were not run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "verify", "stage", "self-test"])
    parser.add_argument("--historical-root", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument("--allow-large-copy", action="store_true")
    args = parser.parse_args()
    if args.command == "self-test":
        self_test()
        return
    require(args.historical_root is not None, "Supply the root containing the ten original input files")
    manifest, expected = expected_inputs()
    if args.command == "inspect":
        result = inventory(args.historical_root, expected)
        result["status"] = "inventory_only_not_hash_verified"
    elif args.command == "verify":
        result = verify_bundle(args.historical_root, expected)
    else:
        require(args.target is not None, "Staging requires an explicit new --target")
        result = stage_bundle(args.historical_root, args.target, expected, mode=args.mode,
                              allow_large_copy=args.allow_large_copy)
    result["dataset_repo"] = manifest["dataset_repo"]
    result["dataset_revision"] = manifest["dataset_revision"]
    result["manifest_sha256"] = sha(HERE / "input-manifest.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
