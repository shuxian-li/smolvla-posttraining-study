"""Resolve and verify external reproduction assets without reading archived outputs."""

import argparse
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
MODEL_FILES = {
    "policy": {
        "config.json": "5c9f3ba9f5f37ea7024c9501b0b20b1941f232989c2167853cb46d9071a70dd7",
        "model.safetensors": "9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8",
        "policy_postprocessor.json": "3b51f092c70c710ce0213ee1b63bf51b4878ec67828dd2d67daf9ef51081a41a",
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors": "b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9",
        "policy_preprocessor.json": "122ec5106602b1bf129f49690d05ab2f49748a0ac6119de55ea0677d4e90d248",
        "policy_preprocessor_step_5_normalizer_processor.safetensors": "b0cdde6e8a6f49a8e19eefb376728e47c09d3b3cc20ce3a97c45619fe7a732d9",
    },
    "vlm": {
        "added_tokens.json": "74135b8664b56088c0006f1c8e848d79a8eba003411f72ebf1dc2ee96227be3a",
        "chat_template.json": "b585e3598909a5687f9f9d738d35223724dedef256b9b274e1cbfb32b13c74bf",
        "config.json": "ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17",
        "generation_config.json": "34835060c9f0f74d1acb456cc72ca32746d3843d9eb5f578f9cbffac1d2eb840",
        "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
        "model.safetensors": "b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3",
        "preprocessor_config.json": "149e315d9410368e5491455bb06e0f763426e9e56cca731c13b24404a29b6374",
        "processor_config.json": "f3ad45028447b3562b4752be0d5916d6806c1ef589091a469608dcf0faa1737c",
        "special_tokens_map.json": "2dfea2a426162316ff1567c82bc6d36d9690cd9f90455f075c77daca78b45c60",
        "tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
        "tokenizer_config.json": "dd9ce2ab89a3dd881bd9378f1a79b943a064b9275a7e1706d5b7b47b68977913",
        "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    },
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    """Publish a complete JSON record atomically within its output directory."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(root, expected):
    """Verify declared file bytes, permitting external paths through snapshot symlinks."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    for name, digest in expected.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe asset path: {name}")
        if sha256(root / relative) != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")


def resolve_models(cached_only=True):
    """Return the two pinned snapshots, downloaded only when explicitly requested."""
    from huggingface_hub import snapshot_download
    from .runtime.model import MODEL_REPO, MODEL_REVISION, VLM_REPO, VLM_REVISION

    policy = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_files_only=cached_only))
    vlm = Path(snapshot_download(VLM_REPO, revision=VLM_REVISION, local_files_only=cached_only))
    verify_files(policy, MODEL_FILES["policy"])
    verify_files(vlm, MODEL_FILES["vlm"])
    return policy, vlm


def verify_action_inputs(directory, manifest_path=None):
    """Check the archived input set or an explicitly declared rebuild from the same revision."""
    archived_path = HERE / "action" / "input-manifest.json"
    archived = read(archived_path)
    source = Path(manifest_path) if manifest_path is not None else archived_path
    supplied = read(source)
    if manifest_path is not None:
        fixed_keys = ("schema", "dataset_repo", "dataset_revision", "action_map_sha256")
        if (supplied.get("input_kind") != "fresh_pinned_source_rebuild"
                or any(supplied.get(key) != archived[key] for key in fixed_keys)
                or supplied.get("precomputed_inputs", {}).keys() != archived["precomputed_inputs"].keys()
                or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                       for value in supplied["precomputed_inputs"].values())):
            raise ValueError("Expected a complete rebuild manifest for the pinned C dataset and bindings")
    verify_files(archived_path.parent, {"action-map.json": archived["action_map_sha256"]})
    verify_files(directory, supplied["precomputed_inputs"])
    return {"action_input_manifest_sha256": sha256(source),
            "action_input_kind": supplied.get("input_kind", "historical_archive")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    models = actions.add_parser("models")
    models.add_argument("--download", action="store_true",
                        help="Fetch the two official pinned snapshots via Hugging Face Hub")
    snapshots = actions.add_parser("verify-models", help="Check both explicit local snapshots without Hub access")
    snapshots.add_argument("policy_snapshot", type=Path)
    snapshots.add_argument("vlm_snapshot", type=Path)
    action = actions.add_parser("action-inputs")
    action.add_argument("directory", type=Path)
    action.add_argument("--input-manifest", type=Path, help="Explicit complete rebuild manifest")
    args = parser.parse_args()
    if args.action == "models":
        policy, vlm = resolve_models(cached_only=not args.download)
        print(json.dumps({"policy_snapshot": str(policy), "vlm_snapshot": str(vlm)}, indent=2))
    elif args.action == "verify-models":
        verify_files(args.policy_snapshot, MODEL_FILES["policy"])
        verify_files(args.vlm_snapshot, MODEL_FILES["vlm"])
        print("All 18 pinned policy, VLM, tokenizer and processor files match")
    else:
        print(json.dumps(verify_action_inputs(args.directory, args.input_manifest), indent=2))


if __name__ == "__main__":
    main()
