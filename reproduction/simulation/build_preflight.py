"""Recreate the fixed GPU preflight inputs from the original C observation."""

import argparse
import json
from pathlib import Path

from reproduction.assets import HERE, MODEL_FILES, read, sha256, verify_action_inputs, verify_files, write


EXPECTED = {
    "fixed_batch.pt": "91ba119d15fc7561495904ac01103fdb9cb27bfe85fc6d753544de9a0f607b32",
    "noises.npy": "e5a331ad7faa1b5138b1001e91cece462cf964778cf6325e8505a6ea878404e4",
}
INDEX = 11713


def build(args):
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from reproduction.action.data_runtime import FormalData
    from reproduction.runtime.model import processor_overrides
    from .backend import paired_noise

    if args.input_manifest is not None:
        verify_action_inputs(args.action_inputs, args.input_manifest)
    else:
        manifest = read(HERE / "action" / "input-manifest.json")
        names = ("records.json", "numeric.npz", "images.npy", "language.json")
        verify_files(args.action_inputs, {name: manifest["precomputed_inputs"][name] for name in names})
    verify_files(args.policy_snapshot, MODEL_FILES["policy"])
    verify_files(args.vlm_snapshot, MODEL_FILES["vlm"])
    data = FormalData(args.action_inputs)
    row = data.records[INDEX]
    if (row["split"], row["task_id"], row["episode"], row["frame"]) != ("train", 0, 1152, 14):
        raise ValueError("The preflight observation does not match its pinned task and frame")
    canonical = next(item["original"] for item in read(HERE / "action" / "action-map.json")
                     if item["source_id"] == "canonical_t0")
    config = SmolVLAConfig.from_pretrained(str(args.policy_snapshot))
    config.device = "cuda"
    config.n_action_steps = 10
    config.load_vlm_weights = False
    config.vlm_model_name = str(args.vlm_snapshot)
    pre, _ = make_pre_post_processors(config, pretrained_path=str(args.policy_snapshot),
                                      preprocessor_overrides=processor_overrides(args.vlm_snapshot, "cuda"))
    batch = pre(default_collate([data.sample(INDEX, canonical, real_images=True)]))
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save({name: value.detach().cpu() if torch.is_tensor(value) else value for name, value in batch.items()},
               args.output / "fixed_batch.pt")
    np.save(args.output / "noises.npy", np.stack([paired_noise(2010, step, (1, 50, 32), "cpu").numpy()
                                                 for step in (0, 10)]))
    actual = {name: sha256(args.output / name) for name in EXPECTED}
    proof = {"passed": actual == EXPECTED, "files_sha256": actual, "expected_sha256": EXPECTED,
             "observation_index": INDEX, "model_forwards": 0, "environment_instances": 0}
    write(args.output / "build.json", proof)
    if not proof["passed"]:
        raise ValueError("Generated preflight files differ from the archived bytes; inspect build.json")
    print(json.dumps(proof))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy-snapshot", "vlm-snapshot", "action-inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, help="Explicit complete C rebuild manifest")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
