"""Independently reload a fresh C6000 run and recompute its 900 Flow losses."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from reproduction.assets import MODEL_FILES, read, sha256, verify_action_inputs, verify_files, write
from .train import HERE, MICROBATCHES, PHASE_STEPS, SEED, learning_rate


def check_schedule(history, inputs):
    """Compare every observed view, source, position and scalar against the schedule."""
    from reproduction.runtime.action_training_inputs import view_name

    counts = Counter()
    step_total = 0
    with history.open(encoding="utf-8") as source:
        for step, line in enumerate(source, 1):
            row = json.loads(line)
            phase, local = divmod(step - 1, PHASE_STEPS)
            if ((row["step"], row["phase"], row["local_step"]) != (step, phase, local + 1)
                    or row["learning_rate"] != learning_rate(local + 1)
                    or not math.isfinite(row["gradient_norm"]) or len(row["micro"]) != MICROBATCHES):
                raise ValueError(f"Wrong schedule at step {step}")
            for micro, item in enumerate(row["micro"]):
                position = local * MICROBATCHES + micro
                exposure = inputs.exposures[position]
                source_row = inputs.rows[exposure["text_id"]]
                name = view_name(position, phase)
                text = source_row["original"] if name == "original" else source_row["target"]["rewrite"]
                if (any(item[k] != position for k in ("position", "noise_position", "time_position"))
                        or (item["phase"], item["source_id"], item["record_index"], item["view"], item["instruction"])
                        != (phase, exposure["text_id"], exposure["index"], name, text)
                        or not math.isfinite(item["loss"])):
                    raise ValueError(f"Wrong exposure at step {step}, microbatch {micro}")
                counts[name] += 1
            step_total = step
    if step_total != 6000 or counts != {"original": 24000, "rewrite": 24000}:
        raise ValueError("The action schedule was incomplete")
    return dict(counts)


def audit(args):
    """Audit a completed full run using a new model object and saved adapter files."""
    import torch
    from safetensors.torch import load_file
    from reproduction.runtime.action_training_inputs import ActionInputs
    from reproduction.runtime.model import full_state, load_model, parameter_digest, restore
    from .data_runtime import CachedVision, FormalData, offline_validation

    run = args.run.resolve(strict=True)
    attempt = read(run / "attempt.json")
    completed = read(run / "execution.json")
    if not completed["passed"] or completed["smoke"] or completed["updates"] != 6000:
        raise ValueError("Only a complete C6000 run can be audited")
    if attempt["parent_sha256"] != sha256(args.parent):
        raise ValueError("This parent is not the parent of the completed run")
    input_identity = verify_action_inputs(args.action_inputs, args.input_manifest)
    if any(attempt.get(key) != value for key, value in input_identity.items()):
        raise ValueError("The audited action inputs differ from the training input identity")
    verify_files(args.policy_snapshot, MODEL_FILES["policy"])
    verify_files(args.vlm_snapshot, MODEL_FILES["vlm"])
    output = run / "independent-audit"
    output.mkdir(exist_ok=False)
    runtime, auxiliary, _ = load_model(args.policy_snapshot, args.vlm_snapshot, parent=args.parent,
                                       seed=SEED, train="action", n_action_steps=10)
    policy = runtime[0]
    joint = torch.nn.ModuleDict({"policy": policy, "auxiliary": auxiliary})
    initial = full_state(policy)
    frozen = parameter_digest(joint)
    data = FormalData(args.action_inputs)
    cache = CachedVision(policy, args.action_inputs)
    try:
        inputs = ActionInputs(runtime, data, cache, read(HERE / "action-map.json"), args.action_inputs)
        counts = check_schedule(run / "history.jsonl", inputs)
        candidates = []
        for step in (0, 1000, 3000, 4000, 6000):
            node = run / f"step{step}"
            saved = read(node / "manifest.json")
            verify_files(node, {"adapter.safetensors": saved["adapter_sha256"],
                                "training_state.pt": saved["state_sha256"]})
            adapter = load_file(str(node / "adapter.safetensors"), device="cpu")
            restore(policy, adapter)
            changed = [key for key, value in adapter.items() if not torch.equal(value, initial[key])]
            if (len(changed) != (64 if step else 0) or any(".lm_expert.layers." not in key for key in changed)
                    or parameter_digest(joint) != saved["frozen_joint_sha256"] or saved["frozen_joint_sha256"] != frozen):
                raise RuntimeError(f"Wrong weight identity at step {step}")
            training = torch.load(node / "training_state.pt", map_location="cpu", weights_only=True)
            if training["updates"] != step:
                raise ValueError(f"Wrong training state at step {step}")
            if not step:
                if training["optimizer"] is not None:
                    raise ValueError("Step 0 must precede optimization")
            else:
                states = training["optimizer"]["state"]
                if len(states) != 64 or any(int(value["step"]) != (step - 1) % 3000 + 1 for value in states.values()):
                    raise ValueError(f"Wrong expert optimizer step at checkpoint {step}")
            actual = offline_validation(policy, runtime[1], data, cache, SEED)
            expected = read(node / "offline_validation.json")
            write(output / f"step{step}.json", actual)
            if actual != expected:
                raise ValueError(f"Saved losses differ from independent evaluation at step {step}")
            candidates.append({"step": step, "macro_loss": actual["macro_loss"],
                               "adapter_sha256": saved["adapter_sha256"]})
        write(output / "result.json", {"passed": True, "updates": 6000, "flow_cells": 900, "views": counts,
                                       "candidates": candidates})
        print(json.dumps(read(output / "result.json")))
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "policy-snapshot", "vlm-snapshot", "parent", "action-inputs"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--input-manifest", type=Path, help="Explicit complete rebuild manifest used for training")
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
