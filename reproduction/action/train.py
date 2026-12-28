"""Run the paired-view C6000 expert experiment with verified local inputs."""

import argparse
import json
import math
from pathlib import Path

from reproduction.assets import MODEL_FILES, read, sha256, verify_action_inputs, verify_files, write


HERE = Path(__file__).resolve().parent
SEED = 20261018
MICROBATCHES = 8
PHASE_STEPS = 3000
CHECKPOINTS = {1000, 3000, 4000, 6000}


def learning_rate(step):
    """Use the original per-phase 150-step warmup and cosine decay."""
    import numpy as np

    if not 1 <= step <= PHASE_STEPS:
        raise ValueError("Optimizer step is outside the declared phase")
    factor = step / 150 if step <= 150 else float((1 + np.cos(np.pi * (step - 150) / (PHASE_STEPS - 150))) / 2)
    return 1e-4 * factor


def train(args):
    """Train expert LoRA in a fresh directory and write model-derived validation."""
    import torch
    from safetensors.torch import save_file
    from reproduction.runtime.action_training_inputs import ActionInputs
    from reproduction.runtime.model import full_state, load_model, parameter_digest
    from .data_runtime import CachedVision, FormalData, offline_validation

    bindings = HERE / "action-map.json"
    input_identity = verify_action_inputs(args.action_inputs, args.input_manifest)
    verify_files(args.policy_snapshot, MODEL_FILES["policy"])
    verify_files(args.vlm_snapshot, MODEL_FILES["vlm"])
    parent_sha256 = sha256(args.parent)
    if parent_sha256 != args.parent_sha256.lower():
        raise ValueError("Parent snapshot bytes differ from the supplied lineage SHA-256")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "attempt.json", {"kind": "single_update_smoke" if args.smoke else "full_6000",
                                    "parent_sha256": parent_sha256, "seed": SEED, **input_identity})

    runtime, auxiliary, _ = load_model(args.policy_snapshot, args.vlm_snapshot, parent=args.parent,
                                       seed=SEED, train="action", n_action_steps=10)
    policy = runtime[0]
    params = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    joint = torch.nn.ModuleDict({"policy": policy, "auxiliary": auxiliary})
    initial = full_state(policy)
    frozen = parameter_digest(joint)
    data = FormalData(args.action_inputs)
    cache = CachedVision(policy, args.action_inputs)
    views = {"original": 0, "rewrite": 0}
    updates = 0
    optimizer = None

    def checkpoint(step):
        target = output / f"step{step}"
        target.mkdir()
        adapter = target / "adapter.safetensors"
        save_file(full_state(policy), str(adapter))
        state_path = target / "training_state.pt"
        torch.save({"optimizer": optimizer.state_dict() if optimizer else None,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                    "updates": step, "view_counts": dict(views)}, state_path)
        validation = offline_validation(policy, runtime[1], data, cache, SEED)
        write(target / "offline_validation.json", validation)
        if parameter_digest(joint) != frozen:
            raise RuntimeError("Frozen weights changed during action optimization")
        write(target / "manifest.json", {"updates": step, "adapter_sha256": sha256(adapter),
                                          "state_sha256": sha256(state_path), "parent_adapter_sha256": parent_sha256,
                                          "frozen_joint_sha256": frozen, "view_counts": dict(views),
                                          "offline_macro_loss": validation["macro_loss"]})

    try:
        inputs = ActionInputs(runtime, data, cache, read(bindings), args.action_inputs)
        if not args.smoke:
            checkpoint(0)
        with (output / "history.jsonl").open("x", encoding="utf-8") as history:
            for phase in range(1 if args.smoke else 2):
                optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
                for step in range(1, (1 if args.smoke else PHASE_STEPS) + 1):
                    lr = learning_rate(step)
                    optimizer.param_groups[0]["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    records = []
                    for micro in range(MICROBATCHES):
                        position = (step - 1) * MICROBATCHES + micro
                        loss, row = inputs.loss(position, phase)
                        if not loss.requires_grad or loss.ndim != 0 or not torch.isfinite(loss):
                            raise RuntimeError(f"Invalid Flow loss at phase {phase}, input {position}")
                        (loss / MICROBATCHES).backward()
                        row["loss"] = float(loss.detach())
                        views[row["view"]] += 1
                        records.append(row)
                    if any(param.grad is None or not torch.isfinite(param.grad).all() for param in params):
                        raise RuntimeError("Missing or non-finite expert gradients")
                    if any(p.grad is not None for p in joint.parameters() if not p.requires_grad):
                        raise RuntimeError("A frozen parameter acquired a gradient")
                    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                    if not math.isfinite(norm):
                        raise RuntimeError("Non-finite expert gradient norm")
                    optimizer.step()
                    updates += 1
                    history.write(json.dumps({"step": updates, "phase": phase, "local_step": step,
                                              "learning_rate": lr, "gradient_norm": norm, "micro": records},
                                             ensure_ascii=False, allow_nan=False) + "\n")
                    if updates == 1 or updates % 25 == 0:
                        history.flush()
                        write(output / "progress.json", {"updates": updates, "planned": 1 if args.smoke else 6000})
                    if updates in CHECKPOINTS:
                        checkpoint(updates)
        final = full_state(policy)
        changed = [key for key, value in final.items() if not torch.equal(value, initial[key])]
        if not changed or any(".lm_expert.layers." not in key for key in changed) or parameter_digest(joint) != frozen:
            raise RuntimeError("Adapter update violated the declared training scope")
        if not args.smoke and (updates != 6000 or len(changed) != 64 or views != {"original": 24000, "rewrite": 24000}):
            raise RuntimeError("Incomplete action-expert training schedule")
        write(output / "execution.json", {"passed": True, "smoke": args.smoke, "updates": updates,
                                          "views": views, "expert_changed": len(changed),
                                          "full_offline_validation": not args.smoke})
        print(json.dumps(read(output / "execution.json")))
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-snapshot", required=True, type=Path)
    parser.add_argument("--vlm-snapshot", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path, help="B15 adapter.safetensors")
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--action-inputs", required=True, type=Path)
    parser.add_argument("--input-manifest", type=Path, help="Explicit complete rebuild manifest")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="One real update; no historical score")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
