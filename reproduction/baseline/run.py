"""Official P0 only. No adapter, no training and no fallback to E9 or gold text."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform

from reproduction import assets
from reproduction.language import run as language
from reproduction.runtime.model import MODEL_REVISION, VLM_REVISION, processor_overrides
from reproduction.simulation import backend, bank, frontend
from reproduction.simulation.bank import digest, read, require, save
from reproduction.simulation.build_preflight import EXPECTED

from .protocol import SEED, ROOT, historical_controls, label, make_text_cases, rollouts


def snapshots(args):
    if args.policy_snapshot is None and args.vlm_snapshot is None:
        return assets.resolve_models(cached_only=True)
    require(args.policy_snapshot and args.vlm_snapshot, "Provide both snapshots or use the cache")
    assets.verify_files(args.policy_snapshot, assets.MODEL_FILES["policy"])
    assets.verify_files(args.vlm_snapshot, assets.MODEL_FILES["vlm"])
    return args.policy_snapshot.resolve(), args.vlm_snapshot.resolve()


def load_official(policy_dir, vlm_dir):
    """Match the historical inference code. The training loader would insert LoRA."""
    import torch
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from transformers import AutoTokenizer
    from reproduction.runtime.vla_language_auxiliary import SharedLanguageAuxiliary

    require(torch.cuda.is_available(), "The pinned inference protocol requires CUDA")
    torch.manual_seed(SEED)
    cfg = SmolVLAConfig.from_pretrained(str(policy_dir))
    cfg.device = "cuda"
    cfg.n_action_steps = 1  # backend explicitly consumes the first ten of each block
    cfg.load_vlm_weights = False
    cfg.vlm_model_name = str(vlm_dir)
    policy = SmolVLAPolicy.from_pretrained(str(policy_dir), config=cfg, strict=True).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(policy_dir),
                                         preprocessor_overrides=processor_overrides(vlm_dir, "cuda"))
    env = LiberoEnv(task="libero_object", task_ids=[0], observation_height=256, observation_width=256)
    env_pre, env_post = make_env_pre_post_processors(env, cfg)
    policy.requires_grad_(False)
    auxiliary = SharedLanguageAuxiliary(policy, vlm_dir).eval()
    auxiliary.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(str(vlm_dir), local_files_only=True)
    frontend.verify_shared(policy, auxiliary)
    for module in (policy, auxiliary):
        require(not any("lora_" in name.lower() for name in module.state_dict()), "Unexpected LoRA")
        require(not any(p.requires_grad for p in module.parameters()), "Unexpected trainable weight")
    require((cfg.chunk_size, cfg.num_steps, cfg.n_obs_steps, cfg.n_action_steps,
             cfg.tokenizer_max_length, len(tok)) == (50, 10, 1, 1, 48, 49280), "P0 config drift")
    return (policy, pre, post, env_pre, env_post), auxiliary, tok


def generate_text(runtime, auxiliary, tok, cases, out):
    """Decision and B/E are independent calls. Never condition inclusion on model output."""
    records = []
    for item in cases:
        if item["kind"] == "decision":
            trace = frontend.generate(runtime[0], auxiliary, tok, item["original"], "decision")
            result = dict(input_ids=trace["prompt_token_ids"], output_ids=trace["token_ids"],
                          completed=trace["status"] == "complete", text=trace["text"],
                          raw_completion=trace["raw_completion"], eos_token_id=trace["eos_token_id"])
        else:
            result = language.reply(auxiliary, tok, item["prompt"], item["budget"])
        result.update(id=item["id"], prompt=item["prompt"], max_new_tokens=item["budget"])
        if item["kind"] == "decision":
            result["predicted"] = label(result["text"], result["completed"])
            result["correct"] = result["predicted"] == item["expected"]
        records.append(result)
        if len(records) % 20 == 0:
            print("Generated", len(records), "of", len(cases), flush=True)
    save(out / "text.json", records)
    return dict(generations=len(records), decision_cases=123, bank=75, development=84,
                shared_refusals=36, same_language=48, english_target=48, action_calls=0,
                complete=sum(r["completed"] for r in records))


def evaluate_flow(runtime, inputs, out):
    from reproduction.action.data_runtime import CachedVision, FormalData, offline_validation

    cache = CachedVision(runtime[0], inputs)
    try:
        result = offline_validation(runtime[0], runtime[1], FormalData(inputs), cache, SEED)
    finally:
        cache.close()
    require(len(result["cases"]) == 180 and len(result["stratum_means"]) == 9, "Bad flow coverage")
    save(out / "flow.json", result)
    return dict(loss_items=180, macro_loss=result["macro_loss"])


def simulate(runtime, tok, data, cases, fixtures, out):
    controls = historical_controls(data)
    proof = out / "preflight"
    if not proof.exists():
        backend.preflight(runtime, fixtures / "fixed_batch.pt", fixtures / "noises.npy", proof)
    preflight = read(proof / "result.json")
    require(preflight["bitwise_equal"] and preflight["actions"] == 20, "Preflight failed")
    hits, counts = Counter(), Counter()
    for pos, c in enumerate(cases, 1):
        key = c["condition_id"]
        original = data["instructions"][c["instruction_id"]]
        initial = controls[key]["initial_state_sha256"]
        folder = out / "rollouts" / key
        # Both success and failure are terminal. Never retry a failed task.
        if not folder.exists():
            backend.execute(runtime, tok, c, original["original"], folder, data["settings"],
                            expected_initial_hash=initial)
        require((folder / "result.json").is_file(), f"Incomplete attempt {key}, inspect before recovery")
        result = read(folder / "result.json")
        require(result["status"] == "completed" and result["initial_observation_sha256"] == initial
                and read(folder / "action_input.json")["text"] == original["original"],
                f"Wrong P0 RAW input or incomplete result: {key}")
        for category in ("all", original["category"]):
            hits[category] += int(result["original_task_success"])
            counts[category] += 1
        if pos <= 2 or pos % 10 == 0:
            print(key, pos, "/", len(cases), "successes", hits["all"], flush=True)
    return dict(conditions=len(cases), goals=dict(hits), denominators=dict(counts))


@contextmanager
def exclusive_run(path, resume):
    """Serialize writes to the same Linux run directory, including resume."""
    import fcntl
    path.mkdir(parents=True, exist_ok=resume)
    with (path / "running.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (path / "complete.json").exists(), "Completed output is immutable")
        if resume:
            require((path / "protocol.json").is_file(), "Cannot resume without a protocol")
        yield


def execute(args):
    data = bank.load_bank()
    text = make_text_cases(data)
    cases = rollouts(data, args.smoke)
    if args.mode == "plan":
        return dict(text_generations=len(text), decision_dev=84, decision_bank=75, common_refusals=36,
                    B=48, E=48, flow_items=180, simulations=len(cases), negative_rollouts=0,
                    inputs_sha256=data["input_sha256"], ids=[c["condition_id"] for c in cases])
    require(args.output is not None, "Set --output to a new directory outside this repository")
    require(args.mode == "simulate" or not (args.smoke or args.resume), "Smoke/resume is simulation only")
    require(not args.input_manifest or args.mode == "flow", "Input manifest is for flow only")
    os.environ.update(HF_HUB_OFFLINE="1", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
                      OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", LP_NUM_THREADS="4")
    import torch

    model_paths = snapshots(args)
    code = [Path(__file__), Path(backend.__file__), Path(frontend.__file__), Path(bank.__file__),
            Path(language.__file__), Path(__file__).with_name("protocol.py"),
            ROOT / "reproduction/runtime/vla_language_auxiliary.py",
            ROOT / "reproduction/action/data_runtime.py"]
    spec = dict(mode=args.mode, seed=SEED, weight_revision=MODEL_REVISION, vlm_revision=VLM_REVISION,
                adapters=0, optimizer_updates=0, inputs_sha256=data["input_sha256"],
                files=assets.MODEL_FILES, python=platform.python_version(), torch=str(torch.__version__),
                sources={str(p.resolve().relative_to(ROOT)): digest(p) for p in code})
    if args.mode == "simulate":
        require(args.fixtures, "Provide --fixtures containing fixed_batch.pt and noises.npy")
        assets.verify_files(args.fixtures, EXPECTED)
        spec.update(smoke=args.smoke, cases=cases, fixtures=EXPECTED, negative_rollouts=0,
                    simulator_assets=backend.verify_installed_assets(data["settings"]),
                    controls_sha256=digest(ROOT / "results/closed-loop.csv"))
    if args.mode == "flow":
        require(args.action_inputs, "Provide --action-inputs")
        spec.update(assets.verify_action_inputs(args.action_inputs, args.input_manifest))
    if args.mode == "text":
        spec.update(cases=text)
    out = args.output.resolve()
    with exclusive_run(out, args.resume):
        runtime, aux, tok = load_official(*model_paths)
        spec["parameter_hash"] = backend.parameter_digest(runtime[0], aux)
        if args.resume:
            require(read(out / "protocol.json") == spec, "Resume inputs, weights or code changed")
        else:
            save(out / "protocol.json", spec)
        if args.mode == "text":
            result = generate_text(runtime, aux, tok, text, out)
        elif args.mode == "flow":
            result = evaluate_flow(runtime, args.action_inputs, out)
        else:
            result = simulate(runtime, tok, data, cases, args.fixtures, out)
        after = backend.parameter_digest(runtime[0], aux)
        require(after == spec["parameter_hash"], "Parameters changed during inference")
        result.update(mode=args.mode, protocol_sha256=digest(out / "protocol.json"), parameters_after=after)
        save(out / "complete.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "text", "flow", "simulate"])
    for arg in ("output", "policy-snapshot", "vlm-snapshot", "fixtures", "action-inputs", "input-manifest"):
        parser.add_argument("--" + arg, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Only c0000 and c0300, no full-rate claim")
    parser.add_argument("--resume", action="store_true", help="Resume matching, incomplete simulation runs")
    print(json.dumps(execute(parser.parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
