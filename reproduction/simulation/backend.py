"""Actual LIBERO execution with the historical explicit ten-action cache.

Heavy imports occur only inside explicit execution/audit functions. This module
does not import the private experiment project or download any asset.
"""
from collections import Counter
import copy
import hashlib
import importlib.metadata
from pathlib import Path
import random
import time

from .bank import digest, require, save


def verify_installed_assets(settings, *, check_versions=True):
    """Check the active LIBERO path configuration, not an unused matching copy."""
    if check_versions:
        for name, version in settings["package_pins"].items():
            require(importlib.metadata.version(name) == version, f"Package pin differs: {name} expected {version}")
    from libero.libero import get_libero_path
    found = []
    for asset in settings["simulator_assets"]:
        kind = "init_states" if asset["filename"].endswith(".pruned_init") else "bddl_files"
        path = Path(get_libero_path(kind)) / settings["suite"] / asset["filename"]
        require(path.is_file() and digest(path) == asset["sha256"], f"Missing or changed active LIBERO asset: {asset['filename']}")
        found.append(dict(filename=asset["filename"], sha256=asset["sha256"]))
    return found


def parameter_digest(policy, auxiliary):
    """Hash all distinct parameter bytes, including frozen base and decoder tail."""
    total = hashlib.sha256()
    seen = set()
    for prefix, module in [("policy", policy), ("auxiliary", auxiliary)]:
        for name, value in module.named_parameters():
            if id(value) in seen:
                continue
            seen.add(id(value))
            require(not value.requires_grad, f"Inference parameter remains trainable: {prefix}.{name}")
            array = value.detach().cpu().contiguous().reshape(-1).view(__import__("torch").uint8).numpy()
            total.update(f"{prefix}.{name}:{value.dtype}:{tuple(value.shape)}".encode("utf-8"))
            total.update(array.tobytes())
    return total.hexdigest()


def load(policy_snapshot, vlm_snapshot, checkpoint):
    import torch
    from reproduction.runtime.model import load_model
    from .frontend import verify_shared
    require(torch.cuda.is_available(), "Fresh simulation requires the configured CUDA runtime")
    runtime, auxiliary, tokenizer = load_model(Path(policy_snapshot), Path(vlm_snapshot), parent=Path(checkpoint) / "adapter.safetensors",
                                               seed=20261018, train="frozen", n_action_steps=1)
    require(len(runtime) == 5, "Shared model loader must return policy/pre/post/env_pre/env_post")
    policy = runtime[0]
    policy.eval()
    auxiliary.eval()
    for module in (policy, auxiliary):
        for value in module.parameters():
            value.requires_grad_(False)
    require(policy.config.n_obs_steps == 1 and policy.config.n_action_steps == 1, "Unexpected native queue configuration")
    require(policy.config.chunk_size == 50 and policy.config.num_steps == 10, "Unexpected action horizon or Flow steps")
    require(policy.config.tokenizer_max_length == 48 and len(tokenizer) == 49280, "Unexpected action tokenizer")
    verify_shared(policy, auxiliary)
    return runtime, auxiliary, tokenizer


def add_batch(value):
    import numpy as np
    return {k: add_batch(v) for k, v in value.items()} if isinstance(value, dict) else np.expand_dims(value, 0)


def prepare(raw, text, env_pre, pre):
    from lerobot.envs.utils import preprocess_observation
    observation = preprocess_observation(add_batch(raw))
    observation["task"] = [text]
    return pre(env_pre(observation))


def initial_fingerprint(batch):
    import numpy as np
    result = hashlib.sha256()
    for name in sorted(k for k in batch if k.startswith("observation.images.") or k == "observation.state"):
        value = np.ascontiguousarray(batch[name].detach().cpu().numpy())
        result.update(f"{name}:{value.dtype}:{value.shape}".encode())
        result.update(value.tobytes())
    return result.hexdigest()


def physical_frame(env, target):
    import numpy as np
    wrapper = env._env
    inner, robot, sim = wrapper.env, wrapper.robots[0], wrapper.sim
    quaternion = np.asarray(sim.data.get_body_xquat(robot.robot_model.eef_name))
    return dict(eef_position=np.asarray(sim.data.site_xpos[robot.eef_site_id]).copy(),
                eef_quaternion_xyzw=quaternion[[1, 2, 3, 0]].copy(),
                gripper_joint=np.asarray(sim.data.qpos[robot._ref_gripper_joint_pos_indexes]).copy(),
                target_position=np.asarray(sim.data.body_xpos[inner.obj_body_id[target]]).copy(),
                sim_time=np.asarray(sim.data.time).copy())


def paired_noise(seed, absolute_control_step, shape, device):
    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed + 100003 * absolute_control_step)
    return torch.randn(shape, generator=generator).to(device)


def preflight(runtime, fixed_batch, fixed_noises, output):
    """Real 20-action native/cache equivalence on a fixed training observation.

    The input files are explicit assets. No environment or optimizer is created.
    """
    import numpy as np
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import populate_queues, ACTION
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    policy = runtime[0]
    batch = torch.load(fixed_batch, map_location="cpu", weights_only=True)
    require(isinstance(batch, dict), "Fixed batch must be a saved processed observation dictionary")
    batch = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    noises = np.load(fixed_noises, allow_pickle=False)
    require(noises.shape == (2, 1, 50, 32), "Preflight requires two fixed (1,50,32) noises")
    require(noises.dtype == np.float32, "Preflight noises must preserve float32 CPU Gaussian values")
    native, explicit, pending = [], [], []
    try:
        with torch.inference_mode():
            policy.config.n_action_steps = 10
            policy.reset()
            for step in range(20):
                noise = torch.from_numpy(noises[step // 10].copy()).to("cuda")
                native.append(policy.select_action(copy.deepcopy(batch), noise=noise).detach().cpu())
            policy.config.n_action_steps = 1
            policy.reset()
            for step in range(20):
                prepared = policy._prepare_batch(copy.deepcopy(batch))
                policy._queues = populate_queues(policy._queues, prepared, exclude_keys=[ACTION])
                if not pending:
                    noise = torch.from_numpy(noises[step // 10].copy()).to("cuda")
                    block = policy._get_action_chunk(prepared, noise=noise)
                    require(tuple(block.shape) == (1, 50, 7), "Preflight prediction shape differs")
                    pending.extend(block[:, :10].transpose(0, 1))
                explicit.append(pending.pop(0).detach().cpu())
        first, second = torch.stack(native), torch.stack(explicit)
        require(torch.equal(first, second), "Native 10-action and explicit 10-action cache differ")
        np.save(output / "native_actions.npy", first.numpy())
        np.save(output / "explicit_actions.npy", second.numpy())
        proof = dict(status="passed", actions=20, distinct_noise_blocks=2, bitwise_equal=True,
                     environment_instances=0, optimizer_updates=0, model_forward_execution=True,
                     fixed_batch_sha256=digest(fixed_batch), fixed_noises_sha256=digest(fixed_noises),
                     native_actions_sha256=digest(output / "native_actions.npy"),
                     explicit_actions_sha256=digest(output / "explicit_actions.npy"))
        save(output / "result.json", proof)
        return proof
    finally:
        policy.config.n_action_steps = 1
        policy.reset()


def execute(runtime, tokenizer, condition, text, folder, settings, *, expected_initial_hash=None):
    """One real attempt. A task-goal failure is a completed outcome, never a retry."""
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv
    from lerobot.policies.smolvla.modeling_smolvla import populate_queues, ACTION

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    policy, pre, post, env_pre, env_post = runtime
    task, init, noise_id = condition["task_id"], condition["initialization_index"], condition["noise_id"]
    suite = benchmark.get_benchmark_dict()[settings["suite"]](task_order_index=settings["task_order_index"])
    target = settings["tasks"][task]["body_name"]
    descriptor = suite.get_task(task)
    require(Path(descriptor.bddl_file).stem == settings["tasks"][task]["task_name"], "LIBERO task index/order differs from the frozen bank")
    seed = settings["policy_seed_bases"][noise_id] + init
    env = LiberoEnv(task_suite=suite, task_id=task, task_suite_name=settings["suite"], obs_type="pixels_agent_pos",
                    observation_height=256, observation_width=256, control_freq=20, num_steps_wait=10,
                    episode_length=280, init_states=True, hard_reset=True)
    original_embed = policy.model.vlm_with_expert.embed_image
    counters = Counter()

    def embed(image):
        require(tuple(image.shape) == (1, 3, 512, 512), "Model image shape differs from the protocol")
        counters["image_calls"] += 1
        return original_embed(image)

    predictions, noise_arrays, noise_records, actions, goals, latencies = [], [], [], [], [], []
    frames, pending = [], []
    native_equal, engineering_images = None, 0
    writer = None
    policy.model.vlm_with_expert.embed_image = embed
    try:
        random.seed(1000 + init)
        np.random.seed(1000 + init)
        torch.manual_seed(1000 + init)
        env.init_state_id = init
        raw = env.reset(seed=1000 + init)[0]
        policy.reset()
        first_batch = prepare(copy.deepcopy(raw), text, env_pre, pre)
        initial_hash = initial_fingerprint(first_batch)
        require(expected_initial_hash is None or initial_hash == expected_initial_hash, "Paired initial observation differs")
        input_evidence = {k: v.detach().cpu().tolist() for k, v in first_batch.items() if "language" in k and hasattr(v, "detach")}
        save(folder / "action_input.json", dict(text=text, untruncated_token_ids=tokenizer(text + "\n", truncation=False)["input_ids"],
                                               actual_preprocessed_language=input_evidence, initial_observation_sha256=initial_hash))
        frames.append(physical_frame(env, target))
        writer = imageio.get_writer(str(folder / "rollout.mp4"), fps=20, codec="libx264")
        success, reward_sum = False, 0.0
        with torch.inference_mode():
            for step in range(280):
                writer.append_data(np.concatenate([raw["pixels"][k][::-1, ::-1] for k in ("image", "image2")], axis=1))
                batch = prepare(raw, text, env_pre, pre)
                if not pending:
                    noise = paired_noise(seed, step, (1, policy.config.chunk_size, policy.config.max_action_dim), "cuda")
                    if not predictions:
                        before_images = counters["image_calls"]
                        native = policy.select_action(copy.deepcopy(batch), noise=noise).detach().clone()
                        engineering_images = counters["image_calls"] - before_images
                        counters["image_calls"] = before_images
                        policy.reset()
                    policy.eval()
                    prepared = policy._prepare_batch(batch)
                    policy._queues = populate_queues(policy._queues, prepared, exclude_keys=[ACTION])
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    block = policy._get_action_chunk(prepared, noise=noise)
                    torch.cuda.synchronize()
                    latencies.append(time.perf_counter() - started)
                    require(tuple(block.shape) == (1, 50, 7), "Prediction block shape differs")
                    if not predictions:
                        native_equal = torch.equal(native, block[:, 0])
                        require(native_equal, "Native first action differs from the explicit-cache first action")
                    predictions.append(block[0].detach().cpu().numpy().astype(np.float32, copy=True))
                    array = noise.detach().cpu().numpy().copy()
                    noise_arrays.append(array)
                    noise_records.append(dict(control_step=step, seed=seed, shape=list(array.shape),
                                              sha256=hashlib.sha256(array.tobytes()).hexdigest()))
                    pending.extend(block[:, :10].transpose(0, 1))
                else:
                    policy.eval()
                    prepared = policy._prepare_batch(batch)
                    policy._queues = populate_queues(policy._queues, prepared, exclude_keys=[ACTION])
                action = env_post({"action": post(pending.pop(0))})["action"][0].cpu().numpy()
                require(action.shape == (7,) and np.isfinite(action).all(), "Nonfinite or invalid action")
                actions.append(action.copy())
                raw, reward, terminated, truncated, info = env.step(action)
                frames.append(physical_frame(env, target))
                goal = bool(info.get("is_success", False))
                goals.append(dict(control_step=step, is_success=goal, terminated=bool(terminated), truncated=bool(truncated)))
                reward_sum += float(reward)
                success = success or goal
                if terminated or truncated or success:
                    break
            writer.append_data(np.concatenate([raw["pixels"][k][::-1, ::-1] for k in ("image", "image2")], axis=1))
        writer.close()
        writer = None
        trace = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
        require(np.allclose(np.diff(trace["sim_time"]), .05, atol=1e-8, rtol=0), "Actual control period differs")
        require(counters["image_calls"] == 2 * len(predictions), "Unexpected image calls inside the ten-action cache")
        np.save(folder / "executed_actions.npy", np.stack(actions))
        np.save(folder / "predicted_chunks_normalized.npy", np.stack(predictions))
        np.save(folder / "sampled_noise.npy", np.stack(noise_arrays))
        np.savez_compressed(folder / "physical_trace.npz", **trace)
        save(folder / "noise_audit.json", noise_records)
        save(folder / "goal_trace.json", goals)
        save(folder / "inference_latencies.json", latencies)
        result = dict(status="completed", original_task_success=success, steps=len(actions), reward_sum=reward_sum,
                      task_id=task, initialization_index=init, noise_id=noise_id, environment_seed=1000 + init,
                      policy_seed=seed, initial_observation_sha256=initial_hash, environment_instances=1,
                      environment_reset_calls=1, environment_step_calls=len(actions), prediction_calls=len(predictions),
                      official_select_action_first_block_check=True, native_first_action_equal=native_equal,
                      extra_engineering_prediction_calls=1, extra_engineering_image_calls=engineering_images,
                      formal_image_calls=counters["image_calls"], full_prediction_blocks_saved=True)
        save(folder / "result.json", result)
        return result
    finally:
        policy.model.vlm_with_expert.embed_image = original_embed
        if writer is not None:
            writer.close()
        env.close()


def cpu_postprocessors(policy_snapshot, vlm_snapshot):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.envs.configs import LiberoEnv as LiberoConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from reproduction.runtime.model import processor_overrides
    cfg = SmolVLAConfig.from_pretrained(str(policy_snapshot))
    cfg.device = "cpu"
    cfg.vlm_model_name = str(vlm_snapshot)
    _, post = make_pre_post_processors(cfg, pretrained_path=str(policy_snapshot),
                                       preprocessor_overrides=processor_overrides(vlm_snapshot, "cpu"))
    _, env_post = make_env_pre_post_processors(LiberoConfig(task="libero_object", task_ids=[0], observation_height=256, observation_width=256), cfg)
    return post, env_post


def audit_attempt(folder, processors):
    """Independent CPU reconstruction, with no policy or simulator creation."""
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from .bank import read
    folder = Path(folder)
    result = read(folder / "result.json")
    actions = np.load(folder / "executed_actions.npy", allow_pickle=False)
    chunks = np.load(folder / "predicted_chunks_normalized.npy", allow_pickle=False)
    noises = np.load(folder / "sampled_noise.npy", allow_pickle=False)
    noise_records = read(folder / "noise_audit.json")
    goals = read(folder / "goal_trace.json")
    trace = dict(np.load(folder / "physical_trace.npz", allow_pickle=False))
    steps = result["steps"]
    require(actions.shape == (steps, 7) and np.isfinite(actions).all(), "Bad action array")
    require(chunks.shape == ((steps + 9) // 10, 50, 7) and np.isfinite(chunks).all(), "Bad full prediction array")
    require(noises.shape == (len(chunks), 1, 50, 32), "Bad stored noise array")
    require(len(noise_records) == len(chunks), "Noise denominator differs")
    for index, (record, noise) in enumerate(zip(noise_records, noises)):
        require(record["control_step"] == index * 10 and record["seed"] == result["policy_seed"], "Noise schedule differs")
        expected = paired_noise(record["seed"], record["control_step"], tuple(record["shape"]), "cpu").numpy()
        require(np.array_equal(noise, expected) and hashlib.sha256(noise.tobytes()).hexdigest() == record["sha256"], "CPU noise bytes differ")
    post, env_post = processors
    normalized = chunks[:, :10].reshape(-1, 7)[:steps]
    with torch.no_grad():
        decoded = np.stack([env_post({"action": post(torch.from_numpy(a[None].copy()))})["action"][0].cpu().numpy() for a in normalized])
    require(np.allclose(decoded, actions, rtol=0, atol=1e-7), "Executed actions do not match the ten-action cached predictions")
    require(len(goals) == steps and any(g["is_success"] for g in goals) == result["original_task_success"], "Goal record differs")
    require(all(len(v) == steps + 1 and np.isfinite(v).all() for v in trace.values()), "Bad physical trace")
    require(np.allclose(np.diff(trace["sim_time"]), .05, rtol=0, atol=1e-8), "Physical control period differs")
    with imageio.get_reader(folder / "rollout.mp4") as reader:
        require(reader.count_frames() == steps + 1 and reader.get_meta_data()["fps"] == 20, "Video frames/fps differ")
    require(result["environment_instances"] == result["environment_reset_calls"] == 1 and result["environment_step_calls"] == steps, "Environment counters differ")
    return dict(status="passed", independent_CPU=True, policy_loads=0, environment_instances=0, steps=steps,
                executed_actions_sha256=digest(folder / "executed_actions.npy"), predicted_chunks_sha256=digest(folder / "predicted_chunks_normalized.npy"))
