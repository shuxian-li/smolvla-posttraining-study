"""Independently check a new P0 run, then report differences from archived observations."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean

from reproduction import assets
from reproduction.language import run as language
from reproduction.simulation import backend, bank
from reproduction.simulation.bank import read, save, digest, require
from reproduction.simulation.build_preflight import EXPECTED
from .analysis import flow_key, ids_hash
from .protocol import ROOT, RESULTS, SEED, rows, indexed, historical_controls, make_text_cases, rollouts, label
from .run import snapshots


def audit_text(out, data, tok):
    expected = make_text_cases(data)
    results = indexed(read(out / "text.json"), "id")
    reference = indexed(rows(RESULTS / "text.csv"), "case_id")
    require(set(results) == set(reference) == {x["id"] for x in expected}, "Missing text result")
    identical, decisions, pending = Counter(), Counter(), []
    rewrites = {}
    for case in expected:
        uid = case["id"]
        rec, old = results[uid], reference[uid]
        prompt = language.prompt_ids(tok, case["prompt"])
        require(rec["input_ids"] == prompt and rec["prompt"] == case["prompt"] and
                ids_hash(prompt) == old["prompt_ids_sha256"], f"Wrong prompt {uid}")
        ids = rec["output_ids"]
        eos = tok.eos_token_id
        require(rec["max_new_tokens"] == case["budget"] and rec["eos_token_id"] == eos and
                0 < len(ids) <= case["budget"] and len(prompt) + case["budget"] <= 768 and
                eos not in ids[:-1] and (ids[-1] == eos or len(ids) == case["budget"]), f"EOS {uid}")
        completed = ids[-1] == eos
        text = tok.decode(ids[:-1], skip_special_tokens=False) if completed else None
        raw = tok.decode(ids, skip_special_tokens=False)
        require((raw, completed, text) == (rec["raw_completion"], rec["completed"], rec["text"]),
                f"Decoded result mismatch {uid}")
        same = ids == json.loads(old["p0_ids"]) and raw == old["p0_raw"]
        identical[case["kind"]] += int(same)
        if case["kind"] == "decision":
            pred = label(text, completed)
            require(rec["predicted"] == pred and rec["correct"] == (pred == case["expected"]),
                    f"Incorrect decision score {uid}")
            for group, included in (("dev", case["development"]), ("bank", case["bank_id"])):
                if included:
                    decisions[f"{group}_{case['expected']}_{pred or 'invalid'}"] += 1
        else:
            key = case["kind"] + "_" + case["language"]
            scores = rewrites.setdefault(key, dict(total=0, passed_unchanged=0, needs_review=0))
            scores["total"] += 1
            if same:
                scores["passed_unchanged"] += int(old["p0_pass"])
            else:
                scores["needs_review"] += 1
                pending.append(dict(id=uid, original=case["original"], target=case["expected"], generation=raw))
    return dict(generations=len(results), identical_token_streams=identical, decisions=decisions,
                rewrites=rewrites, changed_rewrites_for_review=pending)


def audit_flow(out):
    result = read(out / "flow.json")
    old = {flow_key(v): float(v["P0"]) for v in rows(RESULTS / "flow.csv")}
    new = {flow_key(v): float(v["loss"]) for v in result["cases"]}
    require(len(result["cases"]) == len(new) == len(old) == 180 and old.keys() == new.keys(),
            "Unmatched flow cases")
    require(all(isfinite(v) and v >= 0 for v in new.values()), "Bad loss")
    groups = {}
    for k, value in new.items():
        parts = k[3].split("_")
        group = "canonical" if parts[0] == "canonical" else parts[-2]
        groups.setdefault(f"task{parts[-1][1:]}_{group}", []).append(value)
    means = {k: mean(v) for k, v in groups.items()}
    require(means.keys() == result["stratum_means"].keys() and
            all(abs(v - result["stratum_means"][k]) < 1e-10 for k, v in means.items()),
            "Invalid per-stratum loss")
    macro = mean(means.values())
    require(len(groups) == 9 and abs(macro - result["macro_loss"]) < 1e-10, "Invalid macro loss")
    by_input = {k: mean(means[f"task{i}_{k}"] for i in range(3)) for k in ("canonical", "en", "zh")}
    return dict(items=len(new), macro=macro, by_input=by_input, exact_matches=sum(new[k] == old[k] for k in old),
                max_absolute_difference=max(abs(new[k] - old[k]) for k in old))


def check_attempt(folder, c, instruction, initial, tok, processors):
    result = read(folder / "result.json")
    init = c["initialization_index"]
    for field in ("task_id", "initialization_index", "noise_id"):
        require(c[field] == result[field], "Wrong condition field: " + field)
    steps = result["steps"]
    require(result["status"] == "completed" and 1 <= steps <= 280 and result["native_first_action_equal"]
            and result["prediction_calls"] == (steps + 9) // 10
            and result["formal_image_calls"] == 2 * result["prediction_calls"], "Invalid prediction counts")
    require(result["environment_seed"] == 1000 + init and
            result["policy_seed"] == (2000, 12000)[c["noise_id"]] + init, "Wrong seed")
    inp = read(folder / "action_input.json")
    require(result["initial_observation_sha256"] == inp["initial_observation_sha256"] == initial,
            "Initial observation drift")
    require(inp["text"] == instruction, "Non-RAW input")
    actual = inp["actual_preprocessed_language"]
    source = instruction + "\n"
    expected = tok(source, truncation=True, max_length=48, padding="max_length")
    require(actual["observation.language.tokens"] == [expected["input_ids"]] and
            actual["observation.language.attention_mask"] == [expected["attention_mask"]] and
            inp["untruncated_token_ids"] == tok(source, truncation=False)["input_ids"], "Bad action input")
    goals = read(folder / "goal_trace.json")
    require([g["control_step"] for g in goals] == list(range(steps)), "Invalid step sequence")
    endings = [g["is_success"] or g["terminated"] or g["truncated"] for g in goals]
    require(not any(endings[:-1]) and (endings[-1] or steps == 280)
            and goals[-1]["is_success"] == result["original_task_success"], "Invalid episode ending")
    proof = backend.audit_attempt(folder, processors)
    return result, proof


def audit_simulation(out, spec, data, tok, processors):
    import numpy as np

    controls = historical_controls(data)
    expected = rollouts(data, spec["smoke"])
    require(spec["cases"] == expected and spec["negative_rollouts"] == 0, "Wrong simulation plan")
    require(spec["fixtures"] == EXPECTED and spec["simulator_assets"] == data["settings"]["simulator_assets"],
            "Unrecognized simulation fixtures or assets")
    require(spec["controls_sha256"] == digest(ROOT / "results/closed-loop.csv"), "Reference changed")
    require({f.name for f in (out / "rollouts").iterdir()} == {r["condition_id"] for r in expected},
            "Missing or extra attempts")
    folder = out / "preflight"
    proof = read(folder / "result.json")
    require(proof["bitwise_equal"] and proof["actions"] == 20 and
            proof["fixed_batch_sha256"] == EXPECTED["fixed_batch.pt"] and
            proof["fixed_noises_sha256"] == EXPECTED["noises.npy"], "Wrong preflight")
    tests = []
    for stem in ("native_actions", "explicit_actions"):
        path = folder / (stem + ".npy")
        require(digest(path) == proof[stem + "_sha256"], "Corrupt preflight")
        tests.append(np.load(path, allow_pickle=False))
    require(len(tests[0]) == 20 and np.array_equal(*tests), "Native/cache mismatch")
    ref = indexed(rows(RESULTS / "paired.csv"), "condition_id")
    noise = {(int(v["seed"]), int(v["control_step"])): v["sha256"] for v in rows(RESULTS / "noise.csv")}
    checked = []
    for c in expected:
        key = c["condition_id"]
        instruction = data["instructions"][c["instruction_id"]]["original"]
        case = out / "rollouts" / key
        old = ref[key]
        result, audit = check_attempt(case, c, instruction, controls[key]["initial_state_sha256"], tok, processors)
        for b in read(case / "noise_audit.json"):
            require(b["sha256"] == noise[b["seed"], b["control_step"]], f"Wrong noise {key}")
        checked.append(dict(condition_id=key, steps=result["steps"], p0_raw=int(result["original_task_success"]),
                            result_sha256=digest(case / "result.json"), noise_sha256=digest(case / "noise_audit.json"),
                            actions_sha256=audit["executed_actions_sha256"],
                            physics_sha256=digest(case / "physical_trace.npz"),
                            e9_raw=int(old["e9_raw"]), e9_trim=int(old["e9_trim"]),
                            category=old["category"], task=int(old["task"]), init=int(old["init"]),
                            instruction_id=old["instruction_id"], matches_archived_outcome=(
                                int(result["original_task_success"]) == int(old["p0_raw"])),
                            actions_equal=audit["executed_actions_sha256"] == old["p0_actions_sha256"],
                            physics_equal=digest(case / "physical_trace.npz") == old["p0_trace_sha256"],
                            result_equal=digest(case / "result.json") == old["p0_result_sha256"]))
    return dict(smoke=spec["smoke"], checked=checked, successes=sum(r["p0_raw"] for r in checked),
                matched_action_files=sum(r["actions_equal"] for r in checked),
                matched_physical_files=sum(r["physics_equal"] for r in checked))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--policy-snapshot", type=Path)
    parser.add_argument("--vlm-snapshot", type=Path)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", MUJOCO_GL="osmesa",
                      PYOPENGL_PLATFORM="osmesa", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    out = args.run
    data = bank.load_bank()
    spec, done = read(out / "protocol.json"), read(out / "complete.json")
    upstream = data["settings"]["upstream"]
    require(spec["weight_revision"] == upstream["policy_revision"] and
            spec["vlm_revision"] == upstream["vlm_revision"], "Unexpected model revision")
    require(spec["mode"] == done["mode"] and spec["seed"] == SEED and
            spec["files"] == assets.MODEL_FILES and spec["inputs_sha256"] == data["input_sha256"]
            and spec["parameter_hash"] == done["parameters_after"] and
            spec["adapters"] == spec["optimizer_updates"] == 0 and
            done["protocol_sha256"] == digest(out / "protocol.json"), "Protocol or parameter mismatch")
    if spec["mode"] == "flow":
        if spec["action_input_kind"] == "historical_archive":
            require(spec["action_input_manifest_sha256"] == digest(ROOT / "reproduction/action/input-manifest.json"),
                    "Unknown historical input manifest")
        else:
            require(spec["action_input_kind"] == "fresh_pinned_source_rebuild", "Unsupported action inputs")
        result = audit_flow(out)
        require(result["items"] == done["loss_items"] and
                abs(result["macro"] - done["macro_loss"]) < 1e-10, "Flow receipt mismatch")
    else:
        from transformers import AutoTokenizer
        policy, vlm = snapshots(args)
        tok = AutoTokenizer.from_pretrained(str(vlm), local_files_only=True)
        if spec["mode"] == "text":
            require(spec["cases"] == make_text_cases(data) and done["action_calls"] == 0, "Text plan changed")
            result = audit_text(out, data, tok)
            require(result["generations"] == done["generations"], "Text receipt mismatch")
        else:
            require(spec["mode"] == "simulate", "Unknown P0 mode")
            result = audit_simulation(out, spec, data, tok, backend.cpu_postprocessors(policy, vlm))
            require(result["successes"] == done["goals"]["all"] and len(result["checked"]) == done["conditions"],
                    "Rollout receipt mismatch")
            if not result["smoke"]:
                from .analysis import simulation_report
                result["fresh_P0_vs_archived_E9"] = simulation_report(result["checked"], include_c6000=False)
    result.update(mode=spec["mode"], protocol_sha256=done["protocol_sha256"], status="audited")
    save(out / "cpu-audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ("checked", "fresh_P0_vs_archived_E9", "changed_rewrites_for_review")}, indent=2))


if __name__ == "__main__":
    main()
