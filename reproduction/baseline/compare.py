"""Join a full audited P0 run to freshly generated F/RAW and G2/TRIM_INTERFACE arms."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from pathlib import Path

from reproduction.simulation import bank
from reproduction.simulation.bank import read, save, require, digest
from reproduction.simulation.evaluate import actual_marker

from .analysis import intervals, simulation_report
from .protocol import indexed, rollouts


def paired_noise(left, right):
    require(bool(left) and bool(right), "Empty prediction schedule")
    for i, (a, b) in enumerate(zip(left, right)):
        require(a["control_step"] == b["control_step"] == i * 10 and a["seed"] == b["seed"]
                and a["sha256"] == b["sha256"], f"Noise changed at block {i}")
    return min(len(left), len(right))


def write_rows(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def trajectory(path, arm, folder):
    import numpy as np
    with np.load(folder / "physical_trace.npz", allow_pickle=False) as log:
        seconds = log["sim_time"] - log["sim_time"][0]
        target, eef = log["target_position"] * 100, log["eef_position"] * 100
        return [dict(condition=path, model=arm, step=i, t_seconds=round(float(t), 3),
                     target_z_cm=target[i, 2], eef_z_cm=eef[i, 2],
                     distance_cm=np.linalg.norm(target[i] - eef[i])) for i, t in enumerate(seconds)]


def compare(p0, e9, output, bootstrap):
    inputs = bank.load_bank()
    audit = read(p0 / "cpu-audit.json")
    require(not audit["smoke"] and audit["mode"] == "simulate" and audit["status"] == "audited"
            and audit["protocol_sha256"] == digest(p0 / "protocol.json"), "Need a full audited P0 run")
    checks = indexed(audit["checked"], "condition_id")
    require(set(checks) == set(inputs["by_condition"]), "Missing P0 results")
    manifest = read(e9 / "run-manifest.json")
    identity = manifest["identity"]
    require(manifest["status"] == "real_GPU_preflight_passed" and
            identity["input_sha256"] == inputs["input_sha256"], "Different bank or missing preflight")
    weights = read(e9 / "preflight/weights_unchanged.json")["parameter_sha256"]
    for field, expected in inputs["settings"]["backbone_files_sha256"].items():
        require(identity[field] == expected, f"Unmatched backbone or tokenizer: {field}")
    for stage in ("F", "G1", "G2"):
        status = read(e9 / stage / "completion.json")
        require(status["status"] == "passed" and status["independent_CPU_audits_passed"] and
                status["parameter_sha256"] == weights and status["input_sha256"] == inputs["input_sha256"]
                and status["cases"] == len(bank.jobs(inputs, stage)),
                f"Missing {stage} audit")
    matched, blocked = 0, 0
    pairs, trace = [], []
    failures = defaultdict(list)
    for c in rollouts(inputs):
        key = c["condition_id"]
        base = p0 / "rollouts" / key
        result = read(base / "result.json")
        require(digest(base / "result.json") == checks[key]["result_sha256"] and
                digest(base / "noise_audit.json") == checks[key]["noise_sha256"] and
                digest(base / "physical_trace.npz") == checks[key]["physics_sha256"] and
                digest(base / "executed_actions.npy") == checks[key]["actions_sha256"] and
                result["original_task_success"] == checks[key]["p0_raw"] and
                result["steps"] == checks[key]["steps"], f"Changed P0 record {key}")
        instruction = inputs["instructions"][c["instruction_id"]]
        row = dict(condition_id=key, instruction_id=c["instruction_id"], task=c["task_id"],
                   init=c["initialization_index"], noise=c["noise_id"], category=instruction["category"],
                   p0_raw=int(result["original_task_success"]))
        if key == "c0027":
            trace += trajectory(key, "P0", base)
        for stage, arm, name in (("F", "RAW", "e9_raw"), ("G2", "TRIM_INTERFACE", "e9_trim")):
            marker, folder = actual_marker(e9, stage, arm, c)
            require(marker["identity"] == identity and marker["condition"] == c and marker["arm"] == arm,
                    f"Wrong E9 arm {key}")
            outcome = marker["outcome"]
            require(outcome["weights_unchanged"] and outcome["full_parameter_sha256"] == weights,
                    f"E9 parameters changed {key}")
            route = read(folder / "route.json")
            require(route["original"] == instruction["original"], "Instruction mismatch")
            row[name] = int(outcome["original_task_success"])
            if outcome["status"] == "completed_model_failure":
                require(arm == "TRIM_INTERFACE" and not row[name] and outcome["environment_instances"] == 0,
                        "Invalid blocked case")
                blocked += 1
                continue
            require(outcome["status"] == "completed" and route["status"] == "execute" and
                    outcome["initial_observation_sha256"] == result["initial_observation_sha256"],
                    f"Wrong start state {key}")
            if arm == "RAW":
                require(route["action_input"] == instruction["original"], "Changed raw input")
            else:
                require(route["mode"] == "trim_ascii_outer" and route["decision"] == "EXECUTE" and
                        route["action_input"] == route["raw_rewrite"].strip(" \t\r\n"), "Wrong E9 rewrite")
            attempt = folder / "attempt001"
            left = read(base / "noise_audit.json")
            right = read(attempt / "noise_audit.json")
            require(len(left) == (result["steps"] + 9) // 10 and
                    len(right) == (outcome["steps"] + 9) // 10, f"Truncated noise log {key}")
            matched += paired_noise(left, right)
            if name == "e9_trim" and not row[name]:
                fingerprint = (digest(attempt / "executed_actions.npy"), digest(attempt / "physical_trace.npz"))
                failures[fingerprint].append(dict(condition=key, actual_input=route["action_input"]))
            if key == "c0027":
                trace += trajectory(key, "E9_RAW" if name == "e9_raw" else "E9_FINAL", attempt)
        pairs.append(row)
    report = simulation_report(pairs, include_c6000=False)
    report.update(adapter_sha256=identity["adapter_sha256"], shared_noise_blocks=matched,
                  blocked_without_action=blocked, physical_failures=[
                      dict(actions_sha256=a, physics_sha256=p, members=members)
                      for (a, p), members in failures.items()])
    if bootstrap:
        report["intervals_pp"] = intervals(pairs)
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "fresh-paired.csv", pairs)
    write_rows(output / "fresh-c0027.csv", trace)
    save(output / "fresh-summary.json", report)
    print(report["groups"]["all"])


def main():
    p = ArgumentParser(description=__doc__)
    for flag in ("p0", "e9", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--bootstrap", action="store_true")
    a = p.parse_args()
    compare(a.p0, a.e9, a.output, a.bootstrap)


if __name__ == "__main__":
    main()
