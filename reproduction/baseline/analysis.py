"""Offline replay of P0 comparisons from released rows, without loading any model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from reproduction.simulation import bank
from reproduction.simulation.bank import digest, read, require
from .protocol import RESULTS, ROOT, historical_controls, indexed, label, make_text_cases, rows

PATHS = ("p0_raw", "e9_raw", "e9_trim")
CONTRASTS = (("weights", "p0_raw", "e9_raw"), ("routing", "e9_raw", "e9_trim"),
             ("overall", "p0_raw", "e9_trim"))
CSV_FILES = ("text", "paired", "noise", "flow", "failures", "trajectory")
EOS = 49279
BOOTSTRAP_SEED = 20261101
DRAWS = 10_000


def valid_hash(value):
    return re.fullmatch("[0-9a-f]{64}", value) is not None


def ids_hash(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def text_report(records, data):
    expected = indexed(make_text_cases(data), "id")
    actual = indexed(records, "case_id")
    require(set(expected) == set(actual), "Coverage of P0 language probes changed")
    report = defaultdict(Counter)
    reviewed = Counter()
    for uid, c in expected.items():
        r = actual[uid]
        require((r["language"], r["original"], r["target"], r["bank_id"]) ==
                (c["language"], c["original"], c["expected"], c["bank_id"] or ""),
                f"Wrong prompt or reference {uid}")
        ids = json.loads(r["p0_ids"])
        require(valid_hash(r["prompt_ids_sha256"]) and 0 < len(ids) <= c["budget"]
                and all(type(t) is int and 0 <= t < 49280 for t in ids), f"Bad token data {uid}")
        ended = ids[-1] == EOS
        require(EOS not in ids[:-1] and int(r["p0_completed"]) == ended and
                (ended or len(ids) == c["budget"]) and ended == r["p0_raw"].endswith("<end_of_utterance>"),
                f"Bad EOS or generation length {uid}")
        require(r["model"] == ("B15" if c["kind"] == "B" else "E9")
                and {r["p0_pass"], r["model_pass"]} <= {"0", "1"}, f"Bad comparator {uid}")
        metrics = []
        if c["kind"] == "decision":
            if c["development"]:
                metrics.append("development_84")
            if c["bank_id"]:
                metrics.extend(["bank_" + c["expected"], "bank_" + c["expected"] + "_" + c["language"]])
            prediction = label(r["p0_raw"].removesuffix("<end_of_utterance>"), ended)
            require((prediction == c["expected"]) == bool(int(r["p0_pass"])) and
                    (r["model_text"] == c["expected"]) == bool(int(r["model_pass"])),
                    f"Incorrect decision scoring {uid}")
            require(not ended and r["p0_status"] == "incomplete", "Unexpected historical decision")
        else:
            metrics.extend([c["kind"], c["kind"] + "_" + c["language"]])
            if c["kind"] == "B":
                why = "structured" if ended else "incomplete"
                if ended:
                    require(isinstance(json.loads(r["p0_raw"].removesuffix("<end_of_utterance>")), dict),
                            f"Expected a JSON object {uid}")
                require(r["p0_status"] == why and r["p0_pass"] == "0", f"Wrong B format {uid}")
                reviewed[why] += 1
            else:
                require(ended and r["p0_status"] == "reviewed", f"Missing English-target review {uid}")
        for key in metrics:
            report[key].update(n=1, p0_pass=int(r["p0_pass"]), tuned_pass=int(r["model_pass"]),
                               p0_incomplete=int(not ended))
    # Independent published B15/E9 counts are aggregated over the same development split.
    legacy = rows(ROOT / "results/language-audit.csv")
    for stage, epoch in (("B", "15"), ("E", "9")):
        selected = [r for r in legacy if r["stage"] == stage and r["epoch"] == epoch]
        for lang in ("zh", "en"):
            total = sum(int(r["semantic_accepted"] or 0) for r in selected if r["language"] == lang)
            require(total == report[stage + "_" + lang]["tuned_pass"], "Language audit mismatch")
    return dict(groups=dict(report), B_invalid_formats=reviewed, unique_calls=len(records),
                shared_refusals=36, negative_action_calls=0)


def flow_key(row):
    return tuple(int(row[k]) for k in ("index", "episode", "frame")) + (row["text_id"],)


def flow_report(records):
    old = {(r["step"], int(r["item_key"])): r for r in rows(ROOT / "results/action-flow.csv")}
    require(len(records) == len({flow_key(r) for r in records}) == 180, "Bad flow keys")
    by_observation = defaultdict(list)
    blocks = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records, 1):
        parts = r["text_id"].split("_")
        task = int(parts[-1][1:])
        group = "canonical" if parts[0] == "canonical" else parts[-2]
        by_observation[flow_key(r)[:3]].append((task, group))
        for model in ("P0", "B15", "C6000", "E9"):
            loss = float(r[model])
            require(isfinite(loss) and loss >= 0, "Invalid loss")
            blocks[model][task, group].append(loss)
        for step, stage in (("0", "B15"), ("6000", "C6000")):
            match = old[step, i]
            require((int(match["task_id"]), match["language_or_canonical"], float(match["flow_loss"]))
                    == (task, group, float(r[stage])), f"Published {stage} mismatch at {i}")
    require(len(by_observation) == 36, "Expected 36 observations")
    for values in by_observation.values():
        require(len({v[0] for v in values}) == 1 and Counter(v[1] for v in values) ==
                {"canonical": 1, "zh": 2, "en": 2}, "Mismatched flow observation")
    report = {}
    for model, groups in blocks.items():
        stats = {}
        for lang in ("canonical", "en", "zh"):
            vals = [groups[t, lang] for t in range(3)]
            require(all(len(v) == (12 if lang == "canonical" else 24) for v in vals), "Flow strata")
            stats[lang] = mean(mean(v) for v in vals)
        stats["macro"] = mean(stats.values())
        report[model] = stats
    return report


def noise_digest(blocks):
    return sha256("".join(blocks).encode("ascii")).hexdigest()


def verify_pairs(records, noise_records, data):
    """Rejoin all arms and reconstruct each ordered sequence of noise fingerprints."""
    ref = historical_controls(data)
    paired = indexed(records, "condition_id")
    require(set(paired) == set(ref), "Missing or extra paired condition")
    noise = {(int(r["seed"]), int(r["control_step"])): r["sha256"] for r in noise_records}
    expected_keys = {(base + init, i) for base in (2000, 12000)
                     for init in range(10, 15) for i in range(0, 280, 10)}
    require(len(noise_records) == 280 and set(noise) == expected_keys and all(map(valid_hash, noise.values())),
            "Invalid shared noise schedule")
    counts = Counter()
    texts = {}
    for key, r in paired.items():
        c, old = data["by_condition"][key], ref[key]
        original = data["instructions"][c["instruction_id"]]
        require((r["instruction_id"], int(r["task"]), int(r["init"]), int(r["noise"]),
                 r["category"], r["cluster"], r["initial_sha256"]) ==
                (c["instruction_id"], c["task_id"], c["initialization_index"], c["noise_id"],
                 original["category"], c["cluster_id"], old["initial_state_sha256"]), f"Pair drift {key}")
        require((r["e9_raw"], r["e9_trim"], r["e9_raw_marker"], r["e9_trim_marker"]) ==
                (old["raw_success"], old["trim_success"], old["raw_marker_sha256"], old["trim_marker_sha256"]),
                f"E9 record changed {key}")
        require(all(r[k] in ("0", "1") for k in (*PATHS, "c6000_same")), "Non-binary outcome")
        require(all(valid_hash(r[k]) for k in ("p0_actions_sha256", "p0_trace_sha256", "p0_result_sha256")),
                "Missing P0 hashes")
        text = r["e9_trim_text"]
        require(text and text == text.strip(" \t\r\n") == texts.setdefault(r["instruction_id"], text),
                "Unexpected E9 trim input")
        require(0 < int(r["raw_tokens"]) <= 48, "Unexpected action truncation")
        seed = (2000, 12000)[c["noise_id"]] + c["initialization_index"]
        lengths = []
        for arm in ("p0", "e9_raw", "e9_trim"):
            steps = int(r[arm + "_steps"])
            require(0 < steps <= 280, "Bad rollout horizon")
            sequence = [noise[seed, j] for j in range(0, steps, 10)]
            require(noise_digest(sequence) == r[arm + "_noises"], f"Noise drift {key} {arm}")
            lengths.append(len(sequence))
        counts.update(control_steps=int(r["p0_steps"]), predictions=lengths[0],
                      shared_noise_blocks=sum(min(lengths[0], v) for v in lengths[1:]))
    return dict(counts, max_raw_tokens=max(int(r["raw_tokens"]) for r in records),
                instructions=len(texts), unique_trim_texts=len(set(texts.values())),
                task_init_clusters=len({r["cluster"] for r in records}))


def tally(records, paths=PATHS):
    return dict(n=len(records), **{k: sum(int(r[k]) for r in records) for k in paths})


def stratified_interval(records, left, right):
    """Draw five initial states within each task; never resample language rows independently."""
    import numpy as np
    delta = np.zeros((3, 5))
    sizes = np.zeros_like(delta)
    for r in records:
        key = int(r["task"]), int(r["init"]) - 10
        delta[key] += int(r[right]) - int(r[left])
        sizes[key] += 1
    require(sizes.min() > 0 and sizes.min() == sizes.max(), "Expected balanced 3 x 5 task/init cells")
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 5, size=(DRAWS, 3, 5))
    effects = delta[np.arange(3)[None, :, None], sample].sum(axis=(1, 2)) * 100 / len(records)
    return [round(float(v), 8) for v in np.quantile(effects, [.025, .975])]


def group_rows(records):
    groups = {"all": records, "official": [r for r in records if r["category"] == "official"]}
    for lang in ("en", "zh"):
        groups[lang] = [r for r in records if r["category"].endswith("_" + lang)]
        for visibility in ("seen", "unseen"):
            tag = visibility + "_" + lang
            groups[tag] = [r for r in records if r["category"] == tag]
    return groups


def paired_effect(records, a, b):
    changes = Counter(int(r[b]) - int(r[a]) for r in records)
    require(set(changes) <= {-1, 0, 1}, "Unexpected difference")
    net = changes[1] - changes[-1]
    return dict(gains=changes[1], losses=changes[-1], net=net, delta_pp=round(net * 100 / len(records), 8))


def simulation_report(pairs, include_c6000=True):
    """The fresh runner compares three routes. C6000 is an additional historical control."""
    paths = (*PATHS, "c6000_same") if include_c6000 else PATHS
    groups = {}
    for name, subset in group_rows(pairs).items():
        groups[name] = dict(tally(subset, paths), effects={key: paired_effect(subset, a, b)
                                                           for key, a, b in CONTRASTS})
    tasks = {}
    for t in range(3):
        subset = [r for r in pairs if int(r["task"]) == t]
        tasks[str(t)] = dict(tally(subset, paths), overall=paired_effect(subset, "p0_raw", "e9_trim"))
    by_id = defaultdict(list)
    for row in pairs:
        by_id[row["instruction_id"]].append(row)
    require(len(by_id) == 39 and all(len(v) == 10 for v in by_id.values()), "Incomplete instruction grid")
    return dict(groups=groups, tasks=tasks, instructions={k: tally(v, paths) for k, v in sorted(by_id.items())})


def intervals(pairs):
    return {name: {key: stratified_interval(subset, a, b) for key, a, b in CONTRASTS}
            for name, subset in group_rows(pairs).items()}


def diagnose(pairs, failures, trace, data):
    failed = indexed(failures, "condition")
    expected = {r["condition_id"]: r for r in pairs if int(r["e9_trim"]) == 0}
    require(set(failed) == set(expected), "Incomplete failure list")
    groups = defaultdict(list)
    for k, r in failed.items():
        c, pair = data["by_condition"][k], expected[k]
        require((r["source"], r["original"], r["actual_input"], r["initial_sha256"], r["p0_success"],
                 r["e9_raw_success"], r["control_steps"], int(r["seed"])) ==
                (c["source_key"], data["instructions"][c["instruction_id"]]["original"], pair["e9_trim_text"],
                 pair["initial_sha256"], pair["p0_raw"], pair["e9_raw"], pair["e9_trim_steps"],
                 (2000, 12000)[c["noise_id"]] + c["initialization_index"]), f"Failure mismatch {k}")
        require(valid_hash(r["executed_sha256"]) and valid_hash(r["physical_sha256"]), "Bad trajectory hash")
        groups[r["executed_sha256"], r["physical_sha256"]].append(k)
    largest = max(groups.values(), key=len)
    require(len({failed[k]["original"] for k in largest}) == len(largest)
            and len({(failed[k]["actual_input"], failed[k]["seed"], failed[k]["initial_sha256"]) for k in largest})
            == 1, "Inconsistent trajectory group")
    by_arm = {}
    for name, field in (("P0", "p0_steps"), ("E9_RAW", "e9_raw_steps"), ("E9_FINAL", "e9_trim_steps")):
        steps = [r for r in trace if r["model"] == name]
        require(len(steps) == 1 + int(expected["c0027"][field]), f"Incomplete c0027 trace {name}")
        for i, r in enumerate(steps):
            require(r["condition"] == "c0027" and int(r["step"]) == i and float(r["t_seconds"]) == i / 20
                    and all(isfinite(float(r[k])) for k in ("target_z_cm", "eef_z_cm", "distance_cm")),
                    "Invalid control time or height")
        by_arm[name] = steps
    require(len(trace) == sum(map(len, by_arm.values())), "Unknown trace")
    final = by_arm["E9_FINAL"]
    return dict(failures=len(failed), distinct_action_sequences=len({k[0] for k in groups}),
                identical_action_and_physics=sorted(largest),
                p0_wins_in_group=sum(int(failed[k]["p0_success"]) for k in largest),
                c0027_drop_cm=round(float(final[76]["target_z_cm"]) - float(final[80]["target_z_cm"]), 6),
                end_effector_cm=[round(float(final[i]["eef_z_cm"]), 6) for i in (76, 80)])


def report(folder=RESULTS):
    data = bank.load_bank()
    tables = {f: rows(folder / (f + ".csv")) for f in CSV_FILES}
    pairs = tables["paired"]
    return dict(audit=verify_pairs(pairs, tables["noise"], data),
                language=text_report(tables["text"], data), flow=flow_report(tables["flow"]),
                simulation=simulation_report(pairs),
                failure=diagnose(pairs, tables["failures"], tables["trajectory"], data))


def check_validation(manifest, summary):
    """Verify archived receipts and bounded rerun evidence without treating them as a new benchmark."""
    data = bank.load_bank()
    receipt = read(RESULTS / "validation.json")
    history = manifest["historical_cpu_audit"]
    require(history["status"] == "passed" and history["checked"] == history["distinct"] ==
            history["attempts"] == 390 and history["steps"] == summary["audit"]["control_steps"]
            and history["prediction_calls"] == summary["audit"]["predictions"]
            and sum(history["goals"].values()) == summary["simulation"]["groups"]["all"]["p0_raw"],
            "Historical CPU totals differ")
    require(receipt["inputs_sha256"] == manifest["bank_sha256"] == data["input_sha256"] and
            manifest["upstream"] == data["settings"]["upstream"] and
            manifest["e9_sha256"] == data["settings"]["reference_adapter_sha256"] and
            receipt["parameter_hash"] == manifest["p0_parameter_sha256"] and
            receipt["adapters"] == receipt["optimizer_updates"] == 0, "Baseline identity changed")
    require(manifest["bootstrap"]["seed"] == BOOTSTRAP_SEED and manifest["bootstrap"]["draws"] == DRAWS,
            "Bootstrap settings changed")
    checks = {}
    for mode in ("text", "flow", "simulate"):
        run = receipt["runs"][mode]
        check, done = run["independent_cpu_audit"], run["completion"]
        require(check["mode"] == done["mode"] == mode and check["status"] == "audited" and
                check["protocol_sha256"] == done["protocol_sha256"] and
                done["parameters_after"] == receipt["parameter_hash"], "Invalid validation receipt")
        checks[mode] = check
    require(checks["text"]["identical_token_streams"] == {"decision": 123, "B": 48, "E": 48} and
            not checks["text"]["changed_rewrites_for_review"] and checks["flow"]["exact_matches"] == 180
            and abs(checks["flow"]["macro"] - summary["flow"]["P0"]["macro"]) < 1e-12,
            "Text or flow validation totals differ")
    for key in ("B_en", "B_zh", "E_en", "E_zh"):
        scores = summary["language"]["groups"][key]
        require(checks["text"]["rewrites"][key] == dict(total=scores["n"],
                passed_unchanged=scores["p0_pass"], needs_review=0), "Rewrite validation differs")
    for key in ("en", "zh", "canonical"):
        require(abs(checks["flow"]["by_input"][key] - summary["flow"]["P0"][key]) < 1e-12,
                "Per-input loss differs")
    sim = checks["simulate"]
    flight = receipt["runs"]["simulate"]["preflight"]
    require(flight["actions"] == 20 and flight["native_actions_sha256"] == flight["explicit_actions_sha256"]
            and sim["smoke"] and [r["condition_id"] for r in sim["checked"]] == ["c0000", "c0300"],
            "Wrong smoke evidence")
    paired = indexed(rows(RESULTS / "paired.csv"), "condition_id")
    for row in sim["checked"]:
        archived = paired[row["condition_id"]]
        require(row["steps"] == int(archived["p0_steps"]) and row["p0_raw"] == int(archived["p0_raw"])
                and row["actions_sha256"] == archived["p0_actions_sha256"]
                and row["physics_sha256"] == archived["p0_trace_sha256"]
                and row["result_sha256"] == archived["p0_result_sha256"], "Smoke files differ")


def verify(bootstrap=False):
    manifest = read(RESULTS / "manifest.json")
    expected = {n + ".csv" for n in CSV_FILES} | {"summary.json", "intervals.json", "validation.json"}
    require(set(manifest["files"]) == expected, "P0 file set changed")
    for file, value in manifest["files"].items():
        require(digest(RESULTS / file) == value, f"Baseline evidence changed: {file}")
    value = report()
    check_validation(manifest, value)
    require(value == read(RESULTS / "summary.json"), "P0 summary is stale")
    totals = value["simulation"]["groups"]["all"]
    require((totals["n"], *(totals[k] for k in PATHS), totals["c6000_same"]) ==
            (390, 111, 273, 376, 332), "Historical baseline counts changed")
    require(value["audit"]["shared_noise_blocks"] == 12778, "Noise scope changed")
    if bootstrap:
        require(intervals(rows(RESULTS / "paired.csv")) == read(RESULTS / "intervals.json"),
                "P0 paired intervals changed")
    print("Official P0 vs E9 | correct refusals 0/36 -> 36/36 | positive labels 0/39 -> 39/39 | "
          "Chinese to English 3/24 -> 21/24 | English 23/24 -> 21/24")
    print("P0 | 123 unique decisions, 48 B + 48 E, 180 flow items, P0 direct / E9 direct / E9 full "
          "111/273/376 of 390, "
          "12,778 shared noise blocks" + (", 24 paired intervals" if bootstrap else ""))


def export_json(path, value):
    """Use LF on all platforms so regenerated evidence has the same bytes."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--output", type=Path, help="Recompute derived JSON into a NEW folder")
    args = parser.parse_args()
    if args.output:
        result = report()
        args.output.mkdir(parents=True, exist_ok=False)
        export_json(args.output / "summary.json", result)
        if args.bootstrap:
            export_json(args.output / "intervals.json", intervals(rows(RESULTS / "paired.csv")))
    else:
        verify(args.bootstrap)


if __name__ == "__main__":
    main()
