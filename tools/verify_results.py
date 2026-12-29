"""Verify portfolio result exports, without loading any model or simulator."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
ARM_NAMES = {"BASE", "ORIGINAL_SFT", "ORIGINAL_DPO", "REPAIR_SFT", "REPAIR_DPO"}
SEEDS = (20261123, 20261124, 20261125)


def require(condition, description):
    """Raise a precise verification error even if Python uses -O."""
    if not condition:
        raise ValueError(description)


def read_json(filename):
    return json.loads((RESULTS / filename).read_text(encoding="utf-8-sig"))


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def binary(value):
    require(value in {"0", "1"}, f"Invalid binary flag: {value!r}")
    return int(value)


def valid_digest(value):
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def verify_csv_digest(filename, expected):
    digest = sha256((RESULTS / filename).read_bytes()).hexdigest()
    require(digest == expected, f"CSV bytes differ from the documented export: {filename}")


def verify_release_inventory():
    """Check the release against an explicit core-file inventory."""
    files = read_json("release-files.json")["files_by_purpose"]
    listed = [name for purpose in files.values() for name in purpose]
    require(len(listed) == len(set(listed)), "Duplicate entry in the release inventory")
    actual = set()
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if set(relative.parts) & {".git", "__pycache__", ".pytest_cache"}:
            continue
        require(not path.is_symlink(), f"Unexpected link in release: {relative}")
        if path.is_file():
            actual.add(relative.as_posix())
    expected = set(listed)
    require(actual == expected,
            f"Release inventory differs. Unexpected: {sorted(actual - expected)}. Missing: {sorted(expected - actual)}")
    print(f"Release inventory: {len(actual)} core files")


def verify_excerpts():
    """Re-hash the shipped source, ensuring paths resolve within the package."""
    copies = read_json("source-excerpts.json")["copies"]
    require(len(copies) == 3, "Expected three source excerpts")
    paths = set()
    for item in copies:
        path = (ROOT / item["path"]).resolve()
        require(path.is_relative_to(ROOT / "examples"), "Unexpected source path")
        require(path not in paths, f"Duplicate source excerpt: {path.name}")
        paths.add(path)
        require(sha256(path.read_bytes()).hexdigest() == item["sha256"],
                f"Source bytes differ: {item['path']}")
    print("Source excerpts: 3 SHA-256 matches")


def verify_stage_claims(filename):
    """Check that each summary claim points to existing provenance declarations."""
    stage = read_json(filename)
    sources = {entry["id"]: entry for entry in stage["source_artifacts"]}
    require(len(sources) == len(stage["source_artifacts"]), f"{filename}: duplicate source ID")
    for source in sources.values():
        require(valid_digest(source["sha256"]), f"{filename}: bad source digest")
        path = source["file"]
        require(not path.startswith(("/", "\\")) and ":" not in path,
                f"{filename}: source should use a portable identifier")
    claims = stage["claims"]
    require(claims and len({claim["id"] for claim in claims}) == len(claims),
            f"{filename}: duplicate or missing claims")
    for claim in claims:
        require(claim["source_ids"] and set(claim["source_ids"]) <= sources.keys(),
                f"{filename}: unbound provenance for {claim['id']}")
    print(f"{filename}: {len(claims)} claims with source references")
    return stage


def verify_language_sft():
    """Check the portable summary covers both endpoints of the résumé comparison."""
    summary = verify_stage_claims("language-sft.json")
    metrics = summary["metrics"]
    selections, counts = replay_language_selection()
    expected = {"decision_correct": 84, "decision_denominator": 84,
                "baseline_zh_rewrite_correct": 0, "selected_zh_rewrite_correct": 21,
                "zh_rewrite_denominator": 24, "selected_en_rewrite_correct": 21,
                "en_rewrite_denominator": 24, "selected_pipeline_rewrite_correct": 42,
                "rewrite_denominator": 48, "selected_epoch": 9}
    require(all(metrics[field] == value for field, value in expected.items()),
            "Language SFT summary differs from documented endpoints")
    baseline = counts["E", 0]
    selected = counts["E", selections["E"]]
    require(baseline["decision_correct"] == selected["decision_correct"] == metrics["decision_correct"] and
            baseline["zh_strict"] == metrics["baseline_zh_rewrite_correct"] and
            selected["zh_strict"] == metrics["selected_zh_rewrite_correct"] and
            selected["en_strict"] == metrics["selected_en_rewrite_correct"] and
            selected["pipeline_strict"] == metrics["selected_pipeline_rewrite_correct"],
            "Language headline differs from the paired review records")
    print("Language | A10, B15, E9 selected by replay | decisions 84/84 | C6000 -> E9 Chinese rewrite 0/24 -> 21/24")
    return {node["stage"]: node for node in summary["lineage"]}


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8)


def verify_language_history(history, bundle):
    """Recompute per-epoch losses and the frozen early-stopping state."""
    a_tokens = bundle["A_answer_token_counts"]
    require(len(a_tokens) == 84 and all(count > 0 for count in a_tokens), "Bad A answer token counts")
    losses = {}
    for stage, entries in history.items():
        previous_best = math.inf
        best_epoch = -1
        anchor = math.inf
        bad_epochs = 0
        stop_epoch = {"A": 14, "B": 15, "E": 12}[stage]
        require([entry["epoch"] for entry in entries] == list(range(stop_epoch + 1)),
                f"Incomplete {stage} loss history")
        for entry in entries:
            epoch = entry["epoch"]
            case_ce = entry["decision_case_ce"]
            require(len(case_ce) == 84 and all(math.isfinite(value) and value >= 0 for value in case_ce),
                    f"{stage} epoch {epoch}: invalid CE cells")
            judgment_ce = mean(case_ce)
            require(close(judgment_ce, entry["decision_mean_ce"]),
                    f"{stage} epoch {epoch}: bad decision CE aggregate")
            if stage == "A":
                token_ce = sum(value * count for value, count in zip(case_ce, a_tokens)) / sum(a_tokens)
                require(close(token_ce, entry["token_weighted_ce"]), f"A epoch {epoch}: bad weighted CE")
                loss = judgment_ce
            else:
                case_ce = entry["rewrite_case_ce"]
                require(len(case_ce) == 48 and all(math.isfinite(value) and value >= 0 for value in case_ce),
                        f"{stage} epoch {epoch}: invalid rewrite CE cells")
                rewrite_ce = mean(case_ce)
                loss = mean((judgment_ce, rewrite_ce))
                require(close(rewrite_ce, entry["rewrite_mean_ce"]) and close(loss, entry["mean_ce"]),
                        f"{stage} epoch {epoch}: bad rewrite or combined CE")
            losses[stage, epoch] = loss
            if loss < previous_best:
                previous_best, best_epoch = loss, epoch
            if loss < anchor - 0.001:
                anchor, bad_epochs = loss, 0
            else:
                bad_epochs += 1
            stop = entry["early_stop"]
            expected_rule = (5, 3, 0.001) if stage == "E" else (10, 5, 0.001)
            require((stop["min_epoch"], stop["patience"], stop["min_delta"]) == expected_rule and
                    close(stop["best_loss"], previous_best) and close(stop["anchor_loss"], anchor) and
                    (stop["best_epoch"], stop["bad_epochs"]) == (best_epoch, bad_epochs),
                    f"{stage} epoch {epoch}: early stop state differs")
            require((epoch >= stop["min_epoch"] and bad_epochs >= stop["patience"]) == (epoch == stop_epoch),
                    f"{stage} epoch {epoch}: selected stopping epoch differs")
    return losses


def replay_language_selection():
    """Replay actual generated decisions, reviewed rewrite labels, and A/B/E selection."""
    source = read_json("language-selection.json")
    verify_csv_digest("language-audit.csv", source["csv_sha256"])
    rows = read_csv("language-audit.csv")
    order = source["source_key_order"]
    rewrite_keys = set(source["rewrite_source_keys"])
    require(len(set(order)) == len(order) == 84 and len(rewrite_keys) == 48 and
            rewrite_keys <= set(order), "Wrong language source keys")
    provenance = {item["id"]: item["sha256"] for item in source["source_artifacts"]}
    require(len(provenance) == len(source["source_artifacts"]) and
            all(valid_digest(digest) for digest in provenance.values()),
            "Bad language audit provenance")
    aliases = source["aliases"]
    require(len(aliases) == 1 and (aliases[0]["stage"], aliases[0]["epoch"]) == ("E", 0) and
            aliases[0]["new_model_calls_for_alias"] == 0 and
            provenance[aliases[0]["original_records_source_id"]] ==
            provenance[aliases[0]["reused_as_source_id"]],
            "The C6000 prompt probe must reuse the exact E0 record once")
    groups = defaultdict(list)
    for row in rows:
        groups[row["stage"], int(row["epoch"])].append(row)
    nodes = {(entry["stage"], entry["epoch"]): entry for entry in source["node_records"]}
    expected_nodes = {("A", 10), *(("B", e) for e in (0, 5, 10, 15)),
                      *(("E", e) for e in (0, 5, 9, 10, 12))}
    require(len(rows) == 840 and groups.keys() == nodes.keys() == expected_nodes,
            "Missing or duplicated language audit node")
    counts = {}
    metadata = {}
    for (stage, epoch), data in groups.items():
        require(len(data) == 84 and {row["source_key"] for row in data} == set(order),
                f"{stage}{epoch}: unpaired source keys")
        decision_correct = decision_format = positives = 0
        strict = Counter()
        for row in data:
            key = row["source_key"]
            decision = row["decision"]
            expected = row["expected_decision"]
            language = row["language"]
            require((expected, language) == metadata.setdefault(key, (expected, language)) and
                    language in {"en", "zh"} and expected == ("EXECUTE" if key in rewrite_keys else "REFUSE"),
                    f"{stage}{epoch}: source metadata differs for {key}")
            require(decision in {"EXECUTE", "REFUSE", "INVALID"}, f"{stage}{epoch}: invalid decision enum")
            valid = binary(row["format_valid"])
            complete = binary(row["decision_complete"])
            require(valid == (decision != "INVALID") and (complete or not valid),
                    f"{stage}{epoch}: invalid decision credited at {key}")
            decision_correct += decision == expected
            decision_format += valid
            has_rewrite = binary(row["has_rewrite"])
            require(has_rewrite == (stage != "A" and key in rewrite_keys),
                    f"{stage}{epoch}: wrong rewrite case set")
            if has_rewrite:
                positives += 1
                actual_route = binary(row["rewrite_in_pipeline"])
                rewrite_complete = binary(row["rewrite_complete"])
                accepted = binary(row["semantic_accepted"])
                require(actual_route == (decision == "EXECUTE") and (rewrite_complete or not accepted),
                        f"{stage}{epoch}: invalid rewrite credit at {key}")
                strict[language] += actual_route and rewrite_complete and accepted
            else:
                require(not any(row[field] for field in ("rewrite_in_pipeline", "rewrite_complete", "semantic_accepted")),
                        f"{stage}{epoch}: missing rewrite with a label at {key}")
        actual = {"decision_correct": decision_correct, "decision_format": decision_format,
                  "en_strict": strict["en"] if positives else None,
                  "zh_strict": strict["zh"] if positives else None,
                  "pipeline_strict": sum(strict.values()) if positives else None}
        require(actual == nodes[stage, epoch]["counts"] and positives == nodes[stage, epoch]["positive_rewrites"],
                f"{stage}{epoch}: audit metrics differ")
        counts[stage, epoch] = actual

    history = source["histories"]
    require(set(history) == {"A", "B", "E"}, "Wrong historical stages")
    losses = verify_language_history(history, source)
    selected = {"A": min(history["A"], key=lambda row: (losses["A", row["epoch"]], row["epoch"]))["epoch"]}
    for stage in ("B", "E"):
        candidates = []
        by_epoch = {entry["epoch"]: entry for entry in history[stage]}
        candidate_epochs = [entry["epoch"] for entry in source["candidates"][stage]]
        require(len(candidate_epochs) == len(set(candidate_epochs)) and
                set(candidate_epochs) == {epoch for branch, epoch in expected_nodes if branch == stage},
                f"Wrong candidate bank for {stage}")
        for candidate in source["candidates"][stage]:
            epoch = candidate["epoch"]
            actual = counts[stage, epoch]
            require(all(candidate[key] == value for key, value in actual.items()),
                    f"{stage}{epoch}: candidate differs from audit rows")
            require(close(candidate["rewrite_ce"], by_epoch[epoch]["rewrite_mean_ce"]) and
                    close(candidate["decision_ce"], by_epoch[epoch]["decision_mean_ce"]),
                    f"{stage}{epoch}: candidate CE is not tied to the replayed history")
            eligible = actual["decision_correct"] == actual["decision_format"] == 84
            if stage == "E":
                ratio = candidate["canonical_macro"] / candidate["parent_canonical_macro"]
                guard = ratio <= 1.05 and max(candidate["per_task_ratios"].values()) <= 1.10
                require(close(ratio, candidate["canonical_flow_ratio"]) and guard == candidate["action_guard"],
                        f"E{epoch}: action guard differs")
                eligible = (eligible and guard and actual["en_strict"] >= 21 and
                            actual["zh_strict"] > 0 and actual["pipeline_strict"] > 21)
            require(eligible == candidate["eligible"], f"{stage}{epoch}: eligibility differs")
            if eligible:
                candidates.append(candidate)
        selected[stage] = min(candidates, key=lambda row: (-row["pipeline_strict"], row["rewrite_ce"],
                                                           row["epoch"]))["epoch"]
    require(selected == source["expected_selection"] == {"A": 10, "B": 15, "E": 9},
            "Language checkpoint selection differs")
    return selected, counts


def verify_flow_losses():
    """Recompute the nine task/prompt group means at each of five saved nodes."""
    summary = verify_stage_claims("action-training.json")
    metrics = summary["metrics"]
    expected = {"train_episodes": 112, "train_observations": 16035, "action_mappings": 27,
                "updates": 6000, "exposures": 48000, "independent_flow_cells": 900}
    require(all(metrics[field] == value for field, value in expected.items()),
            "Action training summary differs from documented settings")
    manifest = next(entry for entry in summary["derived_artifacts"]
                    if entry["id"] == "action_flow_loss_export")
    verify_csv_digest("action-flow.csv", manifest["sha256"])
    rows = read_csv("action-flow.csv")
    require(len(rows) == len({(row["step"], row["item_key"]) for row in rows}) == 900,
            "Expected 900 distinct action evaluation rows")
    groups = defaultdict(lambda: defaultdict(list))
    items = defaultdict(set)
    shared = {}
    for row in rows:
        step = int(row["step"])
        ident = int(row["item_key"])
        group = (row["task_id"], row["language_or_canonical"])
        require(group == shared.setdefault(ident, group),
                f"Unpaired action item group: {ident}")
        items[step].add(ident)
        loss = float(row["flow_loss"])
        require(math.isfinite(loss) and loss >= 0, f"Invalid Flow loss at step {step}, item {ident}")
        groups[step][group].append(loss)
    require(set(groups) == {0, 1000, 3000, 4000, 6000} and
            all(keys == set(range(1, 181)) for keys in items.values()),
            "Expected five checkpoints with the same 180 action items")
    require(all(len(by_group) == 9 for by_group in groups.values()),
            "Expected three task × three prompt groups per checkpoint")
    macro = {step: mean(mean(values) for values in by_group.values())
             for step, by_group in groups.items()}
    for checkpoint in summary["evaluation"]["checkpoints"]:
        step = checkpoint["step"]
        require(math.isclose(macro[step], checkpoint["macro_flow_loss"], rel_tol=0, abs_tol=1e-8),
                f"Action Flow macro mismatch at step {step}")
        for (task, prompt_group), values in groups[step].items():
            stratum = f"task{task}_{prompt_group}"
            require(math.isclose(mean(values), checkpoint["stratum_means"][stratum],
                                 rel_tol=0, abs_tol=1e-8),
                    f"Action Flow stratum mismatch at step {step}, {stratum}")
    require(math.isclose(macro[0], metrics["flow_before"], rel_tol=0, abs_tol=1e-8) and
            math.isclose(macro[6000], metrics["flow_after"], rel_tol=0, abs_tol=1e-8),
            "Action Flow macro means differ from the summary")
    reduction = 1 - macro[6000] / macro[0]
    require(math.isclose(reduction, metrics["flow_relative_reduction"], rel_tol=0, abs_tol=1e-8),
            "Action Flow reduction differs from the summary")
    print(f"B15 -> C6000 Flow | {macro[0]:.6f} -> {macro[6000]:.6f} (-{reduction:.1%}) | 900 paired losses")
    return summary["lineage"]


def verify_closed_loop():
    """Recover the paired success counts and balance from 390 exported rows."""
    summary = read_json("closed-loop.json")
    verify_csv_digest("closed-loop.csv", summary["csv"]["sha256"])
    rows = read_csv("closed-loop.csv")
    require(len(rows) == len({row["condition_id"] for row in rows}) == 390,
            "Expected 390 unique paired conditions")
    tuples = {(row["instruction_id"], row["task_id"], row["init_index"], row["noise_id"])
              for row in rows}
    require(len(tuples) == len(rows), "Duplicate task/instruction/state/noise condition")
    per_instruction = Counter(row["instruction_id"] for row in rows)
    require(len(per_instruction) == 39 and set(per_instruction.values()) == {10},
            "Expected 39 instructions at ten conditions each")
    cluster_for = {(row["task_id"], row["init_index"], row["cluster_id"]) for row in rows}
    require(len(cluster_for) == len({row["cluster_id"] for row in rows}) == 15,
            "Expected 15 task/initial-state clusters")

    expected = {"raw_success": 273, "gold_en_success": 373,
                "pipeline_success": 355, "trim_success": 376}
    for field, count in expected.items():
        observed = sum(binary(row[field]) for row in rows)
        require(observed == summary["metrics"][field]["count"] == count,
                f"Paired success-count mismatch: {field}")
        require(summary["metrics"][field]["total"] == len(rows),
                f"Paired denominator mismatch: {field}")
    for row in rows:
        for column in ("initial_state_sha256", "raw_marker_sha256", "gold_en_marker_sha256",
                       "pipeline_marker_sha256", "trim_marker_sha256"):
            require(valid_digest(row[column]), f"Invalid marker digest: {row['condition_id']}")
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    require({category: len(cases) for category, cases in categories.items()} ==
            summary["bank"]["category_counts"], "Closed-loop category denominators differ")
    for item in summary["categories"]:
        cases = categories[item["category"]]
        require(len(cases) == item["conditions"] and
                all(sum(binary(row[field]) for row in cases) == item[field] for field in expected),
                f"Category summary differs: {item['category']}")
    for old_field, comparison in (("pipeline_success", "trim_vs_pipeline"),
                                  ("gold_en_success", "trim_vs_gold_en"),
                                  ("raw_success", "trim_vs_raw")):
        changes = Counter(binary(row["trim_success"]) - binary(row[old_field]) for row in rows)
        reported = summary["comparisons"][comparison]
        require((changes[1], changes[-1]) == (reported["improved"], reported["regressed"]),
                f"Paired change mismatch: {comparison}")
        rate = (changes[1] - changes[-1]) * 100 / len(rows)
        require(math.isclose(rate, reported["difference_pp"], rel_tol=0, abs_tol=1e-8),
                f"Paired change rate mismatch: {comparison}")
    main = summary["comparisons"]["trim_vs_pipeline"]
    require((main["improved"], main["regressed"]) == (23, 2),
            "Expected 23 recovered and 2 regressed conditions")
    reuse = Counter(row["trim_execution_source"] for row in rows)
    require(sorted(reuse.values()) == [8, 382], "Expected 382 new and 8 reused TRIM conditions")
    starts = defaultdict(set)
    for row in rows:
        starts[row["task_id"], row["init_index"], row["noise_id"]].add(row["initial_state_sha256"])
    require(len(starts) == 30 and all(len(hashes) == 1 for hashes in starts.values()),
            "Shared initial-state hashes differ within a task/init/noise group")
    semantic = summary["semantic_annotation"]
    accepted = [row for row in rows if binary(row["trim_core_intent_preserved"])]
    require((len(accepted), sum(binary(row["trim_success"]) for row in accepted),
             len({row["instruction_id"] for row in accepted})) ==
            (semantic["trim_core_intent_preserved"], semantic["trim_core_and_goal"],
             semantic["unique_instructions_core_preserved"]),
            "Core semantic/goal verification differs from the published summary")
    negative = summary["execution_accounting"]["negative_frontend_regression"]
    outcomes = negative["outcomes"]
    require(valid_digest(negative["archived_source_sha256"]) and
            [row["source_key"] for row in outcomes] == list(range(1, 37)) and
            len(outcomes) == negative["records"] and
            sum(row["expected"] == row["decision"] == "REFUSE" and row["decision_complete"] is True
                for row in outcomes) == negative["correct_refusals"] == 36 and
            all(row["action_calls"] == 0 and row["reused"] is True for row in outcomes),
            "Archived text-only refusal results differ from the published summary")
    print("E9 closed loop | RAW 273, GOLD_EN 373, PIPE 355, TRIM 376 / 390 (+23/-2)")
    return rows, summary


def verify_interface(closed_rows, closed_summary):
    """Tie the eight paired diagnoses and 35 trajectory records to the 390 bank."""
    summary = read_json("interface-audit.json")
    verify_csv_digest("interface-audit.csv", summary["csv"]["sha256"])
    pairs = read_csv("interface-audit.csv")
    by_id = {row["condition_id"]: row for row in closed_rows}
    expected_reuse = {row["condition_id"] for row in closed_rows
                      if row["trim_execution_source"] == "paired_diagnostic_reuse"}
    require(len(pairs) == 8 and {row["condition_id"] for row in pairs} == expected_reuse,
            "Interface cases differ from the eight cases reused in the full bank")
    require(summary["adapter_sha256"] == closed_summary["checkpoint"]["adapter_sha256"],
            "Interface diagnosis used a different checkpoint")
    hash_matches = Counter()
    pairing = {
        "identical_generated_text_pairs": ("original_generated_text_sha256", "trim_generated_text_sha256"),
    }
    for left, right in (("original", "historical_pipeline"), ("trim", "gold_en")):
        for label, field in (("token", "action_token"), ("full_action", "executed_actions"),
                             ("full_prediction_chunk", "predicted_chunks")):
            pairing[f"{left}_vs_{right}_{label}_hash_matches"] = (
                f"{left}_{field}_sha256", f"{right}_{field}_sha256")
    for pair in pairs:
        full = by_id[pair["condition_id"]]
        for key in ("instruction_id", "task_id", "init_index", "noise_id", "cluster_id",
                    "initial_state_sha256", "gold_en_marker_sha256", "trim_marker_sha256"):
            require(pair[key] == full[key], f"Interface case identity differs: {pair['condition_id']}, {key}")
        require(pair["historical_pipeline_marker_sha256"] == full["pipeline_marker_sha256"] and
                pair["historical_pipeline_success"] == full["pipeline_success"] and
                pair["gold_en_success"] == full["gold_en_success"] and pair["trim_success"] == full["trim_success"],
                f"Interface case routes differ: {pair['condition_id']}")
        require(all(valid_digest(value) for key, value in pair.items() if key.endswith("_sha256")),
                f"Invalid interface case digest: {pair['condition_id']}")
        for key, (left, right) in pairing.items():
            hash_matches[key] += pair[left] == pair[right]
    before = [binary(pair["original_success"]) for pair in pairs]
    after = [binary(pair["trim_success"]) for pair in pairs]
    diagnostic = summary["diagnostic"]
    actual = {"conditions": len(pairs), "original_success": sum(before), "trim_success": sum(after),
              "improved": sum(x > y for x, y in zip(after, before)),
              "regressed": sum(x < y for x, y in zip(after, before)), **hash_matches}
    require(all(diagnostic[key] == value for key, value in actual.items()),
            "Interface diagnostic outcome or hash-match counts differ")

    grouping = summary["failure_grouping"]
    failures = grouping["records"]
    expected_failed_ids = {row["condition_id"] for row in closed_rows if row["pipeline_success"] == "0"}
    require(len(failures) == len(expected_failed_ids) == 35 and
            {row["condition_id"] for row in failures} == expected_failed_ids, "Wrong interface failure set")
    group_hashes = {}
    for failure in failures:
        full = by_id[failure["condition_id"]]
        require(all(str(failure[key]) == full[key] for key in
                    ("instruction_id", "task_id", "init_index", "noise_id", "pipeline_marker_sha256")),
                f"Failure identity differs: {failure['condition_id']}")
        digest = failure["executed_actions_sha256"]
        require(valid_digest(digest) and group_hashes.setdefault(failure["group_id"], digest) == digest,
                "Wrong failure trajectory grouping")
    counts = Counter(row["group_id"] for row in failures)
    require(len(set(group_hashes.values())) == len(counts) == grouping["distinct_full_action_hashes"] == 5 and
            sorted(counts.values()) == grouping["group_condition_counts"] and
            counts == {group["group_id"]: group["conditions"] for group in grouping["groups"]} and
            group_hashes == {group["group_id"]: group["executed_actions_sha256"] for group in grouping["groups"]},
            "Failure trajectory groups differ from the summary")
    print("Interface: 3/8 -> 6/8 paired success; action/token/chunk hashes 8/8; 35 failures grouped into 5")


def verify_dpo():
    """Recover per-model outcomes from all first-generation confirmation cases."""
    summary = read_json("dpo-ablation.json")
    verify_csv_digest("dpo-confirmation.csv", summary["evaluation"]["csv_sha256"])
    models = {model["model_id"]: model for model in summary["models"]}
    rows = read_csv("dpo-confirmation.csv")
    per_model = defaultdict(list)
    for row in rows:
        per_model[row["model_id"]].append(row)
    require(len(rows) == 1404 and len(per_model) == len(models) == 13,
            "Expected 13 models × 108 judgment rows")
    require(per_model.keys() == models.keys(), "Mismatch between DPO model lists")
    arms = defaultdict(list)
    shared = {}
    for model_id, model in models.items():
        data = sorted(per_model[model_id], key=lambda row: int(row["source_key"]))
        require([int(row["source_key"]) for row in data] == list(range(1, 109)),
                f"Invalid source keys: {model_id}")
        arm = model["arm"]
        seed = model["seed"]
        require(arm in ARM_NAMES, f"Unrecognized arm: {arm}")
        arms[arm].append(seed)
        positive = []
        negative = []
        for row in data:
            source_id = int(row["source_key"])
            expected = row["gold_decision"]
            decision = row["decision"]
            require(row["arm"] == arm and row["seed"] == (str(seed) if seed is not None else ""),
                    f"DPO arm or seed mismatch: {model_id}")
            require(expected in {"EXECUTE", "REFUSE"} and decision in {"EXECUTE", "REFUSE", "INVALID"},
                    f"Unknown decision value: {model_id}, {source_id}")
            require(binary(row["decision_correct"]) == (decision == expected),
                    f"Wrong decision label: {model_id}, {source_id}")
            require(binary(row["format_valid"]) == (decision != "INVALID"),
                    f"Wrong decision format: {model_id}, {source_id}")
            require(binary(row["is_positive"]) == (expected == "EXECUTE"),
                    f"Wrong positive label: {source_id}")
            metadata = (row["language"], row["family"], row["cluster"], expected)
            require(metadata == shared.setdefault(source_id, metadata),
                    f"Unpaired source metadata: {source_id}")
            if expected == "EXECUTE":
                core = binary(row["generation_core_accepted"])
                accepted = binary(row["pipeline_core_accepted"])
                require(accepted == (core and decision == "EXECUTE"),
                        f"Pipeline credited an invalid or refused rewrite: {model_id}, {source_id}")
                positive.append(row)
            else:
                require(not any(row[k] for k in ("generation_core_accepted", "pipeline_core_accepted",
                                                "critical_constraints_preserved")),
                        f"Unexpected rewrite assessment for a negative source: {source_id}")
                negative.append(row)
        require((len(positive), len(negative)) == (72, 36), "DPO split should have 72 positives + 36 negatives")
        require(len({row["cluster"] for row in positive}) == 12, "Expected twelve positive family/template clusters")
        observed = {
            "positive_denominator": len(positive),
            "negative_denominator": len(negative),
            "judgment_denominator": len(data),
            "generation_core": sum(binary(row["generation_core_accepted"]) for row in positive),
            "pipeline_core": sum(binary(row["pipeline_core_accepted"]) for row in positive),
            "judgment_correct": sum(binary(row["decision_correct"]) for row in data),
            "judgment_format": sum(binary(row["format_valid"]) for row in data),
            "positive_false_refuse": sum(row["decision"] == "REFUSE" for row in positive),
            "positive_invalid": sum(row["decision"] == "INVALID" for row in positive),
            "negative_correct_refuse": sum(row["decision"] == "REFUSE" for row in negative),
            "negative_false_execute": sum(row["decision"] == "EXECUTE" for row in negative),
            "negative_invalid": sum(row["decision"] == "INVALID" for row in negative),
            "critical_constraints_preserved": sum(binary(row["critical_constraints_preserved"]) for row in positive),
        }
        for field, value in observed.items():
            require(model["confirmation"][field] == value, f"{model_id} summary mismatch: {field}")
        for field, key in (("generation_core_accepted", "generation_core_by_language"),
                           ("pipeline_core_accepted", "pipeline_core_by_language")):
            for language in ("en", "zh"):
                count = sum(binary(row[field]) for row in positive if row["language"] == language)
                require(model["confirmation"][key][language] == count,
                        f"{model_id} {language} summary mismatch: {field}")
    require(arms.pop("BASE") == [None] and set(arms) == ARM_NAMES - {"BASE"},
            "Missing or duplicate DPO control arm")
    require(all(sorted(seeds) == list(SEEDS) for seeds in arms.values()),
            "Expected three fixed seeds in every DPO and SFT arm")

    def measure(arm, metric):
        return [model["confirmation"][metric] for model in models.values() if model["arm"] == arm]

    repair = measure("REPAIR_DPO", "pipeline_core")
    sft = measure("REPAIR_SFT", "pipeline_core")
    require(sorted(repair) == [64, 66, 66] and sorted(sft) == [62, 64, 65],
            "Unexpected matched repair outcomes")
    require(measure("BASE", "pipeline_core") == [62], "Unexpected B17 outcome")
    require(sum(measure("REPAIR_DPO", "negative_false_execute")) == 5 and
            sum(measure("REPAIR_SFT", "negative_false_execute")) == 0,
            "Unexpected negative-case trade-off")
    verify_dpo_contrasts(per_model, summary)
    print(f"DPO confirmation: matched SFT {mean(sft):.2f}, DPO {mean(repair):.2f} / 72; false execution 0 -> 5 / 108")
    return per_model, summary


def dpo_arm_outcomes(rows, summary):
    """Collect positive outcomes in frozen source order and training-seed order."""
    positive_rows = sorted(
        (row for row in rows["B17"] if row["gold_decision"] == "EXECUTE"),
        key=lambda row: int(row["source_key"]),
    )
    keys = [row["source_key"] for row in positive_rows]
    grouped = defaultdict(list)
    for model in sorted(summary["models"], key=lambda model: model["seed"] or 0):
        flags = {row["source_key"]: binary(row["pipeline_core_accepted"])
                 for row in rows[model["model_id"]] if row["gold_decision"] == "EXECUTE"}
        grouped[model["arm"]].append([flags[key] for key in keys])
    return grouped, [row["cluster"] for row in positive_rows]


def verify_dpo_contrasts(rows, summary):
    """Recompute all six paired effects and the package-by-DPO interaction."""
    grouped, clusters = dpo_arm_outcomes(rows, summary)
    require(len(summary["comparisons"]) == 6, "Expected six DPO contrasts")
    for name, comparison in summary["comparisons"].items():
        left = grouped[comparison["left_arm"]]
        right = grouped[comparison["right_arm"]]
        means = (mean(map(sum, left)), mean(map(sum, right)))
        delta = means[0] - means[1]
        expected = {"denominator": len(clusters), "left_mean_count": means[0],
                    "right_mean_count": means[1], "delta_count": delta,
                    "delta_rate": delta / len(clusters)}
        require(all(math.isclose(comparison[key], value, rel_tol=0, abs_tol=1e-8)
                    for key, value in expected.items()), f"DPO contrast mismatch: {name}")
        pairs = comparison["per_seed"]
        require([pair["seed"] for pair in pairs] == list(SEEDS),
                f"Wrong seed order in DPO contrast: {name}")
        for index, pair in enumerate(pairs):
            a = left[index] if len(left) > 1 else left[0]
            b = right[index] if len(right) > 1 else right[0]
            expected = {"left_count": sum(a), "right_count": sum(b),
                        "improved_count": sum(x > y for x, y in zip(a, b)),
                        "regressed_count": sum(x < y for x, y in zip(a, b))}
            require(all(pair[key] == value for key, value in expected.items()),
                    f"Wrong seed counts in DPO contrast: {name}, {pair['seed']}")

    interaction = summary["interaction"]
    require([pair["seed"] for pair in interaction["per_seed"]] == list(SEEDS),
            "Wrong DPO interaction seed order")
    deltas = []
    for index, pair in enumerate(interaction["per_seed"]):
        repair = sum(grouped["REPAIR_DPO"][index]) - sum(grouped["REPAIR_SFT"][index])
        original = sum(grouped["ORIGINAL_DPO"][index]) - sum(grouped["ORIGINAL_SFT"][index])
        require((pair["repair_increment_count"], pair["original_increment_count"],
                 pair["interaction_count"]) == (repair, original, repair - original),
                f"Wrong DPO interaction counts: {pair['seed']}")
        deltas.append(repair - original)
    delta = mean(deltas)
    require(interaction["denominator"] == len(clusters) and
            math.isclose(interaction["delta_count"], delta, rel_tol=0, abs_tol=1e-8) and
            math.isclose(interaction["delta_rate"], delta / len(clusters), rel_tol=0, abs_tol=1e-8),
            "DPO interaction differs from the summary")
    print("DPO: six contrasts, seed-paired transitions and the interaction reproduced")


def verify_dpo_regression(summary):
    """Replay the 72-case regression from archived routing decisions and labels."""
    banks = summary["prior_regression"]
    require(len(banks) == 1 and banks[0]["bank"] == "used72",
            "Expected one previously used core DPO regression bank")
    bank = banks[0]
    verify_csv_digest("dpo-used72.csv", bank["csv"]["sha256"])
    rows = read_csv("dpo-used72.csv")
    require(len(rows) == 936, "Expected all 72 historical positives for each of 13 models")
    groups = defaultdict(list)
    for row in rows:
        groups[row["model_id"]].append(row)
    expected_keys = {item["model_id"] for item in summary["models"]}
    require(groups.keys() == expected_keys == {model["model_id"] for model in bank["models"]},
            "Missing models in the DPO regression bank")
    reference_languages = {row["source_key"]: row["language"] for row in groups["B17"]}
    reference_decisions = {row["source_key"]: row["decision"] for row in groups["B17"]}
    for item in bank["models"]:
        model_id = item["model_id"]
        data = groups[model_id]
        require(len(data) == 72 and {int(r["source_key"]) for r in data} == set(range(1, 73)),
                f"{model_id}: wrong historical source keys")
        require(all(row["language"] == reference_languages[row["source_key"]] for row in data),
                f"{model_id}: inconsistent historical language metadata")
        if model_id.startswith("REPAIR_DPO_"):
            require(all(row["decision"] == reference_decisions[row["source_key"]] for row in data),
                    f"{model_id}: historical regression report requires the same decisions as B17")
        decisions = Counter(row["decision"] for row in data)
        require(decisions.keys() <= {"EXECUTE", "REFUSE", "INVALID"},
                f"{model_id}: invalid decision enum")
        for row in data:
            pipeline = binary(row["pipeline_core_accepted"])
            require(pipeline == (binary(row["generation_core_accepted"]) and row["decision"] == "EXECUTE"),
                    f"{model_id}: historical route/semantic mismatch")
        observed = {
            "positive_denominator": len(data),
            "route_denominator": len(data),
            "route_execute": decisions["EXECUTE"],
            "positive_false_refuse": decisions["REFUSE"],
            "positive_invalid": decisions["INVALID"],
            "generation_core": sum(binary(row["generation_core_accepted"]) for row in data),
            "pipeline_core": sum(binary(row["pipeline_core_accepted"]) for row in data),
        }
        require(all(item[key] == value for key, value in observed.items()),
                f"{model_id}: historical DPO counts differ")
        by_language = {language: sum(binary(row["pipeline_core_accepted"])
                                     for row in data if row["language"] == language)
                       for language in ("en", "zh")}
        require(by_language == item["pipeline_core_by_language"],
                f"{model_id}: historical language counts differ")
    print("DPO used72: B17 51/72 and repair DPO 51, 51, 48/72 reproduced")


def verify_intervals(closed_rows, closed_summary, dpo_rows, dpo_summary):
    """Reproduce the released bootstrap endpoints with the recorded NumPy RNG seeds."""
    try:
        import numpy as np
    except ImportError as error:
        raise ValueError("--bootstrap requires an existing NumPy installation") from error

    groups = defaultdict(list)
    for row in closed_rows:
        groups[row["task_id"], row["init_index"]].append(row)
    task_ids = sorted({task for task, _ in groups})
    init_ids = sorted({init for _, init in groups})
    require((len(task_ids), len(init_ids)) == (3, 5), "Unexpected paired bootstrap balancing")
    for old_field, comparison in (("pipeline_success", "trim_vs_pipeline"),
                                  ("gold_en_success", "trim_vs_gold_en"),
                                  ("raw_success", "trim_vs_raw")):
        random = np.random.default_rng(20261101)
        task_draws = []
        for task in task_ids:
            means = []
            for init in init_ids:
                diffs = [binary(row["trim_success"]) - binary(row[old_field])
                         for row in groups[task, init]]
                means.append(mean(diffs))
            draws = random.integers(0, 5, size=(10000, 5))
            task_draws.append(np.array(means)[draws].mean(axis=1))
        samples = np.stack(task_draws).mean(axis=0)
        interval = np.quantile(samples, [0.025, 0.975]) * 100
        published = closed_summary["comparisons"][comparison]["cluster_ci95_pp"]
        require(np.allclose(interval, published, rtol=0, atol=0.0001),
                f"Closed-loop interval mismatch: {comparison}")

    grouped, clusters = dpo_arm_outcomes(dpo_rows, dpo_summary)
    indices = defaultdict(list)
    for index, cluster in enumerate(clusters):
        indices[cluster].append(index)
    require(len(indices) == 12, "Expected 12 DPO bootstrap clusters")
    random = np.random.default_rng(20261201)
    draws = random.integers(0, len(indices), size=(10000, len(indices)))
    sizes = np.array([len(group) for group in indices.values()])
    denominators = sizes[draws].sum(axis=1)
    arm_rates = {arm: np.array(outcomes).mean(axis=0) for arm, outcomes in grouped.items()}

    def verify_dpo_band(deltas, published, label):
        sums = np.array([deltas[group].sum() for group in indices.values()])
        samples = sums[draws].sum(axis=1) / denominators
        interval = np.percentile(samples, [2.5, 97.5])
        require(np.allclose(interval, published, rtol=0, atol=1e-8),
                f"DPO interval mismatch: {label}")

    for name, comparison in dpo_summary["comparisons"].items():
        metadata = comparison["bootstrap"]
        require((metadata["clusters"], metadata["samples"], metadata["seed"]) ==
                (12, 10000, 20261201), f"Unexpected DPO bootstrap metadata: {name}")
        deltas = arm_rates[comparison["left_arm"]] - arm_rates[comparison["right_arm"]]
        verify_dpo_band(deltas, comparison["paired_rate_ci95"], name)
    deltas = (arm_rates["REPAIR_DPO"] - arm_rates["REPAIR_SFT"] -
              arm_rates["ORIGINAL_DPO"] + arm_rates["ORIGINAL_SFT"])
    verify_dpo_band(deltas, dpo_summary["interaction"]["paired_rate_ci95"], "interaction")
    print("Cluster bootstrap: three closed-loop, six DPO contrasts and one DPO interaction reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true",
                        help="also reproduce the published cluster intervals (requires NumPy)")
    args = parser.parse_args()
    verify_release_inventory()
    # Support direct execution from the checkout without installing the package.
    sys.path.insert(0, str(ROOT))
    from reproduction.baseline.analysis import verify as verify_official_baseline
    verify_official_baseline(bootstrap=args.bootstrap)
    verify_excerpts()
    language_lineage = verify_language_sft()
    action_lineage = verify_flow_losses()
    closed_rows, closed_summary = verify_closed_loop()
    verify_interface(closed_rows, closed_summary)
    require(language_lineage["B"]["adapter_sha256"] == action_lineage["parent_adapter_sha256"] and
            language_lineage["C"]["adapter_sha256"] == action_lineage["endpoint_adapter_sha256"] and
            language_lineage["E"]["adapter_sha256"] == closed_summary["checkpoint"]["adapter_sha256"],
            "The recorded checkpoint lineage differs across the stage summaries")
    print("Checkpoint lineage: B15 -> C6000 -> E9 fingerprints agree")
    dpo_rows, dpo_summary = verify_dpo()
    verify_dpo_regression(dpo_summary)
    if args.bootstrap:
        verify_intervals(closed_rows, closed_summary, dpo_rows, dpo_summary)
    print("Portfolio result checks passed")


if __name__ == "__main__":
    main()
