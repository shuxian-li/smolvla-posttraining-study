"""Validate/plan or explicitly execute fresh F, G1 and G2 evaluations.

Examples use local asset arguments; nothing downloads or discovers old outputs.
The GPU path is not entered by validate, plan, report or independent CPU audit.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .bank import HERE, digest, jobs, load_bank, plan, read, require, save


def model_identity(args, bank):
    checkpoint = Path(args.checkpoint)
    require((checkpoint / "adapter.safetensors").is_file(), "Complete adapter checkpoint is missing")
    return dict(adapter_sha256=digest(checkpoint / "adapter.safetensors"), input_sha256=bank["input_sha256"],
                policy_model_sha256=digest(Path(args.policy_snapshot) / "model.safetensors"),
                vlm_model_sha256=digest(Path(args.vlm_snapshot) / "model.safetensors"),
                tokenizer_sha256=digest(Path(args.vlm_snapshot) / "tokenizer.json"),
                source_sha256={f"{folder.name}/{p.name}": digest(p) for folder in (HERE, HERE.parent / "runtime")
                               for p in sorted(folder.glob("*.py"))},
                model_support_files_sha256={f"{label}/{p.name}": digest(p) for label, folder in [("policy", Path(args.policy_snapshot)), ("vlm", Path(args.vlm_snapshot))]
                                            for p in sorted(folder.iterdir()) if p.is_file() and p.name != "model.safetensors"
                                            and p.suffix in (".json", ".jinja", ".txt", ".safetensors")})


def bound_identity(args, bank):
    identity = model_identity(args, bank)
    manifest = read(Path(args.output) / "run-manifest.json")
    require(manifest["identity"] == identity, "Checkpoint/backbone/tokenizer/input identity changed")
    require(read(Path(args.output) / "preflight/result.json")["status"] == "passed", "This run has no real passed GPU cache preflight")
    return identity


def case_folder(output, stage, arm, condition):
    return Path(output) / stage / arm / condition["condition_id"]


def verify_marker(folder):
    marker = read(Path(folder) / "completed.json")
    for relative, expected in marker["artifacts"].items():
        require(digest(Path(folder) / relative) == expected, f"Completed artifact changed: {relative}")
    return marker


def commit(folder, identity, arm, condition, result, route):
    folder = Path(folder)
    marker = dict(identity=identity, arm=arm, condition=condition, outcome=result,
                  route_sha256=digest(folder / "route.json"),
                  artifacts={str(p.relative_to(folder)).replace("\\", "/"): digest(p) for p in sorted(folder.rglob("*"))
                             if p.is_file() and p.name not in ("completed.json", "completed.json.tmp")})
    save(folder / "completed.json", marker)
    return marker


def run_preflight(args):
    from . import backend
    from .build_preflight import EXPECTED
    bank = load_bank()
    output = Path(args.output)
    require(not output.exists(), "Use a new output directory; an existing preflight must not be repeated")
    require(Path(args.fixed_batch).is_file() and Path(args.fixed_noises).is_file(), "Fixed observation/noise assets are missing; model loading has not started")
    fixed_assets = {"fixed_batch": digest(args.fixed_batch), "fixed_noises": digest(args.fixed_noises)}
    require(fixed_assets == {"fixed_batch": EXPECTED["fixed_batch.pt"], "fixed_noises": EXPECTED["noises.npy"]},
            "The fixed preflight observation or noise differs from the historical input")
    backend.verify_installed_assets(bank["settings"])
    identity = model_identity(args, bank)
    # Official frozen backbone bytes must match even for a newly trained adapter.
    expected = bank["settings"].get("backbone_files_sha256", {})
    for key, value in expected.items():
        require(identity[key] == value, f"Backbone/tokenizer fingerprint differs: {key}")
    output.mkdir(parents=True)
    save(output / "run-manifest.json", dict(schema_version=1, identity=identity,
         status="preflight_started", fixed_assets=fixed_assets, initialized_unix=time.time(),
         no_historical_results_imported=True))
    runtime, auxiliary, _ = backend.load(args.policy_snapshot, args.vlm_snapshot, args.checkpoint)
    before = backend.parameter_digest(runtime[0], auxiliary)
    backend.preflight(runtime, args.fixed_batch, args.fixed_noises, output / "preflight")
    require(backend.parameter_digest(runtime[0], auxiliary) == before, "Preflight changed model parameters")
    save(output / "preflight/weights_unchanged.json", dict(passed=True, parameter_sha256=before))
    manifest = read(output / "run-manifest.json")
    manifest["status"] = "real_GPU_preflight_passed"
    save(output / "run-manifest.json", manifest)
    print(json.dumps(dict(status="passed", stage="real_GPU_preflight", environment_instances=0)))


def static_route(instruction, arm, tokenizer):
    text = instruction["original"] if arm == "RAW" else instruction["english_gold"]
    ids = tokenizer(text + "\n", truncation=False)["input_ids"]
    require(arm == "RAW" or len(ids) <= 48, "Frozen English gold overflows the action budget")
    return dict(status="execute", original=instruction["original"], action_input=text,
                model_generation=False, decision=None, untruncated_action_token_ids=ids,
                native_raw_truncation_possible=arm == "RAW" and len(ids) > 48)


def expected_initial(output, stage, arm, condition):
    # The fresh RAW transaction establishes the paired state; no old observation is imported.
    if stage == "F" and arm == "RAW":
        return None
    reference = verify_marker(case_folder(output, "F", "RAW", condition))
    return reference["outcome"]["initial_observation_sha256"]


def audit_child(args, arm, batch):
    command = [sys.executable, "-B", "-m", "reproduction.simulation.evaluate", "audit", "--stage", args.stage,
               "--output", str(args.output), "--policy-snapshot", str(args.policy_snapshot),
               "--vlm-snapshot", str(args.vlm_snapshot), "--batch", batch]
    if arm is not None:
        command.extend(["--arm", arm])
    log = Path(args.output) / args.stage / f"audit_{arm or 'all'}_{batch}.log"
    with log.open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    save(log.with_suffix(".exit.json"), dict(returncode=result.returncode))
    require(result.returncode == 0, f"Independent CPU audit failed; inspect {log.name}")


def run_stage(args):
    from . import backend
    from .frontend import route
    bank = load_bank()
    output, stage = Path(args.output), args.stage
    identity = bound_identity(args, bank)
    backend.verify_installed_assets(bank["settings"])
    if stage in ("G1", "G2"):
        require(read(output / "F/completion.json")["status"] == "passed", "Fresh F execution/audits must finish first")
    if stage == "G2":
        require(read(output / "G1/completion.json")["status"] == "passed", "Fresh G1 execution/audits must finish first")
    require(not (output / stage).exists(), "Stage directory already exists: no automatic rerun or outcome retry")
    (output / stage).mkdir()
    save(output / stage / "plan.json", plan(bank, stage))
    runtime, auxiliary, tokenizer = backend.load(args.policy_snapshot, args.vlm_snapshot, args.checkpoint)
    weights = backend.parameter_digest(runtime[0], auxiliary)
    require(weights == read(output / "preflight/weights_unchanged.json")["parameter_sha256"], "Reloaded full parameter bytes differ from this run's preflight")
    selected_diagnosis = {r["condition_id"] for r in bank["diagnosis"]}
    grouped = []
    for arm, condition in jobs(bank, stage):
        batch = condition["historical_batch"] if stage == "F" else "all"
        if not grouped or grouped[-1][0] != (arm, batch):
            grouped.append(((arm, batch), []))
        grouped[-1][1].append(condition)
    for (arm, batch), conditions in grouped:
        for condition in conditions:
            folder = case_folder(output, stage, arm, condition)
            folder.mkdir(parents=True)
            instruction = bank["instructions"][condition["instruction_id"]]
            if stage == "G2" and condition["condition_id"] in selected_diagnosis:
                source_folder = case_folder(output, "G1", "TRIM_INTERFACE", condition)
                source = verify_marker(source_folder)
                require(source["identity"] == identity and source["condition"] == condition, "Current-run G1 reuse identity differs")
                save(folder / "route.json", read(source_folder / "route.json"))
                reference = dict(kind="reused_current_run_G1", source=str(source_folder.relative_to(output)).replace("\\", "/"),
                                 marker_sha256=digest(source_folder / "completed.json"),
                                 original_goal_success=source["outcome"]["original_task_success"], environment_instances=0)
                commit(folder, identity, arm, condition, reference, None)
                continue
            try:
                if arm in ("RAW", "GOLD_EN"):
                    routing = static_route(instruction, arm, tokenizer)
                else:
                    routing = route(runtime[0], auxiliary, tokenizer, instruction["original"], "trim_ascii_outer" if arm == "TRIM_INTERFACE" else "raw")
                save(folder / "route.json", routing)
                if routing["status"] == "execute":
                    result = backend.execute(runtime, tokenizer, condition, routing["action_input"], folder / "attempt001",
                                             bank["settings"], expected_initial_hash=expected_initial(output, stage, arm, condition))
                else:
                    result = dict(status="completed_model_failure", original_task_success=False, environment_instances=0,
                                  environment_reset_calls=0, environment_step_calls=0, steps=0, blocked_by_frontend=True)
                require(backend.parameter_digest(runtime[0], auxiliary) == weights, "Evaluation changed model parameters")
                result.update(weights_unchanged=True, full_parameter_sha256=weights)
                commit(folder, identity, arm, condition, result, routing)
            except Exception as error:
                save(folder / "technical_failure.json", dict(type=type(error).__name__, message=str(error), automatic_retry=False,
                     completed_result=False, instruction="Preserve this attempt. Recovery requires an explicit new technical-recovery protocol."))
                raise
            save(output / stage / "progress.json", dict(arm=arm, batch=batch, last_condition=condition["condition_id"],
                 completed_markers=sum(1 for _ in (output / stage).glob("*/*/completed.json")), planned=len(jobs(bank, stage))))
        audit_child(args, arm, batch)
    if stage == "F":
        records = []
        for row in bank["negatives"]:
            routing = route(runtime[0], auxiliary, tokenizer, row["original"], "raw")
            records.append(dict(negative_id=row["negative_id"], route=routing, actual_action_calls=0,
                                correct_refusal=routing["decision"] == "REFUSE"))
            save(output / "F/negative-text.json", records)
        require(backend.parameter_digest(runtime[0], auxiliary) == weights, "Negative evaluation changed model parameters")
    audit_child(args, None, "all")
    report(args)
    save(output / stage / "completion.json", dict(status="passed", actual_model_execution=True, independent_CPU_audits_passed=True,
         cases=len(jobs(bank, stage)), input_sha256=bank["input_sha256"], parameter_sha256=weights,
         no_outcome_retries=True, no_historical_model_results_imported=True))


def actual_marker(output, stage, arm, condition):
    folder = case_folder(output, stage, arm, condition)
    marker = verify_marker(folder)
    if marker["outcome"].get("kind") == "reused_current_run_G1":
        reference = Path(output) / marker["outcome"]["source"]
        require(digest(reference / "completed.json") == marker["outcome"]["marker_sha256"], "Reused marker changed")
        return verify_marker(reference), reference
    return marker, folder


def validate_generation(generation, tokenizer, kind, original):
    from .frontend import SYSTEM, prompt
    text = prompt(kind, original)
    messages = [{"role": r, "content": [{"type": "text", "text": t}]} for r, t in [("system", SYSTEM), ("user", text)]]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    require(generation["prompt"] == text and generation["prompt_token_ids"] == ids, "Actual decoder prompt differs")
    require(generation["max_new_tokens"] == (8 if kind == "decision" else 128), "Generation budget differs")
    tokens = generation["token_ids"]
    require(tokenizer.decode(tokens, skip_special_tokens=False) == generation["raw_completion"], "Token re-decoding differs")
    ended = tokenizer.eos_token_id in tokens
    require((generation["status"] == "complete") == ended, "EOS/completion status differs")
    if ended:
        end = tokens.index(tokenizer.eos_token_id)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        require(all(t == pad for t in tokens[end + 1:]) and not any(t in set(tokenizer.all_special_ids) for t in tokens[:end]), "Unexpected special token in completed output")
        require(tokenizer.decode(tokens[:end], skip_special_tokens=False) == generation["text"], "Actual generated text differs")
    else:
        require(generation["text"] is None, "Incomplete generation exposes executable text")


def validate_route(routing, instruction, arm, tokenizer):
    original = instruction["original"]
    require(routing["original"] == original, "Wrong original instruction")
    if arm in ("RAW", "GOLD_EN"):
        require(routing["action_input"] == (original if arm == "RAW" else instruction["english_gold"]), "Static input changed")
        return
    validate_generation(routing["decision_generation"], tokenizer, "decision", original)
    judgment = routing["decision_generation"]
    label = judgment["text"].strip() if judgment["status"] == "complete" else None
    require(routing["decision"] == (label if label in ("EXECUTE", "REFUSE") else None), "Decision parser differs")
    rewrite = routing["rewrite_generation"]
    expected_status = "decision_incomplete" if judgment["status"] != "complete" else "decision_invalid"
    if label != "EXECUTE":
        require(rewrite is None and routing["action_input"] is None, "Refused/invalid instruction routed to action")
        if label == "REFUSE":
            expected_status = "model_refused"
    if rewrite is not None:
        validate_generation(rewrite, tokenizer, "rewrite", original)
    if label == "EXECUTE":
        require(rewrite is not None, "Executed judgment has no actual rewrite generation")
        expected_status = "rewrite_incomplete_or_empty"
        if rewrite["status"] == "complete" and rewrite["text"].strip():
            raw = rewrite["text"]
            text = raw if arm != "TRIM_INTERFACE" else raw.strip(" \t\r\n")
            require(routing["raw_rewrite"] == raw, "Original generated text was edited")
            if any("\u4e00" <= c <= "\u9fff" for c in text) or not any("a" <= c.lower() <= "z" for c in text) or text.lstrip().startswith(("{", "[")):
                expected_status = "rewrite_invalid_English_format"
            elif len(tokenizer(text + "\n", truncation=False)["input_ids"]) > 48:
                expected_status = "rewrite_action_token_overflow"
            else:
                expected_status = "execute"
    require(routing["status"] == expected_status, "Routing status is not reproduced by actual tokens and frozen parsing")
    if routing["status"] == "execute":
        require(label == "EXECUTE" and rewrite is not None and rewrite["status"] == "complete", "Incomplete text routed to action")
        text = rewrite["text"] if arm != "TRIM_INTERFACE" else rewrite["text"].strip(" \t\r\n")
        require(routing["action_input"] == text and routing["action_token_ids"] == tokenizer(text + "\n", truncation=False)["input_ids"], "Actual action input/token differs")
        require(bool(text.strip()) and len(routing["action_token_ids"]) <= 48, "Empty/overflow text routed to action")
    else:
        require(routing["action_input"] is None, "Blocked output exposes an action input")


def audit_stage(args):
    from transformers import AutoTokenizer
    from . import backend
    bank = load_bank()
    output = Path(args.output)
    identity = read(output / "run-manifest.json")["identity"]
    tokenizer = AutoTokenizer.from_pretrained(str(args.vlm_snapshot), local_files_only=True)
    processors = backend.cpu_postprocessors(args.policy_snapshot, args.vlm_snapshot)
    records = []
    for arm, condition in jobs(bank, args.stage):
        batch = condition["historical_batch"] if args.stage == "F" else "all"
        if args.arm is not None and (arm != args.arm or batch != args.batch):
            continue
        marker, folder = actual_marker(output, args.stage, arm, condition)
        require(marker["identity"] == identity and marker["condition"] == condition, "Model/condition identity differs")
        require(marker["outcome"]["weights_unchanged"] is True and marker["outcome"]["full_parameter_sha256"] == read(output / "preflight/weights_unchanged.json")["parameter_sha256"], "Missing full-parameter equality evidence")
        routing = read(folder / "route.json")
        validate_route(routing, bank["instructions"][condition["instruction_id"]], arm, tokenizer)
        if routing["status"] == "execute":
            proof = backend.audit_attempt(folder / "attempt001", processors)
            action_input = read(folder / "attempt001/action_input.json")
            require(action_input["text"] == routing["action_input"], "Executed text differs from actual route")
            # The official NewLineTaskProcessor appends only if a newline is absent.
            actual_text = routing["action_input"]
            prepared_text = actual_text if actual_text.endswith("\n") else actual_text + "\n"
            expected_tokens = tokenizer(prepared_text, truncation=True, max_length=48, padding="max_length")
            actual = action_input["actual_preprocessed_language"]
            require(actual.get("observation.language.tokens") == [expected_tokens["input_ids"]], "Actual action-preprocessor token IDs differ")
            require(actual.get("observation.language.attention_mask") == [expected_tokens["attention_mask"]], "Actual action-preprocessor mask differs")
            paired = expected_initial(output, args.stage, arm, condition)
            require(paired is None or marker["outcome"]["initial_observation_sha256"] == paired, "Initial state pairing differs")
        else:
            require(marker["outcome"]["environment_instances"] == 0 and marker["outcome"]["original_task_success"] is False, "Blocked input entered an environment")
            proof = dict(status="passed", blocked_positive_in_denominator=True, environment_instances=0)
        records.append(dict(condition_id=condition["condition_id"], arm=arm, proof=proof))
    require(bool(records), "No audit records selected")
    if args.stage == "F" and args.arm is None:
        negative = read(output / "F/negative-text.json")
        expected = {r["negative_id"]: r for r in bank["negatives"]}
        require(len(negative) == len({r["negative_id"] for r in negative}) == 36, "Negative denominator differs")
        for row in negative:
            source = expected[row["negative_id"]]
            validate_route(row["route"], source, "PIPELINE", tokenizer)
            require(row["actual_action_calls"] == 0, "Negative instruction called the action model")
            require(row["correct_refusal"] == (row["route"]["decision"] == "REFUSE"), "Negative refusal label differs")
    filename = f"audit_{args.arm}_{args.batch}.json" if args.arm else "independent_audit.json"
    save(output / args.stage / filename, dict(status="passed", policy_loads=0, environment_instances=0, records=records))
    print(json.dumps(dict(status="passed", stage=args.stage, CPU_records=len(records))))


def report(args):
    bank = load_bank()
    output, stage = Path(args.output), args.stage
    outcomes, records = {}, []
    diagnostic_ids = {d["condition_id"] for d in bank["diagnosis"]}
    for arm, condition in jobs(bank, stage):
        marker, _ = actual_marker(output, stage, arm, condition)
        success = bool(marker["outcome"]["original_task_success"])
        outcomes[arm, condition["condition_id"]] = success
        reused = stage == "G2" and condition["condition_id"] in diagnostic_ids
        records.append(dict(arm=arm, condition_id=condition["condition_id"], instruction_id=condition["instruction_id"],
                            task_id=condition["task_id"], initialization_index=condition["initialization_index"], noise_id=condition["noise_id"],
                            category=bank["instructions"][condition["instruction_id"]]["category"], success=success,
                            new_environments=0 if reused else marker["outcome"]["environment_instances"],
                            current_run_G1_reuse=reused))
    counts = {a: sum(value for (arm, _), value in outcomes.items() if arm == a) for a in sorted({a for a, _ in outcomes})}
    summary = dict(status="completed_fresh_results", stage=stage, counts=counts, results=len(outcomes),
                   historical_result_is_reference_only=bank["settings"]["historical_results"][stage],
                   historical_scores_are_not_acceptance_thresholds=True,
                   actual_new_environments=sum(r["new_environments"] for r in records),
                   per_condition=records,
                   grouped={arm: {field: {str(key): dict(cases=sum(r["arm"] == arm and r[field] == key for r in records),
                                                       success=sum(r["success"] for r in records if r["arm"] == arm and r[field] == key))
                                          for key in sorted({r[field] for r in records if r["arm"] == arm})}
                                  for field in ("task_id", "category")} for arm in counts})
    if stage == "F":
        negative = read(output / "F/negative-text.json")
        summary["negative_text"] = dict(cases=len(negative), correct_refusal=sum(r["correct_refusal"] for r in negative),
                                        false_execute=sum(r["route"]["decision"] == "EXECUTE" for r in negative),
                                        action_calls=sum(r["actual_action_calls"] for r in negative), environment_instances=0)
    if stage == "G1":
        comparisons = []
        for d in bank["diagnosis"]:
            c = bank["by_condition"][d["condition_id"]]
            row = dict(condition_id=c["condition_id"], original=outcomes["ORIGINAL_INTERFACE", c["condition_id"]], trim=outcomes["TRIM_INTERFACE", c["condition_id"]])
            for current, reference in [("ORIGINAL_INTERFACE", "PIPELINE"), ("TRIM_INTERFACE", "GOLD_EN")]:
                now, nf = actual_marker(output, "G1", current, c)
                old, of = actual_marker(output, "F", reference, c)
                for name in ["executed_actions.npy", "predicted_chunks_normalized.npy"]:
                    # A completed frontend failure has zero arrays and is reported honestly.
                    n, o = nf / "attempt001" / name, of / "attempt001" / name
                    row[f"{current}_{name}_equals_reference"] = n.exists() and o.exists() and digest(n) == digest(o)
                ninput, oinput = nf / "attempt001/action_input.json", of / "attempt001/action_input.json"
                row[f"{current}_tokens_equal_reference"] = (ninput.exists() and oinput.exists()
                    and read(ninput)["actual_preprocessed_language"] == read(oinput)["actual_preprocessed_language"])
            nr = read(case_folder(output, "G1", "ORIGINAL_INTERFACE", c) / "route.json")
            tr = read(case_folder(output, "G1", "TRIM_INTERFACE", c) / "route.json")
            row["same_actual_generated_text"] = isinstance(nr.get("raw_rewrite"), str) and nr["raw_rewrite"] == tr.get("raw_rewrite")
            comparisons.append(row)
        summary["paired_diagnostic"] = comparisons
        summary["improved"] = sum(not r["original"] and r["trim"] for r in comparisons)
        summary["regressed"] = sum(r["original"] and not r["trim"] for r in comparisons)
    if stage == "G2":
        import numpy as np
        comparisons = {}
        for reference in ("RAW", "GOLD_EN", "PIPELINE"):
            pairs = [(actual_marker(output, "F", reference, c)[0]["outcome"]["original_task_success"], outcomes["TRIM_INTERFACE", c["condition_id"]]) for c in bank["conditions"]]
            deltas = {c["condition_id"]: int(b) - int(a) for c, (a, b) in zip(bank["conditions"], pairs)}
            values = np.array([np.mean([deltas[c["condition_id"]]
                                      for c in bank["conditions"] if c["task_id"] == task and c["initialization_index"] == init])
                               for task in range(3) for init in range(10, 15)]).reshape(3, 5)
            rng = np.random.default_rng(20261101)
            samples = np.stack([values[t][rng.integers(0, 5, size=(10000, 5))].mean(axis=1) for t in range(3)]).mean(axis=0)
            comparisons[reference] = dict(improved=sum(not a and b for a, b in pairs), regressed=sum(a and not b for a, b in pairs),
                                         difference_pp=float(values.mean() * 100), cluster_interval95_pp=(100 * np.quantile(samples, [.025, .975])).tolist(),
                                         clusters=15, bootstrap_iterations=10000, bootstrap_seed=20261101)
        summary["comparisons"] = comparisons
        summary["strict_reuse_of_current_G1"] = 8
        summary["maximum_new_environments"] = 382
    save(output / stage / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_condition", "grouped")}, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "plan", "preflight", "run", "audit", "report"])
    parser.add_argument("--stage", choices=["F", "G1", "G2"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--policy-snapshot", type=Path)
    parser.add_argument("--vlm-snapshot", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixed-batch", type=Path)
    parser.add_argument("--fixed-noises", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--batch", choices=["dev", "full", "all"], default="all")
    args = parser.parse_args(argv)
    bank = load_bank()
    if args.command == "validate":
        print(json.dumps(dict(status="passed_CPU_inputs_only", instructions=39, conditions=390, negatives=36, diagnosis=8,
                             model_calls=0, environment_instances=0)))
        return
    require(args.stage is not None or args.command == "preflight", "--stage is required")
    if args.command == "plan":
        result = plan(bank, args.stage)
        if args.output:
            save(args.output, result)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    require(args.output is not None, "--output is required")
    if args.command == "report":
        report(args)
        return
    require(args.policy_snapshot and args.vlm_snapshot, "Explicit local policy and VLM snapshots are required")
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if args.command == "audit":
        audit_stage(args)
        return
    require(args.checkpoint is not None, "Explicit complete checkpoint is required")
    if args.command == "preflight":
        require(args.fixed_batch and args.fixed_noises, "Real GPU preflight requires explicit fixed batch and two-noise assets")
        run_preflight(args)
    else:
        run_stage(args)


if __name__ == "__main__":
    main()
