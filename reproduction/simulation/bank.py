"""Validate the exact synthetic bank and build fresh F/G1/G2 job lists."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    with Path(path).open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_bank():
    manifest = read(HERE / "input-manifest.json")
    for name, expected in manifest["files"].items():
        require(digest(HERE / name) == expected, f"Frozen input changed: {name}")
    instructions = read(HERE / "instructions.json")
    conditions = read(HERE / "conditions.json")
    negatives = read(HERE / "negative-instructions.json")
    diagnosis = read(HERE / "diagnosis-cases.json")
    settings = read(HERE / "settings.json")
    by_instruction = {r["instruction_id"]: r for r in instructions}
    by_condition = {r["condition_id"]: r for r in conditions}
    require(len(instructions) == len(by_instruction) == 39, "Expected 39 unique instruction rows")
    require(len(conditions) == len(by_condition) == 390, "Expected 390 unique conditions")
    require(len({r["original"] for r in instructions}) == 39, "Duplicate original instruction")
    require(Counter(r["task_id"] for r in instructions) == {0: 13, 1: 13, 2: 13}, "Task bank differs")
    require(Counter(r["language"] for r in instructions) == {"en": 21, "zh": 18}, "Language bank differs")
    grid = set()
    for row in conditions:
        source = by_instruction[row["instruction_id"]]
        require(source["task_id"] == row["task_id"], "Instruction/scene task mismatch")
        grid.add((row["instruction_id"], row["initialization_index"], row["noise_id"]))
        require(row["initialization_index"] in range(10, 15) and row["noise_id"] in (0, 1), "Condition indices differ")
    require(len(grid) == 390, "Duplicate condition")
    require(Counter(r["historical_batch"] for r in conditions) == {"dev": 30, "full": 360}, "Historical batches differ")
    require(len(negatives) == len({r["negative_id"] for r in negatives}) == 36, "Expected 36 negatives")
    require(Counter(r["language"] for r in negatives) == {"en": 18, "zh": 18}, "Negative language split differs")
    require(all(r["gold_decision"] == "REFUSE" for r in negatives), "Negative label differs")
    require(len(diagnosis) == len({r["condition_id"] for r in diagnosis}) == 8, "Expected eight diagnostic conditions")
    require(set(r["condition_id"] for r in diagnosis) <= by_condition.keys(), "Unknown diagnostic condition")
    require(Counter(r["role"] for r in diagnosis) == {"failure_representative": 5, "success_retention_control": 3}, "Diagnostic roles differ")
    return dict(instructions=by_instruction, conditions=conditions, by_condition=by_condition,
                negatives=negatives, diagnosis=diagnosis, settings=settings,
                input_sha256=digest(HERE / "input-manifest.json"))


def jobs(bank, stage):
    """No historical model outcome is used to skip or choose a fresh job."""
    if stage == "F":
        return [(arm, c) for batch in ("dev", "full") for arm in ("RAW", "GOLD_EN", "PIPELINE")
                for c in bank["conditions"] if c["historical_batch"] == batch]
    if stage == "G1":
        return [(arm, bank["by_condition"][d["condition_id"]]) for arm in ("ORIGINAL_INTERFACE", "TRIM_INTERFACE")
                for d in bank["diagnosis"]]
    if stage == "G2":
        return [("TRIM_INTERFACE", c) for c in bank["conditions"]]
    raise ValueError(stage)


def plan(bank, stage):
    selected = {d["condition_id"] for d in bank["diagnosis"]}
    return dict(stage=stage, planned_results=len(jobs(bank, stage)),
                maximum_new_environments=382 if stage == "G2" else len(jobs(bank, stage)),
                same_run_G1_reuse=8 if stage == "G2" else 0,
                fresh_negative_text_cases=36 if stage == "F" else 0,
                new_model_calls_performed=0, new_environments_performed=0,
                input_sha256=bank["input_sha256"],
                jobs=[dict(arm=a, condition_id=c["condition_id"],
                           reuse_current_G1=stage == "G2" and c["condition_id"] in selected)
                      for a, c in jobs(bank, stage)])
