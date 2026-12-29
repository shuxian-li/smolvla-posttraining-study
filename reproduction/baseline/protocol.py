"""Frozen inputs only. Building a plan needs neither a GPU nor past model predictions."""
from collections import Counter
import csv
from pathlib import Path

from reproduction.language import run as language
from reproduction.simulation import bank, frontend
from reproduction.simulation.bank import require

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "baseline"
SEED = 20261018
# Same target, environment and noise. Different languages, chosen by input ID.
SMOKE = ("c0000", "c0300")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(records, key):
    records = list(records)
    mapping = {r[key]: r for r in records}
    require(len(mapping) == len(records) and all(mapping), f"Duplicate or empty {key}")
    return mapping


def make_text_cases(data):
    """One generation per unique (prompt, budget). Keep both scoring memberships."""
    cases = []
    negatives = indexed(data["negatives"], "original")
    a = indexed(language.data("A")[2], "source_id")
    require(language.SYSTEM == frontend.SYSTEM, "Inconsistent system prompt")
    for uid, sample in a.items():
        original = sample["original"]
        label = sample["target"]["decision"]
        negative = negatives.get(original)
        require((label == "REFUSE") == (negative is not None), "Refusal sets diverged")
        if negative:
            require(negative["language"] == sample["language"], "Refusal language mismatch")
        cases.append(dict(id="A/" + uid, kind="decision", original=original,
                          language=sample["language"], expected=label, development=True,
                          bank_id=negative["negative_id"] if negative else None, budget=8,
                          prompt=frontend.prompt("decision", original)))
        require(cases[-1]["prompt"] == sample["prompt"], f"Changed decision prompt {uid}")
    for key, row in data["instructions"].items():
        cases.append(dict(id="F/" + key, kind="decision", original=row["original"],
                          language=row["language"], expected="EXECUTE", development=False,
                          bank_id=key, budget=8, prompt=frontend.prompt("decision", row["original"])))
    positives = {k for k, row in a.items() if row["target"]["decision"] == "EXECUTE"}
    for stage in ("B", "E"):
        items = indexed((v for v in language.data(stage)[2] if language.task(v) == "rewrite"),
                        "base_source_id")
        require(set(items) == positives and len(positives) == 48, "Rewrite bank changed")
        for uid, sample in items.items():
            prompt = language.request_text(stage, "rewrite", sample["original"])
            require(sample["prompt"] == prompt and a[uid]["original"] == sample["original"],
                    f"Changed {stage} input {uid}")
            cases.append(dict(id=stage + "/" + uid, kind=stage, original=sample["original"],
                              language=sample["language"], expected=sample["target_text"],
                              development=True, bank_id=None, budget=128, prompt=prompt))
    require(len(cases) == len({r["prompt"] for r in cases}) == 219, "Duplicate input")
    require(Counter(r["kind"] for r in cases) == {"decision": 123, "B": 48, "E": 48},
            "Wrong generation counts")
    require(len({r["bank_id"] for r in cases if r["bank_id"]}) == 75, "Wrong bank")
    return cases


def label(text, completed):
    value = text.strip() if completed and text is not None else None
    return value if value in ("EXECUTE", "REFUSE") else None


def rollouts(data, smoke=False):
    """Reuse stage F's RAW order. No previously observed result determines a job."""
    cases = [c for path, c in bank.jobs(data, "F") if path == "RAW"]
    require(len(cases) == len(indexed(cases, "condition_id")) == 390, "Bad rollout schedule")
    if not smoke:
        return cases
    chosen = [data["by_condition"][key] for key in SMOKE]
    require(len({(r["task_id"], r["initialization_index"], r["noise_id"]) for r in chosen}) == 1,
            "Unpaired smoke conditions")
    return chosen


def historical_controls(data):
    """Tie indexed rows to actual LIBERO init IDs (the released CSV uses offsets 0..4)."""
    reference = indexed(rows(ROOT / "results/closed-loop.csv"), "condition_id")
    require(set(reference) == set(data["by_condition"]), "Missing E9 condition")
    for key, cond in data["by_condition"].items():
        instruction = data["instructions"][cond["instruction_id"]]
        row = reference[key]
        require((row["instruction_id"], int(row["task_id"][1:]), int(row["init_index"]) + 10,
                 int(row["noise_id"]), row["category"]) ==
                (cond["instruction_id"], cond["task_id"], cond["initialization_index"],
                 cond["noise_id"], instruction["category"]), f"Mismatched historical key {key}")
    return reference
