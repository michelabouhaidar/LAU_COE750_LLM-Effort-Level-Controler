#!/usr/bin/env python
"""Check the AMC / AIME question files of generation_amc23/data/ (writes nothing).

The recorded set is amc23.jsonl: 219 competition questions with integer answers (40 AMC 2023,
17 other AMC 2022-2023, 162 AIME 1983-2024; sources and filters in GENERATION-DOC section 5), split
by question into amc23_train.jsonl (131), amc23_val.jsonl (44) and amc23_test.jsonl (44), each split
with the same AMC / AIME mix (seed 2026). The files are kept with the data and never rewritten.

Checks: the counts, no question in two splits, the splits together = amc23.jsonl, a reference answer
on every question, and the AMC / AIME mix of each split.

Every row: question_id, set, question, reference (the answer string), level (empty), subject ("amc" / "aime").

Run:  ~/.venvs/vllm/bin/python generation_amc23/src/prepare_amc23.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths_amc23 import DATA  # noqa: E402

EXPECTED = {"train": 131, "val": 44, "test": 44}
MIX = {"train": {"amc": 35, "aime": 96}, "val": {"amc": 11, "aime": 33}, "test": {"amc": 11, "aime": 33}}


def read(name):
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: the AMC / AIME question files belong to the data folder.")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    allq = read("amc23")
    if len(allq) != sum(EXPECTED.values()):
        raise SystemExit(f"amc23.jsonl has {len(allq)} questions, expected {sum(EXPECTED.values())}.")
    if any(not str(q["reference"]).strip() for q in allq):
        raise SystemExit("amc23.jsonl: a reference answer is missing.")
    seen = {}
    for split, n in EXPECTED.items():
        rows = read(f"amc23_{split}")
        mix = dict(Counter(q["subject"] for q in rows))
        if len(rows) != n or mix != MIX[split]:
            raise SystemExit(f"amc23_{split}.jsonl: {len(rows)} questions {mix}, expected {n} {MIX[split]}.")
        for q in rows:
            if q["question_id"] in seen:
                raise SystemExit(f"{q['question_id']} is in {seen[q['question_id']]} and {split}.")
            seen[q["question_id"]] = split
        print(f"amc23_{split}: {n} questions ({mix['amc']} AMC, {mix['aime']} AIME)")
    if set(seen) != {q["question_id"] for q in allq}:
        raise SystemExit("the three splits are not exactly the questions of amc23.jsonl.")
    print("OK: 219 questions, three disjoint splits, every question in one split.")


if __name__ == "__main__":
    main()
