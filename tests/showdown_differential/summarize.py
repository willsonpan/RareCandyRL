#!/usr/bin/env python3
"""Tally the differences in run.py --out files by kind (numbers and Pokemon slots abstracted).

    python3 tests/showdown_differential/summarize.py /out/strict_gen3ou.jsonl [--examples 2]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict


def kind(diff: str) -> str:
    d = re.sub(r"p[12]\[\d\]", "pX[i]", diff)
    d = re.sub(r"\bp[12]\b", "pX", d)
    d = re.sub(r"\{.*\}", "{…}", d)
    d = re.sub(r"\[[^\]]*\]", "[…]", d)
    return re.sub(r"-?\d+", "N", d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--examples", type=int, default=2)
    args = ap.parse_args(argv)
    first, outcomes, examples = Counter(), Counter(), defaultdict(list)
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                outcomes[r["outcome"] + ("_tie" if r.get("tie") else "")] += 1
                if r["outcome"] == "error":
                    k = "ERROR " + r["error"][:120]
                    first[k] += 1
                    examples[k].append(r["id"])
                    continue
                if r["outcome"] != "diverged":
                    continue
                k = kind(r["diffs"][0])
                first[k] += 1
                if len(examples[k]) < args.examples:
                    examples[k].append(f"{r['id']}: {r['diffs'][0]}")
    print(json.dumps(dict(outcomes)))
    for k, n in first.most_common():
        print(f"{n:6d}  {k}")
        for ex in examples[k]:
            print(f"          e.g. {ex}")


if __name__ == "__main__":
    main()
