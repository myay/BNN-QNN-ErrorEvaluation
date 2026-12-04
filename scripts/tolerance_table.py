"""Summarize bit-error sweeps: clean accuracy and the tolerated bit error rate for given accuracy budgets.

Reads results.jsonl files written by run_master.py (classification: accuracies per bit error rate; language
models: perplexities) and prints one row per run:
  clean accuracy (or perplexity), and for every budget delta the largest bit error rate p at which the mean
  accuracy is still >= clean - delta points (language models: perplexity <= (1 + delta / 100) x clean),
  log-interpolated between the evaluated rates ("<" = already violated at the smallest p > 0,
  ">=" = still met at the largest evaluated p).

python3 scripts/tolerance_table.py <dir or results.jsonl> [...] [--deltas 0.5,1,2,5] [--markdown]
"""
from __future__ import print_function

import argparse
import glob
import json
import math
import os


def tolerated(rates, values, margin):
    """largest rate with margin(value) >= 0, interpolated linearly in log(rate) between the evaluated rates;
    returns (rate, flag) with flag -1 (violated at the smallest p > 0), 0, +1 (met up to the largest p)"""
    pts = [(r, margin(v)) for r, v in zip(rates, values) if r > 0]
    if not pts or pts[0][1] < 0:
        return (pts[0][0] if pts else float("nan")), -1
    for (r0, m0), (r1, m1) in zip(pts, pts[1:]):
        if m1 < 0:
            t = m0 / (m0 - m1)
            return math.exp(math.log(r0) + t * (math.log(r1) - math.log(r0))), 0
    return pts[-1][0], 1


def rows(path):
    files = [path] if path.endswith(".jsonl") else glob.glob(os.path.join(path, "**", "results.jsonl"), recursive=True)
    for f in sorted(files):
        for line in open(f):
            line = line.strip()
            if line:
                yield f, json.loads(line)


def fmt(p, flag):
    return ("<" if flag < 0 else ">=" if flag > 0 else "") + "{:.1e}".format(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--deltas", default="0.5,1,2,5", help="accuracy budgets in points (LM: perplexity increase in %%)")
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    deltas = [float(d) for d in a.deltas.split(",")]
    head = ["model", "type", "bits", "dataset", "clean"] + ["p_tol(d={:g})".format(d) for d in deltas]
    out = []
    for p in a.paths:
        for f, r in rows(p):
            sweep = r.get("test_error") or []
            if not sweep:
                continue
            rates = [s["perror"] for s in sweep]
            if "perplexities" in sweep[0]:
                vals = [sum(s["perplexities"]) / len(s["perplexities"]) for s in sweep]
                clean = r.get("clean_perplexity", vals[0])
                cells = [fmt(*tolerated(rates, vals, lambda v, d=d: clean * (1 + d / 100.0) - v)) for d in deltas]
                clean_s = "ppl {:.2f}".format(clean)
            else:
                vals = [sum(s["accuracies"]) / len(s["accuracies"]) for s in sweep]
                clean = vals[rates.index(0.0)] if 0.0 in rates else (r.get("epoch_test_accuracy") or [float("nan")])[-1]
                cells = [fmt(*tolerated(rates, vals, lambda v, d=d: v - (clean - d))) for d in deltas]
                clean_s = "{:.2f} %".format(clean)
            out.append([r.get("arch", r.get("model")), r.get("type"), str(r.get("bits") or "-"), r.get("dataset"),
                        clean_s] + cells)
    if a.markdown:
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for o in out:
            print("| " + " | ".join(o) + " |")
    else:
        w = [max(len(str(x)) for x in col) for col in zip(head, *out)] if out else [len(h) for h in head]
        for o in [head] + out:
            print("  ".join(str(x).ljust(n) for x, n in zip(o, w)))


if __name__ == "__main__":
    main()
