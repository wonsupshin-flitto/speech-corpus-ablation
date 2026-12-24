#!/usr/bin/env python3
"""Reproduce the continued-pretraining results of the paper from the released verdicts.

Inputs (in ../verdicts/):
  cpt_coverage_final.jsonl  one row per closed-book answer: round, question id, model, and the per-core-fact
                            labels of the two judges (claude-sonnet-5-5 and gpt-5.6-sol; 1 = the answer states
                            the fact). model is "base" (Qwen3-4B-Base before training) or
                            "{corpus}_{domain}_s{seed}_ep{epoch}" for a model trained on that corpus.
                            Rounds: "gate" (base model and the first Exp 2 runs), "epoch" (Exp 2 seed 1338 at
                            5 and 10 epochs), "main" (all 24 runs at 5 epochs), "ep20" (all 24 runs at 20 epochs).
  questions.json            question id -> domain, session, origin, wording gap

Closed-book coverage of an answer is the share of its question's core facts that the answer states, averaged
over the two judges. Each model answers the questions of its own domain. An estimate averages the two domains.
Intervals resample sessions within each domain and seeds within each cell (10,000 draws, seed 777).

Usage: python code/reproduce_cpt.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parents[1] / "verdicts"
J = ("sonnet", "gpt")
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")
DOMS = ("medical", "finance")
SEEDS = (1337, 1338, 1339)
CONTRASTS = {"rewrite_only": ("exp1_1", "exp0"), "filter_only": ("exp1_2", "exp0"),
             "both": ("exp2", "exp0"), "both_minus_filter": ("exp2", "exp1_2")}
B = 10_000

Q = json.loads((V / "questions.json").read_text())
FILT = {k for k, v in Q.items() if abs(v["gap"]) <= 0.1053}
LAB = defaultdict(dict)  # round -> (qid, model) -> {judge: [0/1, ...]}
for line in (V / "cpt_coverage_final.jsonl").read_text().splitlines():
    r = json.loads(line)
    LAB[r["round"]][(r["qid"], r["model"])] = {j: r[j] for j in J}


def cov(rnd, qid, model, j):
    x = LAB[rnd][(qid, model)][j]
    return sum(x) / len(x)


def run(rnd, ep, qset):
    sc = lambda k, name: np.mean([cov(rnd, k, name, j) for j in J])  # noqa: E731
    out, base, keys = {}, {}, {}
    for d in DOMS:
        keys[d] = sorted(k for k in qset if Q[k]["domain"] == d)
        for c in CONDS:
            out[(c, d)] = np.array([[sc(k, f"{c}_{d}_s{s}_ep{ep}") for k in keys[d]] for s in SEEDS])
        base[d] = np.array([np.mean([cov("gate", k, "base", j) for j in J]) for k in keys[d]])
    rng = np.random.default_rng(777)
    cell, bb = {}, {}
    for d in DOMS:
        sess = sorted({Q[k]["session"] for k in keys[d]})
        pos = {s: [i for i, k in enumerate(keys[d]) if Q[k]["session"] == s] for s in sess}
        W = np.zeros((B, len(keys[d])))
        pick = rng.integers(0, len(sess), (B, len(sess)))
        for si, s in enumerate(sess):
            cnt = (pick == si).sum(1)
            for i in pos[s]:
                W[:, i] += cnt
        for c in CONDS:
            M = out[(c, d)][rng.integers(0, len(SEEDS), (B, len(SEEDS)))].mean(1)
            cell[(c, d)] = (W * M).sum(1) / W.sum(1)
        bb[d] = (W * base[d]).sum(1) / W.sum(1)
    avg = lambda f: np.mean([f(d) for d in DOMS], axis=0)  # noqa: E731
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    pc = {(c, d): float(out[(c, d)].mean()) for c in CONDS for d in DOMS}
    pb = {d: float(base[d].mean()) for d in DOMS}
    r = {"base": float(avg(lambda d: pb[d])),
         "levels": {c: float(avg(lambda d: pc[(c, d)])) for c in CONDS},
         "gain_vs_base": {c: {"est": float(avg(lambda d: pc[(c, d)] - pb[d])),
                              "ci": ci(avg(lambda d: cell[(c, d)] - bb[d]))} for c in CONDS},
         "contrasts": {n: {"est": float(avg(lambda d: pc[(a, d)] - pc[(b, d)])),
                           "ci": ci(avg(lambda d: cell[(a, d)] - cell[(b, d)]))} for n, (a, b) in CONTRASTS.items()}}
    m = [out[(c, d)].mean(1) for c in CONDS for d in DOMS]
    r["seed_sd"] = float((sum(((x - x.mean()) ** 2).sum() for x in m) / sum(len(x) - 1 for x in m)) ** 0.5)
    return r


def checkpoint_spread():
    """Mean absolute difference between Exp 2 seeds 1337 and 1338, over judges and domains, 118 questions."""
    level = {}
    for j in J:
        for d in DOMS:
            qs = sorted(k for k in FILT if Q[k]["domain"] == d)
            for e in (5, 10, 20):
                for s in (1337, 1338):
                    rnd = "epoch" if (s == 1338 and e in (5, 10)) else "gate"
                    level[(j, d, e, s)] = float(np.mean([cov(rnd, k, f"exp2_{d}_s{s}_ep{e}", j) for k in qs]))
    return {e: float(np.mean([abs(level[(j, d, e, 1337)] - level[(j, d, e, 1338)]) for j in J for d in DOMS]))
            for e in (5, 10, 20)}


if __name__ == "__main__":
    f = lambda x: round(x, 3)  # noqa: E731
    print("checkpoint spread", {e: f(v) for e, v in checkpoint_spread().items()})
    for rnd, ep in (("main", 5), ("ep20", 20)):
        for name, qset in (("163", set(Q)), ("118", FILT)):
            r = run(rnd, ep, qset)
            print(f"\n{ep} epochs, {name} questions: base {f(r['base'])}, seed s.d. {f(r['seed_sd'])}")
            print("  coverage", {c: f(v) for c, v in r["levels"].items()})
            print("  gain over base", {c: (f(v["est"]), [f(x) for x in v["ci"]]) for c, v in r["gain_vs_base"].items()})
            print("  stage contrasts", {c: (f(v["est"]), [f(x) for x in v["ci"]]) for c, v in r["contrasts"].items()})
