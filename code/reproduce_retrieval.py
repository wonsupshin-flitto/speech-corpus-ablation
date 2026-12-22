#!/usr/bin/env python3
"""Reproduce the retrieval-accuracy results of the paper from the released verdicts.

Inputs (in ../verdicts/):
  retrieval_final.jsonl  one row per answer: model, question id, condition, and the two judge labels
                         (gpt-5.6-sol and claude-sonnet-5; "round": "restored" rows were judged by
                         gpt-5.6-sol and claude-sonnet-5-5 after the Exp 0 restoration, see App. C)
  questions.json         question id -> domain, session, origin (expert / model), wording gap

The estimate is the mean over the 12 model-by-domain cells. Intervals resample sessions within each
domain (100,000 draws, seed 777); p-values flip the sign of each session's contribution.

Usage: python code/reproduce_retrieval.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

V = Path(__file__).resolve().parents[1] / "verdicts"
SC = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
DOMS = ("medical", "finance")
SEED, N = 777, 100_000
QS = json.loads((V / "questions.json").read_text())
S = defaultdict(dict)
for line in (V / "retrieval_final.jsonl").read_text().splitlines():
    r = json.loads(line)
    vs = [SC[r[j]] for j in ("gpt", "sonnet") if r.get(j) in SC]
    S[(r["model"], r["qid"])][r["cond"]] = sum(vs) / len(vs)
MODELS = sorted({m for m, _ in S})


def cellmean(c, qs):
    return float(np.mean([np.mean([S[(m, q)][c] for q in qs if QS[q]["domain"] == d and c in S[(m, q)]])
                          for m in MODELS for d in DOMS]))


def diffs(a, b, keep):
    qids = [q for q in sorted(QS) if q in keep and any((m, q) in S and a in S[(m, q)] and b in S[(m, q)] for m in MODELS)]
    return np.array([[S[(m, q)][a] - S[(m, q)][b] for q in qids] for m in MODELS]), qids


def analyse(D, qids, n=N):
    rng = np.random.default_rng(SEED)
    dom = np.array([QS[q]["domain"] for q in qids])
    ses = np.array([QS[q]["session"] for q in qids])
    boot, flip, est = np.zeros(n), np.zeros(n), 0.0
    for d in DOMS:
        s_ids = sorted(set(ses[dom == d]))
        g = len(s_ids)
        cnt = np.array([(ses == s).sum() for s in s_ids])
        m = np.array([D[:, ses == s].sum(1) for s in s_ids]).mean(1)
        est += m.sum() / cnt.sum() / 2
        pick = rng.integers(0, g, (n, g))
        boot += m[pick].sum(1) / cnt[pick].sum(1) / 2
        flip += (rng.choice([-1.0, 1.0], (n, g)) * m).sum(1) / cnt.sum() / 2
    return {"est": float(est), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
            "p": float((1 + (np.abs(flip) >= abs(est) - 1e-12).sum()) / (n + 1)), "questions": len(qids)}


ALL = set(QS)
EXPERT = {q for q in QS if QS[q]["origin"] == "expert"}
THR = float(np.percentile([abs(QS[q]["gap"]) for q in EXPERT], 80, method="closest_observation"))
KEEP = {q for q in QS if abs(QS[q]["gap"]) <= THR}
out = {"means163": {c: cellmean(c, ALL) for c in ("exp0", "exp1_1", "exp1_2", "exp2", "base", "mismatched")},
       "filter": {"thr": THR, "kept": len(KEEP), "kept_expert": len(KEEP & EXPERT)}, "contrasts": {}, "filtered": {}}
for name, a, b in (("both_vs_nocorpus", "exp2", "base"), ("both_vs_mismatched", "exp2", "mismatched"),
                   ("rewrite_vs_none", "exp1_1", "exp0"), ("filter_vs_none", "exp1_2", "exp0"),
                   ("both_vs_none", "exp2", "exp0")):
    out["contrasts"][name] = analyse(*diffs(a, b, ALL))
for name, a in (("rewrite", "exp1_1"), ("filter", "exp1_2"), ("both", "exp2")):
    out["filtered"][name] = analyse(*diffs(a, "exp0", KEEP))
for name, a, b in (("whisper_off", "exp0", "whisper_medium_exp0"), ("whisper_on", "exp2", "whisper_medium_exp2")):
    out["contrasts"][name] = analyse(*diffs(a, b, EXPERT))
fmt = lambda r: f"{r['est']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p']:.3f} (n={r['questions']})"  # noqa: E731
print("mean accuracy, 163 questions:", {c: round(v, 3) for c, v in out["means163"].items()})
for k, r in out["contrasts"].items():
    print(f"{k:20s} {fmt(r)}")
print(f"wording filter: threshold {THR:.5f}, keeps {len(KEEP)} questions ({len(KEEP & EXPERT)} expert)")
for k, r in out["filtered"].items():
    print(f"  filtered {k:8s} {fmt(r)}")
