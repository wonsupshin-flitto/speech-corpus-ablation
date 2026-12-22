#!/usr/bin/env python3
"""아홉 비교를 세션 단위로 다시 계산한다 (논문1-1, 261221, DATA-4468).

왜 필요한가
-----------
본문 구간은 모델 6 × 도메인 2 = 12칸을 독립으로 보고 계산한다. 그런데 열두 칸은 같은
질문을 푼다. 다른 강연으로 해도 같은 결과가 나오는지 말하려면 세션을 표본 단위로 봐야 한다.

추정량은 논문과 같다(칸 평균의 평균). 바꾸는 것은 불확실성의 단위뿐이다.

    구간   도메인 안에서 세션을 복원 추출. 질문·모델은 세션을 따라간다 (백분위)
    p      세션마다 두 조건의 이름을 함께 뒤바꾸는 검정 (양측)
    보조   세션 군집 t, 모델까지 함께 다시 뽑기, 질문 평균 추정량
    검산   12칸 재표집, 부록의 세션 구간(질문 평균) 재현

사용:
    python3 scripts/rag/session_level.py            # 결과 JSON 과 표
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from primary_analysis import R, SC, SESOI, THR, grams, load_corpus  # noqa: E402

OUT = R / "261221_session_level_reanalysis"
N = 100_000
SEED = 777
DOMS = ("medical", "finance")
ALPHA = 0.05 / 9
THRESHOLDS = (0.04, 0.06, 0.08, THR, 0.14, 0.18, 0.25, 0.40, None)
PROV = json.loads((R / "260828_recall/provenance.json").read_text(encoding="utf-8"))
QS = {q["id"]: q for q in map(json.loads, (R / "260828_question_expansion/endpoint_qa_163.jsonl")
                             .read_text(encoding="utf-8").split("\n")[:-1])}


def overlap_gap():
    """질문별 정답-코퍼스 표현 겹침 차 (exp2 − exp0). primary_analysis 와 같은 식."""
    out = {}
    by = {(c, d): defaultdict(set) for c in ("exp0", "exp2") for d in DOMS}
    for (c, d), sess in by.items():
        for u, a in load_corpus(c, d):
            for s in PROV[f"{c}_{d}"].get(u.strip()) or []:
                sess[s] |= grams(u + " " + a)
    for qid, q in QS.items():
        g, s, d = grams(q["gold"]), str(q["si_seq"]), q["domain"]
        out[qid] = len(g & by[("exp2", d)][s]) / len(g) - len(g & by[("exp0", d)][s]) / len(g)
    return out


def scores(judges=("gpt", "sonnet")):
    """(모델, 질문) -> {조건: 점수}"""
    out = defaultdict(dict)
    for run in ("260827_rag_ablation", "260828_rag_expand"):
        cmap = json.loads((R / run / "judge_inputs/correctness_map.json").read_text())
        js = [json.loads((R / run / f"scores/corr_{j}.json").read_text()) for j in judges]
        for jid, c in cmap.items():
            vs = [SC[j[jid]] for j in js if j.get(jid) in SC]
            if vs:
                out[(c["model"], c["qid"])][c["cond"]] = sum(vs) / len(vs)
    return out


def diffs(S, a, b, keep):
    """모델 × 질문 차이 행렬과 질문 목록. 빠진 칸이 있으면 멈춘다."""
    qids = [q for q in sorted(QS) if q in keep and any((m, q) in S and a in S[(m, q)] and b in S[(m, q)]
                                                      for m, _ in S)]
    models = sorted({m for m, _ in S})
    D = np.array([[S[(m, q)][a] - S[(m, q)][b] for q in qids] for m in models])
    return D, qids, models


def analyse(D, qids, n=N, two_way=False):
    """세션 단위 추론. D 는 모델 × 질문."""
    rng = np.random.default_rng(SEED)
    dom = np.array([QS[q]["domain"] for q in qids])
    ses = np.array([str(QS[q]["si_seq"]) for q in qids])
    boot = np.zeros(n)
    flip = np.zeros(n)
    est = var = 0.0
    G = 0
    midx = rng.integers(0, len(D), (n, len(D))) if two_way else None
    for d in DOMS:
        s_ids = sorted(set(ses[dom == d]))
        g = len(s_ids)
        cnt = np.array([(ses == s).sum() for s in s_ids])
        tot = np.array([D[:, ses == s].sum(1) for s in s_ids])       # 세션 × 모델
        m = tot.mean(1)
        mu = m.sum() / cnt.sum()
        est += mu / 2
        u = (m - mu * cnt) / cnt.sum() / 2
        var += g / (g - 1) * (u ** 2).sum()
        G += g
        pick = rng.integers(0, g, (n, g))
        num = m[pick] if not two_way else np.take_along_axis(
            tot[pick].reshape(n, g, -1), np.repeat(midx[:, None, :], g, 1), 2).mean(2)
        boot += num.sum(1) / cnt[pick].sum(1) / 2
        flip += (rng.choice([-1.0, 1.0], (n, g)) * m).sum(1) / cnt.sum() / 2
    q = lambda p: float(np.quantile(boot, p))
    se = var ** 0.5
    return {"est": float(est), "sessions": G, "questions": len(qids),
            "ci95": [q(.025), q(.975)], "ci90": [q(.05), q(.95)],
            "p": float((1 + (np.abs(flip) >= abs(est) - 1e-12).sum()) / (n + 1)),
            "p_cluster_t": float(2 * stats.t.sf(abs(est / se), G - 2)), "se": float(se)}


def question_mean_check(D, qids):
    """부록 표의 세션 구간 재현용: 질문 평균, 도메인 층화 없이 39세션."""
    rng = np.random.default_rng(SEED)
    ses = np.array([str(QS[q]["si_seq"]) for q in qids])
    ids = sorted(set(ses))
    m = np.array([D[:, ses == s].mean(0).sum() for s in ids])
    c = np.array([(ses == s).sum() for s in ids])
    pick = rng.integers(0, len(ids), (N, len(ids)))
    b = m[pick].sum(1) / c[pick].sum(1)
    return [float(D.mean()), *map(float, np.quantile(b, [.025, .975]))]


def cell_check(D, qids):
    """12칸 재표집 백분위 구간 (논문이 적은 방법)."""
    rng = np.random.default_rng(SEED)
    dom = np.array([QS[q]["domain"] for q in qids])
    cells = np.concatenate([D[:, dom == d].mean(1) for d in DOMS])
    b = cells[rng.integers(0, len(cells), (N, len(cells)))].mean(1)
    return [float(cells.mean()), *map(float, np.quantile(b, [.025, .975]))]


def novelty():
    """조건별 {세션: [두 모델 다 못 맞힌 쌍 수, 쌍 수]}. aggregate_novelty_cross 와 같은 판정."""
    old_d, new_d = R / "260827_novelty_closedbook", R / "260906_novelty_cross"

    def load(files, mp):
        out = {}
        for f in files:
            rows = json.load(open(f, encoding="utf-8"))
            rows = [{"jid": k, **v} for k, v in rows.items()] if isinstance(rows, dict) else rows
            for r in rows:
                if r.get("jid") in mp:
                    c = mp[r["jid"]]
                    out[(c["qid"], c["cond"], c["domain"], c["idx"])] = r
        return out

    om, nm = (json.load(open(d / "judge_inputs/novelty_map.json")) for d in (old_d, new_d))
    o = load([old_d / "scores/nov_gpt.json"], om)
    n = load(sorted(glob.glob(str(new_d / "scored/*.json"))) +
             sorted(glob.glob(str(new_d / "scored_small/*.json"))), nm)
    qmap = json.load(open(new_d / "question_map.json", encoding="utf-8"))
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    miss = 0
    for k in set(o) & set(n):
        qid, cond, dom, _ = k
        s = PROV[f"{cond}_{dom}"].get(qmap[qid].strip())
        if not s:
            miss += 1
            continue
        hit = all(bool(x[a]) for x in (o[k], n[k]) for a in ("novel", "grounded", "correct"))
        out[cond][(dom, s[0])][0] += hit
        out[cond][(dom, s[0])][1] += 1
    return out, miss


def novelty_contrast(T, a, b):
    """쌍 비율의 차. 세션을 두 코퍼스에서 함께 뽑고, 검정은 세션마다 두 코퍼스 이름을 바꾼다."""
    rng = np.random.default_rng(SEED)
    keys = sorted(set(T[a]) | set(T[b]))
    A, B = (np.array([T[c].get(k, [0, 0]) for k in keys], float) for c in (a, b))
    diff = lambda x, y: x[..., 0].sum(-1) / x[..., 1].sum(-1) - y[..., 0].sum(-1) / y[..., 1].sum(-1)
    est = float(diff(A, B))
    strata = [np.array([i for i, k in enumerate(keys) if k[0] == d]) for d in DOMS]
    n = N // 5
    pick = np.concatenate([s[rng.integers(0, len(s), (n, len(s)))] for s in strata], 1)
    bt = diff(A[pick], B[pick])
    sw = rng.random((n, len(keys), 1)) < .5
    fl = diff(np.where(sw, B, A), np.where(sw, A, B))
    return {"est": est, "sessions": len(keys), "pairs": [int(A[:, 1].sum()), int(B[:, 1].sum())],
            "ci95": [float(x) for x in np.quantile(bt, [.025, .975])],
            "ci90": [float(x) for x in np.quantile(bt, [.05, .95])],
            "p": float((1 + (np.abs(fl) >= abs(est) - 1e-12).sum()) / (n + 1))}


def main():
    OUT.mkdir(exist_ok=True)
    gap = overlap_gap()
    keep = {q for q, v in gap.items() if abs(v) <= THR}
    assert len(keep) == 115, len(keep)
    expert = {q for q in keep if QS[q]["origin"] == "base43"}
    S = scores()
    res = {"n_resample": N, "seed": SEED, "alpha_bonferroni": ALPHA, "sesoi": SESOI}

    res["contrasts"] = {}
    for name, a, b, k in (("both_vs_nocorpus", "exp2", "base", keep),
                          ("both_vs_mismatched", "exp2", "mismatched", keep),
                          ("rewrite_vs_none", "exp1_1", "exp0", keep),
                          ("filter_vs_none", "exp1_2", "exp0", keep),
                          ("both_vs_none", "exp2", "exp0", keep),
                          ("whisper_off", "exp0", "whisper_medium_exp0", expert),
                          ("whisper_on", "exp2", "whisper_medium_exp2", expert),
                          ("both_vs_filter", "exp2", "exp1_2", keep),
                          ("both_vs_rewrite", "exp2", "exp1_1", keep)):
        D, qids, _ = diffs(S, a, b, k)
        res["contrasts"][name] = {**analyse(D, qids), "cells": cell_check(D, qids),
                                  "question_mean": question_mean_check(D, qids),
                                  "two_way": {x: v for x, v in analyse(D, qids, 20_000, True).items()
                                              if x.startswith("ci")}}

    T, miss = novelty()
    res["novelty_unmapped_pairs"] = miss
    res["novelty"] = {"filter_vs_none": novelty_contrast(T, "exp1_2", "exp0"),
                      "both_vs_rewrite": novelty_contrast(T, "exp2", "exp1_1")}

    res["thresholds"] = {}
    for t in THRESHOLDS:
        k = {q for q, v in gap.items() if t is None or abs(v) <= t}
        res["thresholds"][str(t)] = {n: analyse(*diffs(S, a, "exp0", k)[:2])
                                     for n, a in (("rewrite", "exp1_1"), ("both", "exp2"))}
    res["by_judge"] = {j: {n: analyse(*diffs(scores((j,)), a, "exp0", keep)[:2])
                           for n, a in (("rewrite", "exp1_1"), ("filter", "exp1_2"), ("both", "exp2"))}
                       for j in ("gpt", "sonnet")}

    # 세션별 효과가 다른 혼합효과 모형에 넣을 질문별 차이
    rows = []
    for n, a in (("rewrite", "exp1_1"), ("filter", "exp1_2"), ("both", "exp2")):
        D, qids, models = diffs(S, a, "exp0", keep)
        rows += [{"contrast": n, "qid": q, "session": str(QS[q]["si_seq"]), "domain": QS[q]["domain"],
                  "model": m, "diff": D[i, j]} for i, m in enumerate(models) for j, q in enumerate(qids)]
    (OUT / "diffs.json").write_text(json.dumps(rows))
    (OUT / "session_level.json").write_text(json.dumps(res, indent=1))

    f = lambda c: f"[{c[0]:+.4f}, {c[1]:+.4f}]"
    for n, r in res["contrasts"].items():
        print(f"{n:20} {r['est']:+.4f} 95{f(r['ci95'])} 90{f(r['ci90'])} p={r['p']:.5f} t={r['p_cluster_t']:.5f}"
              f" | 칸{f(r['cells'][1:])} | 질문평균 {r['question_mean'][0]:+.4f}{f(r['question_mean'][1:])}"
              f" | 모델도{f(r['two_way']['ci95'])} s{r['sessions']} q{r['questions']}")
    print("신규성 매핑 실패", miss)
    for n, r in res["novelty"].items():
        print(f"novelty {n:18} {r['est']*100:+.2f}pp 95[{r['ci95'][0]*100:+.2f},{r['ci95'][1]*100:+.2f}] p={r['p']:.4f}"
              f" s{r['sessions']} 쌍{r['pairs']}")
    for t, d in res["thresholds"].items():
        print(f"문턱 {t:6} q{d['both']['questions']:>4} " + " | ".join(
            f"{n} {r['est']:+.4f} 95{f(r['ci95'])} 90{f(r['ci90'])} p={r['p']:.4f}" for n, r in d.items()))
    for j, d in res["by_judge"].items():
        print(j, " | ".join(f"{n} {r['est']:+.4f} 90{f(r['ci90'])} 95{f(r['ci95'])} p={r['p']:.4f}" for n, r in d.items()))


if __name__ == "__main__":
    main()
