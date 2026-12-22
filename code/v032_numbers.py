#!/usr/bin/env python3
"""원고 v0.3.2 의 검색·코퍼스·표현 필터·신규성 수치를 새 Exp 0 으로 한 번에 낸다 (논문1-1, 261222, DATA-4468).

새 Exp 0 = 옛 Exp 0 + 되돌린 152쌍(261221_exp0_rebuild). 주 표본은 163문항 전체, 표현 필터는 민감도.

채점: 검색 결과가 바뀐 29문항은 모든 조건을 새로 채점한 값(gpt-5.6-sol + claude-sonnet-5-5)을 쓰고, 나머지 134문항은
옛 채점(gpt-5.6-sol + claude-sonnet-5)을 쓴다. 한 문항 안의 조건은 늘 같은 판정자가 채점한다.

    uv run --no-project --python 3.12 --with numpy,scipy python scripts/rag/v032_numbers.py
출력: report/261222_v032_update/numbers.json, diffs163.json (session_mixed.py 입력)
"""
import glob
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import session_level as sl  # noqa: E402
from primary_analysis import grams, load_corpus  # noqa: E402
from session_level import DOMS, PROV, QS, R, SC, SEED, analyse, cell_check, diffs, scores  # noqa: E402

OUT = R / "261222_v032_update"
# 산출 위치. v0.3.3: NUM_OUT=261222_v033_update THR_EXACT=1 (v0.3.2 의 numbers.json 은 동결본 근거라 덮지 않는다)
DST = R / __import__("os").environ.get("NUM_OUT", "261222_v032_update")
DST.mkdir(exist_ok=True)
REB = R / "261221_exp0_rebuild"
DROP = json.loads((REB / "dropped_pairs.json").read_text(encoding="utf-8"))
CTX = json.loads((REB / "contexts.json").read_text(encoding="utf-8"))
CHG = set(CTX)
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")
EXPERT = {q for q in QS if QS[q]["origin"] == "base43"}
ALL = set(QS)
N = 100_000
res = {}


def parse(p):
    s = Path(p).read_text(encoding="utf-8").strip().removeprefix("```json").removesuffix("```")
    return json.loads(s)


# ── 채점 표 ────────────────────────────────────────────────────────────
def new_labels():
    """(모델, 문항, 조건) -> {판정자: 라벨}. 29문항의 모든 조건"""
    out = defaultdict(dict)
    for mpf, pat in ((REB / "judge_map.json", REB / "judge/{j}/batch_*.json"),
                     (OUT / "corr/map.json", OUT / "corr/{j}/part_*.json"),
                     (OUT / "corr2/map.json", OUT / "corr2/{j}/part_*.json")):
        mp = json.loads(mpf.read_text())
        for j in ("gpt", "sonnet"):
            V = {x["jid"]: x["verdict"] for p in sorted(glob.glob(str(pat).format(j=j))) for x in parse(p)}
            assert set(V) == set(mp), (mpf, j, len(V), len(mp))
            for jid, c in mp.items():
                if c["cond"] in ("exp0", "exp0_old"):        # 옛 Exp 0 답(저장본·재생성)은 쓰지 않는다
                    continue
                out[(c["model"], c["qid"], {"exp0_new": "exp0"}.get(c["cond"], c["cond"]))][j] = V[jid]
    return out


def old_labels():
    out = defaultdict(dict)
    for run in ("260827_rag_ablation", "260828_rag_expand"):
        cmap = json.loads((R / run / "judge_inputs/correctness_map.json").read_text())
        for j in ("gpt", "sonnet"):
            V = json.loads((R / run / f"scores/corr_{j}.json").read_text())
            for jid, c in cmap.items():
                if V.get(jid) in SC:
                    out[(c["model"], c["qid"], c["cond"])][j] = V[jid]
    return out


NEW, OLD = new_labels(), old_labels()


def labels(m, q, c):
    return NEW[(m, q, c)] if q in CHG else OLD[(m, q, c)]


def table(js=("gpt", "sonnet")):
    S = defaultdict(dict)
    for (m, q, c), v in OLD.items():
        L = labels(m, q, c) if (q not in CHG or (m, q, c) in NEW) else None
        if L is None:
            continue
        vs = [SC[L[j]] for j in js if j in L]
        if vs:
            S[(m, q)][c] = sum(vs) / len(vs)
    for (m, q, c), L in NEW.items():                        # 새 Exp 0 이 옛 표에 없는 조건 이름일 때도 채운다
        S[(m, q)][c] = sum(SC[L[j]] for j in js) / len(js)
    for q in CHG:                                           # 29문항은 옛 조건이 하나도 남지 않았는지 확인
        for m in {k[0] for k in S}:
            assert all((m, q, c) in NEW for c in S[(m, q)]), (m, q)
    return S


S = table()
MODELS = sorted({k[0] for k in S})


def cellmean(c, qs):
    return float(np.mean([np.mean([S[(m, q)][c] for q in qs if QS[q]["domain"] == d and c in S[(m, q)]])
                          for m in MODELS for d in DOMS]))


def run(name, a, b, qs, T=None, n=N):
    D, qids, _ = diffs(T or S, a, b, qs)
    r = analyse(D, qids, n)
    r["cells_pos"] = int(sum(np.mean(D[i, [k for k, q in enumerate(qids) if QS[q]["domain"] == d]]) > 0
                             for i in range(len(D)) for d in DOMS))
    res.setdefault("contrasts", {})[name] = r
    return D, qids


# ── 1. 코퍼스 통계 ──────────────────────────────────────────────────────
def corpus(c, d):
    base = [(u, a) for u, a in load_corpus(c, d)]
    return base + [(p["question"].strip(), p["answer"].strip()) for p in DROP if p["domain"] == d] if c == "exp0" else base


CORP = {(c, d): corpus(c, d) for c in CONDS for d in DOMS}
PROV2 = {k: dict(v) for k, v in PROV.items()}
for p in DROP:
    PROV2[f"exp0_{p['domain']}"].setdefault(p["question"].strip(), [p["session"]])
cnt = {c: sum(len(CORP[(c, d)]) for d in DOMS) for c in CONDS}
res["corpus"] = {"pairs": cnt, "total": sum(cnt.values()),
                 "distinct_questions": len({u for k, v in CORP.items() for u, _ in v}),
                 "distinct_questions_by_domain": len({(k[1], u) for k, v in CORP.items() for u, _ in v}),
                 "mean_answer_len": {c: float(np.mean([len(a) for d in DOMS for _, a in CORP[(c, d)]])) for c in CONDS}}
q0 = {(d, u) for d in DOMS for u, _ in CORP[("exp0", d)]}
res["corpus"]["exp1_1_q_in_exp0_pct"] = 100 * float(np.mean([(d, u) in q0 for d in DOMS for u, _ in CORP[("exp1_1", d)]]))
qb = defaultdict(set)
for d in DOMS:
    for u, a in CORP[("exp1_2", d)]:
        qb[(d, u)].add(a)
st = Counter()
for d in DOMS:
    for u, a in CORP[("exp0", d)]:
        st["absent" if (d, u) not in qb else "same" if a in qb[(d, u)] else "diff"] += 1
lab = Counter(x["label"] for x in parse(OUT / "phase2_pairs/sonnet/labels.json"))
assert sum(lab.values()) == st["diff"], (lab, st)
n0 = cnt["exp0"]
res["phase2_table_0_to_12"] = {"n": n0, "unchanged": 100 * st["same"] / n0, "absent": 100 * st["absent"] / n0,
                               **{k: 100 * v / n0 for k, v in lab.items()}}
# Phase 2 가 다시 쓴 쌍(raw status = refined)의 비율과 검색된 쌍 중 비율
refined = set()
for f in glob.glob("paper_works/1.expert_qa/data/raw/*/*/exp1_2_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") == "refined":
            refined.add((r["question"].strip(), r["answer"].strip()))
TOP = json.loads((R / "261029_evidence_decomposition/retrieval_top.json").read_text())
c12 = [(u, a) in refined for d in DOMS for u, a in CORP[("exp1_2", d)]]
ret12 = [(CORP[("exp1_2", d)][j][0], CORP[("exp1_2", d)][j][1]) in refined
         for d in DOMS for r in TOP[f"exp1_2_{d}"] for j in r["top_idx"][:3]]
res["phase2_refined"] = {"corpus_pct": 100 * float(np.mean(c12)), "retrieved163_pct": 100 * float(np.mean(ret12))}


# ── 2. 새 Exp 0 검색 결과(세 쌍) ─────────────────────────────────────────
def top3(c, q):
    """(질문, 답) 세 쌍과 각 쌍의 세션 목록"""
    d = QS[q]["domain"]
    if c == "exp0" and q in CHG:
        out = []
        for x in CTX[q]["new"]:
            if x["from"] == "drop":
                p = DROP[x["idx"]]
                out.append(((p["question"].strip(), p["answer"].strip()), [p["session"]]))
            else:
                u, a = CORP[("exp0", d)][x["idx"]]
                out.append(((u, a), PROV2[f"exp0_{d}"].get(u.strip()) or []))
        return out
    r = next(r for r in TOP[f"{c}_{d}"] if r["qid"] == q)
    return [(CORP[(c, d)][j], PROV2[f"{c}_{d}"].get(CORP[(c, d)][j][0].strip()) or []) for j in r["top_idx"][:3]]


T3 = {(c, q): top3(c, q) for c in CONDS for q in QS}
HIT = {(c, q): float(any(str(QS[q]["si_seq"]) in map(str, s) for _, s in T3[(c, q)])) for (c, q) in T3}
rec = json.loads((R / "260828_recall/recall3.json").read_text())
bad = sum(HIT[(k.rsplit("_", 1)[0], r["qid"])] != float(r["hit_at_k"]) for k, v in rec.items() for r in v
          if k.rsplit("_", 1)[0] in CONDS and not (k.startswith("exp0") and r["qid"] in CHG))
assert bad == 0, bad                                        # 바뀌지 않은 자리는 옛 재현율과 같아야 한다


# ── 3. 표현 필터 (새 Exp 0) ─────────────────────────────────────────────
def gap_with(exp0_corpus_key):
    by = {(c, d): defaultdict(set) for c in ("exp0", "exp2") for d in DOMS}
    for (c, d), sess in by.items():
        src = CORP[(c, d)] if exp0_corpus_key == "new" or c == "exp2" else load_corpus(c, d)
        prov = PROV2 if exp0_corpus_key == "new" else PROV
        for u, a in src:
            for s in prov[f"{c}_{d}"].get(u.strip()) or []:
                sess[s] |= grams(u + " " + a)
    out = {}
    for qid, q in QS.items():
        g, s, d = grams(q["gold"]), str(q["si_seq"]), q["domain"]
        out[qid] = len(g & by[("exp2", d)][s]) / len(g) - len(g & by[("exp0", d)][s]) / len(g)
    return out


def thr80(gap):
    return float(np.percentile([abs(gap[q]) for q in EXPERT], 80, method="closest_observation"))  # 옛 0.109 를 재현하는 방식


g_old, GAP = gap_with("old"), gap_with("new")
assert abs(thr80(g_old) - 0.109) < 0.0006, thr80(g_old)    # 옛 문턱 재현
THR = thr80(GAP) if __import__("os").environ.get("THR_EXACT") else round(thr80(GAP), 3)  # v0.3.3: 반올림하면 80분위 문항이 빠진다
KEEP = {q for q in QS if abs(GAP[q]) <= THR}
res["filter"] = {"thr": THR, "thr_old_check": thr80(g_old), "kept": len(KEEP), "kept_expert": len(KEEP & EXPERT),
                 "kept_model": len(KEEP - EXPERT), "mean_gap_all": float(np.mean(list(GAP.values()))),
                 "mean_gap_kept": float(np.mean([GAP[q] for q in KEEP])),
                 "mean_gap_removed": float(np.mean([GAP[q] for q in ALL - KEEP])),
                 "removed_toward_refined": sum(GAP[q] > 0 for q in ALL - KEEP)}

# ── 4. 검색 정확도 ─────────────────────────────────────────────────────
res["means163"] = {c: cellmean(c, ALL) for c in CONDS + ("base", "mismatched")}
res["means_keep"] = {c: cellmean(c, KEEP) for c in CONDS + ("base", "mismatched")}
res["means43"] = {c: cellmean(c, EXPERT) for c in CONDS + ("whisper_medium_exp0", "whisper_medium_exp2")}
run("both_vs_nocorpus", "exp2", "base", ALL)
run("both_vs_mismatched", "exp2", "mismatched", ALL)
Dr, qids = run("rewrite_vs_none", "exp1_1", "exp0", ALL)
Df, _ = run("filter_vs_none", "exp1_2", "exp0", ALL)
Db, _ = run("both_vs_none", "exp2", "exp0", ALL)
run("both_vs_filter", "exp2", "exp1_2", ALL)
run("both_vs_rewrite", "exp2", "exp1_1", ALL)
res["contrasts"]["interaction"] = analyse(Db - Dr - Df, qids, N)
for tag, k in (("43", EXPERT), ("keep_expert", KEEP & EXPERT)):
    off, q_, _ = diffs(S, "exp0", "whisper_medium_exp0", k)
    on = diffs(S, "exp2", "whisper_medium_exp2", k)[0]
    res["contrasts"][f"whisper_off_{tag}"] = analyse(off, q_, N)
    res["contrasts"][f"whisper_on_{tag}"] = analyse(on, q_, N)
    res["contrasts"][f"whisper_offminuson_{tag}"] = analyse(off - on, q_, N)
    res["contrasts"][f"whisper_off_{tag}"]["cells_pos"] = int(sum(off[i][[QS[x]["domain"] == d for x in q_]].mean() > 0 for i in range(len(off)) for d in DOMS))
    res["contrasts"][f"whisper_on_{tag}"]["cells_pos"] = int(sum(on[i][[QS[x]["domain"] == d for x in q_]].mean() > 0 for i in range(len(on)) for d in DOMS))
    res["contrasts"][f"whisper_off_{tag}"]["sessions_n"] = len({QS[x]["si_seq"] for x in q_})
for c, n in (("exp1_1", "rewrite"), ("exp1_2", "filter"), ("exp2", "both")):
    res["contrasts"][f"{n}_keep"] = analyse(*diffs(S, c, "exp0", KEEP)[:2], N)
    res["contrasts"][f"{n}_vs_none"]["cells"] = cell_check(*diffs(S, c, "exp0", ALL)[:2])
res["sens"] = {}
for t in (0.04, 0.06, 0.08, THR, 0.14, 0.18, 0.25, 0.40, None):
    k = {q for q in QS if t is None or abs(GAP[q]) <= t}
    res["sens"][str(t)] = {"n": len(k), **{n: analyse(*diffs(S, c, "exp0", k)[:2], N)
                                           for c, n in (("exp1_1", "rewrite"), ("exp1_2", "filter"), ("exp2", "both"))}}
res["by_judge"] = {j: {n: analyse(*diffs(table((j,)), c, "exp0", ALL)[:2], 20_000)
                       for c, n in (("exp1_1", "rewrite"), ("exp1_2", "filter"), ("exp2", "both"))} for j in ("gpt", "sonnet")}

# 혼합효과 (세션마다 단계 효과가 다름) — session_mixed.py 그대로
rows = []
for n, D in (("rewrite", Dr), ("filter", Df), ("both", Db)):
    rows += [{"contrast": n, "qid": q, "session": str(QS[q]["si_seq"]), "domain": QS[q]["domain"], "model": m, "diff": float(D[i, j])}
             for i, m in enumerate(MODELS) for j, q in enumerate(qids)]
(DST / "diffs163.json").write_text(json.dumps(rows))
subprocess.run([sys.executable, "scripts/rag/session_mixed.py", str(DST / "diffs163.json")], check=True, capture_output=True)
res["mixed"] = json.loads((DST / "mixed163.json").read_text())

# 칸 사이 분산: Exp 2 − Exp 0 칸 평균의 관측 분산 대 칸 안 분산/문항 수
cells, within = [], []
for i in range(len(MODELS)):
    for d in DOMS:
        x = Db[i, [k for k, q in enumerate(qids) if QS[q]["domain"] == d]]
        cells.append(x.mean())
        within.append(x.var(ddof=1) / len(x))
res["cell_var"] = {"observed": float(np.var(cells, ddof=1)), "within_over_n": float(np.mean(within)),
                   "between": float(max(0.0, np.var(cells, ddof=1) - np.mean(within)))}

# 판정자 일치: 주 분석 뒤의 답(163문항 × 6조건 + 전문가 43문항 × Whisper 2조건) × 6모델
pairs = []
for m in MODELS:
    for q in QS:
        for c in CONDS + ("base", "mismatched") + (("whisper_medium_exp0", "whisper_medium_exp2") if q in EXPERT else ()):
            L = labels(m, q, c)
            pairs.append((L["gpt"], L["sonnet"]))
K = ("incorrect", "partial", "correct")
M = np.zeros((3, 3))
for a, b in pairs:
    M[K.index(a), K.index(b)] += 1
po = np.trace(M) / M.sum()
pe = (M.sum(1) @ M.sum(0)) / M.sum() ** 2
W = np.array([[(i - j) ** 2 for j in range(3)] for i in range(3)]) / 4
E = np.outer(M.sum(1), M.sum(0)) / M.sum()
res["judge_agreement"] = {"n": len(pairs), "exact": float(po), "kappa": float((po - pe) / (1 - pe)),
                          "kappa_w2": float(1 - (W * M).sum() / (W * E).sum()), "correct_vs_incorrect": int(M[0, 2] + M[2, 0])}

# 답 길이: 코퍼스를 준 답(네 코퍼스) 대 코퍼스 없이
ans = {}
for run_ in ("260827_rag_ablation", "260828_rag_expand"):
    d = R / run_ / "judge_inputs"
    m_ = json.loads((d / "correctness_map.json").read_text())
    for it in json.loads((d / "correctness_batch.json").read_text(encoding="utf-8")):
        c = m_[it["jid"]]
        ans[(c["model"], c["qid"], c["cond"])] = it["answer"]
for f in sorted(glob.glob(str(REB / "answers/*.jsonl"))):
    for r in map(json.loads, open(f, encoding="utf-8")):
        if r["cond"] == "exp0_new":
            ans[(r["model"], r["qid"], "exp0")] = r["answer"]
res["answer_len"] = {"corpus": float(np.mean([len(ans[(m, q, c)]) for m in MODELS for q in QS for c in CONDS])),
                     "none": float(np.mean([len(ans[(m, q, "base")]) for m in MODELS for q in QS]))}
res["per_model_controls"] = {m: {c: float(np.mean([np.mean([S[(m, q)][c] for q in QS if QS[q]["domain"] == d]) for d in DOMS]))
                                 for c in ("base", "mismatched")} for m in MODELS}

# ── 5. 세션 재현율 격차 (전문가 대 모델 작성) ──────────────────────────
allq = sorted(QS)
rg = np.array([HIT[("exp0", q)] - HIT[("exp2", q)] for q in allq])
isn = np.array([q not in EXPERT for q in allq])
rng = np.random.default_rng(SEED)
ses = np.array([f"{QS[q]['domain']}:{QS[q]['si_seq']}" for q in allq])
ids = {d: [s for s in sorted(set(ses)) if s.startswith(d)] for d in DOMS}
idx = {s: np.where(ses == s)[0] for s in set(ses)}
bs = []
for _ in range(10_000):
    i = np.concatenate([idx[s] for d in DOMS for s in rng.choice(ids[d], len(ids[d]))])
    bs.append(rg[i][isn[i]].mean() - rg[i][~isn[i]].mean())
res["recall_gap"] = {"expert": float(rg[~isn].mean()), "model": float(rg[isn].mean()),
                     "est": float(rg[isn].mean() - rg[~isn].mean()), "ci95": [float(x) for x in np.quantile(bs, [.025, .975])],
                     "hit_mean": {c: float(np.mean([HIT[(c, q)] for q in QS])) for c in CONDS}}

# ── 6. 전사문 그대로 겹침 (40세션 전부, 문자 4-gram) ────────────────────
TR = {json.loads(p.read_text())["si_seq"]: grams(json.loads(p.read_text())["transcript"])
      for p in (R / "260828_question_expansion/sessions").glob("*.json")}
vb = {}
for c in CONDS:
    hit_n = tot = 0
    for d in DOMS:
        G = defaultdict(set)
        for u, a in CORP[(c, d)]:
            for s in PROV2[f"{c}_{d}"].get(u.strip()) or []:
                G[str(s)] |= grams(u + " " + a)
        for s, g in G.items():
            if s in TR:
                hit_n += len(g & TR[s])
                tot += len(g)
    vb[c] = 100 * hit_n / tot
res["verbatim_pct"] = vb


# ── 7. 어휘 겹침 통제 (검색된 세 쌍, 문자 3-gram) ───────────────────────
def g3(s):
    s = "".join(s.split())
    return {s[i:i + 3] for i in range(max(0, len(s) - 2))}


lex = {(c, q): float(np.mean([len(g3(QS[q]["question"]) & g3(u + " " + a)) / len(g3(QS[q]["question"]) | g3(u + " " + a))
                              for (u, a), _ in T3[(c, q)]])) for c in CONDS for q in QS}
L = {c: np.array([lex[(c, q)] for q in qids]) for c in CONDS}
ses = np.array([f"{QS[q]['domain']}:{QS[q]['si_seq']}" for q in qids])
ids = {d: [s for s in sorted(set(ses)) if s.startswith(d)] for d in DOMS}
idx = {s: np.where(ses == s)[0] for s in set(ses)}
draws = [np.concatenate([idx[s] for d in DOMS for s in rng.choice(ids[d], len(ids[d]))]) for _ in range(10_000)]
Dm = {"exp1_1": Dr.mean(0), "exp1_2": Df.mean(0), "exp2": Db.mean(0)}


def icpt(x, y):
    b = np.cov(x, y)[0, 1] / x.var(ddof=1)
    return y.mean() - b * x.mean()


q95 = lambda v: [float(t) for t in np.quantile(v, [.025, .975])]  # noqa: E731
res["lexical"] = {"mean": {c: float(v.mean()) for c, v in L.items()}}
for c in ("exp1_1", "exp1_2", "exp2"):
    X, Y = L[c] - L["exp0"], Dm[c]
    res["lexical"][c] = {"drop": {"est": float(X.mean()), "ci95": q95([X[i].mean() for i in draws])},
                         "r": float(np.corrcoef(X, Y)[0, 1]),
                         "intercept": {"est": float(icpt(X, Y)), "ci95": q95([icpt(X[i], Y[i]) for i in draws])}}
res["lexical"]["pooled_r"] = float(np.corrcoef(np.concatenate([L[c] - L["exp0"] for c in Dm]), np.concatenate(list(Dm.values())))[0, 1])

(DST / "numbers.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
f = lambda r: f"{r['est']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p={r['p']:.4f}"  # noqa: E731
print("코퍼스", res["corpus"], "\nPhase2 표", res["phase2_table_0_to_12"], res["phase2_refined"])
print("필터", res["filter"])
print("평균163", {k: round(v, 3) for k, v in res["means163"].items()})
for k, r in res["contrasts"].items():
    print(f"  {k:28} {f(r)} 칸+ {r.get('cells_pos', '')}")
for t, d in res["sens"].items():
    print(f"  문턱 {t:6} n={d['n']:3} " + " | ".join(f"{n} {f(d[n])}" for n in ("rewrite", "filter", "both")))
print("판정자별", {j: {n: round(r["est"], 3) for n, r in d.items()} for j, d in res["by_judge"].items()})
print("혼합", {k: [round(v["est"], 3), [round(x, 3) for x in v["ci95"]], round(v["p"], 3)] for k, v in res["mixed"].items()})
print("칸 분산", res["cell_var"], "\n일치", res["judge_agreement"], "\n답 길이", res["answer_len"])
print("대조군 모델별", {m: {c: round(v, 3) for c, v in d.items()} for m, d in res["per_model_controls"].items()})
print("재현율", res["recall_gap"], "\n그대로", {k: round(v, 1) for k, v in vb.items()})
print("어휘", json.dumps(res["lexical"], ensure_ascii=False)[:900])

# 사실 추적용 문항별 정확도(6모델 평균), 새 채점 표
(DST / "qacc.json").write_text(json.dumps({f"{q}|{c}": float(np.mean([S[(m, q)][c] for m in MODELS]))
                                           for q in QS for c in CONDS}))

# 공개 패키지용 내보내기 (v0.3.4, EXPORT=1). 답변 단위 최종 라벨과 질문별 정보만, 글은 넣지 않는다
if __import__("os").environ.get("EXPORT"):
    rows = []
    for (m, q) in sorted(S):
        for c in sorted(S[(m, q)]):
            L = NEW[(m, q, c)] if (m, q, c) in NEW else OLD[(m, q, c)]
            rows.append({"model": m, "qid": q, "cond": c, "gpt": L.get("gpt"), "sonnet": L.get("sonnet"),
                         "round": "restored" if (m, q, c) in NEW else "original"})
    (DST / "retrieval_final.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (DST / "questions.json").write_text(json.dumps(
        {q: {"domain": QS[q]["domain"], "session": str(QS[q]["si_seq"]),
             "origin": "expert" if q in EXPERT else "model", "gap": GAP[q]} for q in sorted(QS)}, indent=1))
