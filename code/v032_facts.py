#!/usr/bin/env python3
"""사실 추적을 163문항·새 Exp 0 으로 낸다 (논문1-1, 261222, DATA-4468). numbers.json 의 "facts" 를 채운다.

핵심 사실: 115문항 317개(261029) + 48문항 112개(261221_excluded48_facts) = 429개.
판정자: claude-sonnet-5-5 서브에이전트 + gpt-5.6-sol. 규칙은 evidence_decomp.py 와 같다(기본은 둘 중 하나가 찾으면 있음).

새 Exp 0
  출처 세션: 판정자마다 옛 판정 OR 되돌린 쌍에서 찾음(261222_v032_update/facts/judge_a)
  검색: 세 쌍이 바뀐 29문항은 새 세 쌍 판정(facts/judge_b), 나머지는 옛 판정

    uv run --no-project --python 3.12 --with numpy python scripts/rag/v032_facts.py
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261222_v032_update"
# 산출 위치. v0.3.3: NUM_OUT=261222_v033_update THR_EXACT=1 (v0.3.2 의 numbers.json 은 동결본 근거라 덮지 않는다)
DST = R / __import__("os").environ.get("NUM_OUT", "261222_v032_update")
DST.mkdir(exist_ok=True)
SRC = (R / "261029_evidence_decomposition", R / "261221_excluded48_facts")
NEWD = OUT / "facts"
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")
J = ("sonnet", "gpt")
SEED = 777
QS = {q["id"]: q for q in map(json.loads, (R / "260828_question_expansion/endpoint_qa_163.jsonl").read_text(encoding="utf-8").strip().split("\n"))}
QACC = {tuple(k.split("|")): v for k, v in json.loads((DST / "qacc.json").read_text()).items()}


def parse(p):
    return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", p.read_text(encoding="utf-8").strip()))


def labels(d, part):
    return {j: {u: {f: set(v) for f, v in fd.items()} for p in sorted((d / f"judge_{part}" / j).glob("batch_*.json"))
                for u, fd in parse(p).items()} for j in J}


F = {}
for d in SRC:
    for p in sorted((d / "facts").glob("facts_*.json")):
        F.update(json.loads(p.read_text(encoding="utf-8")))
assert set(F) == set(QS), len(F)

A = {j: {} for j in J}           # (qid, k, cond) -> 출처 세션에서 찾음
B = {j: {} for j in J}           # (qid, k, cond) -> 검색된 세 쌍에서 찾음
for d in SRC:
    amap, bmap = json.loads((d / "map_a.json").read_text()), json.loads((d / "map_b.json").read_text())
    LA, LB = labels(d, "a"), labels(d, "b")
    for u, m in amap.items():
        for fid, (q, k) in m["facts"].items():
            for j in J:
                A[j][(q, k, m["cond"])] = bool(LA[j][u].get(fid))
    for u, m in bmap.items():
        for k in range(len(F[m["qid"]])):
            for j in J:
                B[j][(m["qid"], k, m["cond"])] = bool(LB[j][u].get(f"F{k + 1}"))
nam, nbm = json.loads((NEWD / "map_a.json").read_text()), json.loads((NEWD / "map_b.json").read_text())
NA, NB = labels(NEWD, "a"), labels(NEWD, "b")
added = 0
for u, m in nam.items():
    for fid, (q, k) in m["facts"].items():
        for j in J:
            hit = bool(NA[j][u].get(fid))
            added += hit and not A[j][(q, k, "exp0")]
            A[j][(q, k, "exp0")] = A[j][(q, k, "exp0")] or hit
for u, m in nbm.items():
    for k in range(len(F[m["qid"]])):
        for j in J:
            B[j][(m["qid"], k, "exp0")] = bool(NB[j][u].get(f"F{k + 1}"))
keys = [(q, k, c) for q in QS for k in range(len(F[q])) for c in CONDS]
assert all(x in A[j] and x in B[j] for x in keys for j in J), "빠진 판정"


def rule(D, how):
    return {x: (any if how == "any" else all)(D[j][x] for j in J) for x in keys}


def kappa(a, b):
    a, b = np.array(a, float), np.array(b, float)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float(po), float((po - pe) / (1 - pe))


res = {"facts": sum(len(v) for v in F.values()), "facts_added_by_new_pairs": added,
       "agree_a": kappa([A["sonnet"][x] for x in keys], [A["gpt"][x] for x in keys]),
       "agree_b": kappa([B["sonnet"][x] for x in keys], [B["gpt"][x] for x in keys])}
sess = defaultdict(list)
for q, v in QS.items():
    sess[f"{v['si_seq']}{v['domain']}"].append(q)
SK = sorted(sess)


def summarize(a, b, qids):
    o = {}
    for c in CONDS:
        ca = [np.mean([a[(q, k, c)] for k in range(len(F[q]))]) for q in qids]
        cb = [np.mean([b[(q, k, c)] for k in range(len(F[q]))]) for q in qids]
        full = [q for q in qids if all(b[(q, k, c)] for k in range(len(F[q])))]
        o[c] = {"cov_a": float(np.mean(ca)), "cov_b": float(np.mean(cb)), "acc": float(np.mean([QACC[(q, c)] for q in qids])),
                "acc_full": float(np.mean([QACC[(q, c)] for q in full])), "n_full": len(full)}
    for c in CONDS[1:]:
        g = {"fewer": [], "same": [], "more": []}
        for q in qids:
            n0, n1 = (sum(b[(q, k, x)] for k in range(len(F[q]))) for x in ("exp0", c))
            g["fewer" if n1 < n0 else "more" if n1 > n0 else "same"].append(QACC[(q, c)] - QACC[(q, "exp0")])
        o[c]["groups"] = {k: {"n": len(v), "contrib": float(sum(v) / len(qids))} for k, v in g.items()}
    return o


def boot(a, b, n=10_000):
    rng = random.Random(SEED)
    draws = defaultdict(list)
    for _ in range(n):
        qids = [q for s in (SK[rng.randrange(len(SK))] for _ in SK) for q in sess[s]]
        o = summarize(a, b, qids)
        for c in CONDS[1:]:
            for m in ("cov_a", "cov_b", "acc"):
                draws[f"{c}|{m}"].append(o[c][m] - o["exp0"][m])
            for k, v in o[c]["groups"].items():
                draws[f"{c}|{k}"].append(v["contrib"])
    return {k: [sorted(v)[int(.025 * n)], sorted(v)[int(.975 * n) - 1]] for k, v in draws.items()}


for how in ("any", "all"):
    a, b = rule(A, how), rule(B, how)
    res[how] = {"point": summarize(a, b, list(QS)), "ci95": boot(a, b, 10_000 if how == "any" else 2_000)}
a, b = rule(A, "any"), rule(B, "any")
mv = {}
for c in CONDS[1:]:
    lost = [x for x in keys if x[2] == "exp0" and b[x] and not b[(x[0], x[1], c)]]
    mv[c] = {"left_session": sum(not a[(q, k, c)] for q, k, _ in lost), "not_retrieved": sum(a[(q, k, c)] for q, k, _ in lost),
             "gained": sum(1 for x in keys if x[2] == "exp0" and not b[x] and b[(x[0], x[1], c)])}
    mv[c]["lost"] = mv[c]["left_session"] + mv[c]["not_retrieved"]
res["moves"] = mv
res["questions_changed_retrieved"] = {c: res["any"]["point"][c]["groups"]["fewer"]["n"] + res["any"]["point"][c]["groups"]["more"]["n"]
                                      for c in CONDS[1:]}
num = json.loads((DST / "numbers.json").read_text())
num["facts"] = res
(DST / "numbers.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=float))

p, ci = res["any"]["point"], res["any"]["ci95"]
print("사실", res["facts"], "되돌린 쌍으로 새로 찾은 판정", added, "일치 a", res["agree_a"], "b", res["agree_b"])
for c in CONDS:
    print(c, {k: round(v, 3) for k, v in p[c].items() if k != "groups"}, {k: (v["n"], round(v["contrib"], 3)) for k, v in p[c].get("groups", {}).items()})
for c in CONDS[1:]:
    print(c, "대비", {m: [round(p[c][m] - p["exp0"][m], 3), [round(x, 3) for x in ci[f"{c}|{m}"]]] for m in ("cov_a", "cov_b", "acc")},
          {g: [round(x, 3) for x in ci[f"{c}|{g}"]] for g in ("fewer", "same", "more")})
print("이동", mv, "\n검색 사실 수가 바뀐 문항", res["questions_changed_retrieved"])
pa, ca = res["all"]["point"], res["all"]["ci95"]
print("둘 다 기준", {c: {m: [round(pa[c][m] - pa["exp0"][m], 3), [round(x, 3) for x in ca[f"{c}|{m}"]]] for m in ("cov_a", "cov_b")} for c in CONDS[1:]})

# 공개 패키지용 내보내기 (v0.3.4, EXPORT=1). 사실 글 없이 (문항, 사실 번호, 조건)과 두 판정자의 판정만
if __import__("os").environ.get("EXPORT"):
    (DST / "core_facts_final.jsonl").write_text("".join(json.dumps(
        {"qid": q, "fact": k, "cond": c, "source_session": {j: A[j][(q, k, c)] for j in J},
         "retrieved": {j: B[j][(q, k, c)] for j in J}}) + "\n" for (q, k, c) in keys))
