#!/usr/bin/env python3
"""신규성 수치를 새 Exp 0 으로 낸다 (논문1-1, 261222, DATA-4468). numbers.json 의 "novelty" 를 채운다.

새 Exp 0 = 옛 Exp 0 의 판정 + 되돌린 152쌍. 그중 104쌍은 (질문, 답)이 이미 채점된 쌍과 글자까지 같아 그 판정을 쓰고,
48쌍은 새로 채점했다(v032_build_judging.py, v032_codex.py). 판정 규칙은 aggregate_novelty_cross / session_extra 와 같다:
grounded·correct 는 두 판정자 모두 예, novel 은 엄격 = 둘 다, 느슨 = 둘 중 하나.

    uv run --no-project --python 3.12 --with numpy,scipy python scripts/rag/v032_novelty.py
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import session_level as sl  # noqa: E402
from session_level import PROV, R  # noqa: E402

OUT = R / "261222_v032_update"
# 산출 위치. v0.3.3: NUM_OUT=261222_v033_update THR_EXACT=1 (v0.3.2 의 numbers.json 은 동결본 근거라 덮지 않는다)
DST = R / __import__("os").environ.get("NUM_OUT", "261222_v032_update")
DST.mkdir(exist_ok=True)
DROP = json.loads((R / "261221_exp0_rebuild/dropped_pairs.json").read_text(encoding="utf-8"))
od, nd = R / "260827_novelty_closedbook", R / "260906_novelty_cross"
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")


def parse(p):
    return json.loads(Path(p).read_text(encoding="utf-8").strip().removeprefix("```json").removesuffix("```"))


def load(files, mp):
    out = {}
    for f in files:
        rows = parse(f)
        for r in ([{"jid": k, **v} for k, v in rows.items()] if isinstance(rows, dict) else rows):
            if r.get("jid") in mp:
                c = mp[r["jid"]]
                out[(c["qid"], c["cond"], c["domain"], c["idx"])] = r
    return out


nmap = json.load(open(nd / "judge_inputs/novelty_map.json"))
o = load([od / "scores/nov_gpt.json"], json.load(open(od / "judge_inputs/novelty_map.json")))      # gpt 가 sonnet 답 채점
n = load(sorted(glob.glob(str(nd / "scored/*.json"))) + sorted(glob.glob(str(nd / "scored_small/*.json"))), nmap)  # sonnet 이 gpt 답 채점
qmap = json.load(open(nd / "question_map.json", encoding="utf-8"))

# 쌍: (조건, 도메인, 세션 또는 None, 질문, o 판정, n 판정)
P = defaultdict(list)
for k in sorted(set(o) & set(n)):
    qid, cond, dom, _ = k
    q = qmap[qid].strip()
    s = PROV[f"{cond}_{dom}"].get(q)
    P[cond].append((dom, s[0] if s else None, q, o[k], n[k]))
old_exp0 = list(P["exp0"])
plan = json.loads((OUT / "novelty/plan.json").read_text())
for j, jids in plan["reuse"].items():
    c = nmap[jids[0]]
    k = (c["qid"], c["cond"], c["domain"], c["idx"])
    p = DROP[int(j)]
    P["exp0"].append((p["domain"], p["session"], p["question"].strip(), o[k], n[k]))
gm = json.loads((OUT / "novelty/grade_map.json").read_text())
G = {m: {x["jid"]: x for f in sorted(glob.glob(str(OUT / f"novelty/grade/{m}/part_*.json"))) for x in parse(f)} for m in ("gpt", "sonnet")}
assert set(G["gpt"]) == set(G["sonnet"]) == set(gm), {m: len(v) for m, v in G.items()}
for jid, j in gm.items():
    p = DROP[j]
    P["exp0"].append((p["domain"], p["session"], p["question"].strip(), G["gpt"][jid], G["sonnet"][jid]))


def flags(a, b):
    gate = all(bool(x[y]) for x in (a, b) for y in ("grounded", "correct"))
    return {"strict": gate and a["novel"] and b["novel"], "lenient": gate and (a["novel"] or b["novel"]),
            "miss_sonnet": gate and a["novel"], "miss_gpt": gate and b["novel"]}


def pct(rows, key):
    return 100 * float(np.mean([flags(r[3], r[4])[key] for r in rows]))


assert abs(pct(old_exp0, "strict") - 35.6) < 0.05 and abs(pct(old_exp0, "lenient") - 55.6) < 0.05   # 옛 표 재현
res = {"n_pairs": {c: len(P[c]) for c in CONDS}, "graded_total": sum(len(P[c]) for c in CONDS),
       "unmapped": sum(r[1] is None for c in CONDS for r in P[c]),
       "axes": {c: {k: pct(P[c], k) for k in ("miss_sonnet", "miss_gpt", "lenient", "strict")} for c in CONDS}}
for k in ("lenient", "strict"):
    v = [res["axes"][c][k] for c in CONDS]
    res[f"span_{k}"] = max(v) - min(v)
allp = [r for c in CONDS for r in P[c]]
res["grounded_pct"] = {c: 100 * float(np.mean([r[3]["grounded"] and r[4]["grounded"] for r in P[c]])) for c in CONDS}
res["grounded_flags"] = {"gpt": sum(not r[3]["grounded"] for r in allp), "sonnet": sum(not r[4]["grounded"] for r in allp),
                         "both": sum(not r[3]["grounded"] and not r[4]["grounded"] for r in allp)}
res["correct_removed"] = sum(not (r[3]["correct"] and r[4]["correct"]) for r in allp)
res["distinct_questions_graded"] = len({r[2] for r in allp})


def tally(cond, key, drop=()):
    T = defaultdict(lambda: [0, 0])
    for r in P[cond]:
        if r[1] is not None and r[2] not in drop:
            T[(r[0], r[1])][0] += bool(flags(r[3], r[4])[key])
            T[(r[0], r[1])][1] += 1
    return T


res["contrasts"] = {}
for key in ("strict", "lenient"):
    for c in CONDS[1:]:
        res["contrasts"][f"{key} {c}-exp0"] = sl.novelty_contrast({c: tally(c, key), "exp0": tally("exp0", key)}, c, "exp0")
res["contrasts"]["strict exp2-exp1_1"] = sl.novelty_contrast({c: tally(c, "strict") for c in ("exp2", "exp1_1")}, "exp2", "exp1_1")
for a, b in (("exp1_2", "exp0"), ("exp2", "exp1_1")):
    sh = {r[2] for r in P[a]} & {r[2] for r in P[b]}
    na, nb = len(P[a]), len(P[b])
    res["contrasts"][f"nonshared {a}-{b}"] = sl.novelty_contrast({c: tally(c, "strict", sh) for c in (a, b)}, a, b)
    only = lambda c: {r[2] for r in P[c]} - sh  # noqa: E731
    res["contrasts"][f"shared_only {a}-{b}"] = sl.novelty_contrast({c: tally(c, "strict", only(c)) for c in (a, b)}, a, b)
    res[f"shared_share {a}-{b}"] = 100 * (sum(r[2] in sh for r in P[a]) + sum(r[2] in sh for r in P[b])) / (na + nb)
    res[f"shared_share_first {a}-{b}"] = 100 * sum(r[2] in sh for r in P[b]) / nb

num = json.loads((DST / "numbers.json").read_text())
num["novelty"] = res
b0 = num["means163"]["exp0"]
cn = num["contrasts"]
num["fig1"] = {"retrieval": {c: [100 * v / b0 for v in (cn[k]["est"], *cn[k]["ci95"])]
                             for c, k in (("exp1_1", "rewrite_vs_none"), ("exp1_2", "filter_vs_none"), ("exp2", "both_vs_none"))},
               "novelty": {c: [100 * v / (res["axes"]["exp0"]["strict"] / 100) for v in (r["est"], *r["ci95"])]
                           for c in CONDS[1:] for r in [res["contrasts"][f"strict {c}-exp0"]]}}
(DST / "numbers.json").write_text(json.dumps(num, indent=1, ensure_ascii=False, default=float))
print(json.dumps({k: v for k, v in res.items() if k != "contrasts"}, ensure_ascii=False, indent=0, default=float))
for k, r in res["contrasts"].items():
    print(f"{k:28} {100 * r['est']:+.2f}pp [{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}] p={r['p']:.3f} 쌍 {r['pairs']}")
print("그림1", {k: {c: [round(x, 1) for x in v] for c, v in d.items()} for k, d in num["fig1"].items()})

# 공개 패키지용 내보내기 (v0.3.4, EXPORT=1). 질문 글 없이 조건·도메인·세션과 두 판정자의 세 판정만
if __import__("os").environ.get("EXPORT"):
    B3 = lambda x: {y: bool(x[y]) for y in ("novel", "grounded", "correct")}  # noqa: E731
    rows = [{"pair": f"{c}-{i:05d}", "cond": c, "domain": r[0], "session": None if r[1] is None else str(r[1]),
             "judged_on_sonnet_answer": B3(r[3]), "judged_on_gpt_answer": B3(r[4]), **flags(r[3], r[4])}
            for c in CONDS for i, r in enumerate(P[c])]
    (DST / "novelty_final.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
