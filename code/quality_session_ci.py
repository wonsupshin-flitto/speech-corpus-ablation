#!/usr/bin/env python3
"""코퍼스 품질 점수 대비의 95% 구간을 세션 단위로 낸다 (논문1-1 v0.3.3, DATA-4468).

v0.3.2 까지는 LLM 판정자 쪽은 조건 안에서 쌍을, 전문가 쪽은 평가자와 평가자 안 쌍을 다시 뽑았다
(report/261201_quality_stage_ci). 검색 쪽과 같게 도메인 안에서 세션을 다시 뽑는다. 전문가는 도메인 안에서
평가자도 다시 뽑는다(한 도메인의 세 명은 같은 쌍을 채점하므로 독립이 아니다). 세션이 뽑힌 횟수만큼 그 세션의
쌍에 가중을 준다.

품질 표본 200쌍의 세션은 260828_recall/provenance.json 으로 붙인다(Exp 0 표본은 152쌍을 되돌리기 전 코퍼스에서 뽑았다).

    uv run --no-project --python 3.12 --with numpy,openpyxl python scripts/rag/quality_session_ci.py
출력: report/261222_v033_update/quality_session.json
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

P1 = Path("paper_works/1.expert_qa")
REL, KIT = P1 / "release_package", P1 / "data/human_eval_kit"
R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261222_v033_update"
PROV = json.loads((R / "260828_recall/provenance.json").read_text(encoding="utf-8"))
DIMS = ["faithfulness", "domain_accuracy", "question_quality", "answer_depth", "coherence"]
JUDGES = {"llm4": ["sonnet_46", "opus", "gpt4o", "gpt54"], "frontier2": ["opus", "gpt54"]}
CONDS, DOMS = ["exp0", "exp1_1", "exp1_2", "exp2"], ["medical", "finance"]
B, SEED = 10_000, 0

# 쌍 -> 세션. 판정 id 는 prepare_judge_batches.py 의 순서(조건 × 도메인 × 25)
SESS, gid = {}, {}
for c in CONDS:
    for d in DOMS:
        for i, line in enumerate(open(REL / f"sample_qa/{c}_{d}.jsonl", encoding="utf-8")):
            s = PROV[f"{c}_{d}"].get(json.loads(line)["question"].strip())
            SESS[(c, d, i)] = str(s[0])
            gid[f"q{len(gid):03d}"] = (c, d, i)
assert len(SESS) == 200

raw = {}
for j in JUDGES["llm4"]:
    for fp in sorted((REL / f"results/judge_primary_4judge/{j}").glob("*_batch_*.json")):
        for r in json.load(open(fp)).get("results", []):
            raw.setdefault(gid[r["id"]], {})[j] = np.mean([r["scores"][k] for k in DIMS])
LLM = {name: {k: np.mean([v[j] for j in js]) for k, v in raw.items()} for name, js in JUDGES.items()}
assert all(len(v) == 200 for v in LLM.values())

mapping = json.load(open(KIT / "_internal_id_mapping.json"))
H = {}
for f in sorted(KIT.glob("medical[123].xlsx")) + sorted(KIT.glob("finance[123].xlsx")):
    wb = load_workbook(f, data_only=True)
    for sh in wb.sheetnames:
        ws = wb[sh]
        for i in range(2, ws.max_row + 1):
            a = ws.cell(row=i, column=1).value
            if not a or a not in mapping:
                continue
            v = [ws.cell(row=i, column=col).value for col in range(4, 9)]
            if any(x is None for x in v):
                continue
            m = mapping[a]
            H.setdefault(f.stem, {})[(m["cond"], m["dom"], m["orig_idx"])] = np.mean([float(x) for x in v])
RATERS = {d: sorted(r for r in H if r.startswith(d)) for d in DOMS}
SESSIONS = {d: sorted({s for (c, dd, i), s in SESS.items() if dd == d}) for d in DOMS}


def delta(table, c, w):
    """세션 가중 w 를 준 조건 평균의 차 (c − Exp 0)"""
    num = {c: 0.0, "exp0": 0.0}
    den = {c: 0.0, "exp0": 0.0}
    for k, v in table.items():
        if k[0] in num:
            x = w[k[1]].get(SESS[k], 0)
            num[k[0]] += x * v
            den[k[0]] += x
    return num[c] / den[c] - num["exp0"] / den["exp0"]


full = {d: Counter(SESSIONS[d]) for d in DOMS}
rng = np.random.default_rng(SEED)
res = {"method": __doc__.strip(), "B": B, "seed": SEED, "sessions": {d: len(v) for d, v in SESSIONS.items()}}
draws = {(s, c): [] for s in ("llm4", "frontier2", "human6") for c in CONDS[1:]}
for _ in range(B):
    w = {d: Counter(rng.choice(SESSIONS[d], len(SESSIONS[d]))) for d in DOMS}
    rs = {d: rng.choice(RATERS[d], len(RATERS[d])) for d in DOMS}
    for c in CONDS[1:]:
        for s in ("llm4", "frontier2"):
            draws[(s, c)].append(delta(LLM[s], c, w))
        draws[("human6", c)].append(np.mean([delta(H[r], c, w) for d in DOMS for r in rs[d]]))
for c in CONDS[1:]:
    pts = {"llm4": delta(LLM["llm4"], c, full), "frontier2": delta(LLM["frontier2"], c, full),
           "human6": np.mean([delta(H[r], c, full) for d in DOMS for r in RATERS[d]])}
    for s, pt in pts.items():
        res.setdefault(s, {})[c] = {"delta": float(pt), "ci95": [float(x) for x in np.percentile(draws[(s, c)], [2.5, 97.5])]}
OUT.mkdir(exist_ok=True)
(OUT / "quality_session.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
for s in ("llm4", "frontier2", "human6"):
    for c, v in res[s].items():
        print(f"{s:9} {c}-exp0 {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

# 공개 패키지용 내보내기 (v0.3.4, EXPORT=폴더 이름). 쌍 글 없이 조건·도메인·세션과 점수만
if __import__("os").environ.get("EXPORT"):
    dst = R / __import__("os").environ["EXPORT"]
    rows = [{"pair": f"{c}-{d}-{i:02d}", "cond": c, "domain": d, "session": SESS[(c, d, i)],
             "llm_judges": {j: float(raw[(c, d, i)][j]) for j in JUDGES["llm4"]},
             "experts": {r: float(H[r][(c, d, i)]) for r in RATERS[d] if (c, d, i) in H[r]}}
            for c in CONDS for d in DOMS for i in range(25)]
    (dst / "quality_final.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
