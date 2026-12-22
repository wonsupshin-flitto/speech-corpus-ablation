#!/usr/bin/env python3
"""사실 확인 단계가 Exp 0 에서 버린 쌍을 찾고, 되돌리면 어느 질문의 검색 결과가 바뀌는지 본다 (논문1-1, 261221, DATA-4468).

배경: report/261221_excluded48_facts/report.md §2. Exp 0 은 33/40 세션이 사실 확인을 거쳤다. 그중 6세션은 네 조건이
모두 거친 파일럿이라 그대로 두고, 나머지 27세션에서 생성 중간본에 있는데 최종본에 없는 쌍을 되돌릴 대상으로 본다.

검색 조건은 원 실험과 같다: bge-m3, 문서 = 질문 + " " + 답, 정규화 내적, top-3. 되돌릴 쌍의 유사도가 지금 3위보다
높으면 그 질문의 검색 결과가 바뀐다.

사용: uv run --no-project --python 3.12 --with sentence-transformers,numpy python scripts/rag/exp0_dropped_pairs.py
"""
import collections
import glob
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261221_exp0_rebuild"
C, I = "paper_works/1.expert_qa/data/raw/", "pipeline/artifacts/expert_qa/intermediate/"
PILOT = {"10805", "18502", "19791", "20366", "20992", "21138"}

final, dom = collections.defaultdict(dict), {}
for d in ("medical", "finance"):
    for f in sorted(glob.glob(f"{C}{d}/*/exp0_*.jsonl")):
        s = f.split("/")[-2]
        dom[s] = d
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            final[s][r["question"].strip()] = str(r.get("fact_check_verdict"))
best = {}
for d in sorted(glob.glob(I + "exp0_*")):
    p = Path(d) / "qa_pairs.jsonl"
    if not p.exists():
        continue
    rows = [json.loads(l) for l in p.open(encoding="utf-8")]
    Q = {(r.get("question") or "").strip() for r in rows}
    s = max(final, key=lambda s: len(set(final[s]) & Q))
    m = len(set(final[s]) & Q)
    if m >= .6 * len(Q) and (s not in best or m > best[s][0]):
        best[s] = (m, d, rows)
drop = []
for s, (_, d, rows) in sorted(best.items()):
    checked = sum(v == "pass" for v in final[s].values()) > len(final[s]) / 2
    if s in PILOT or not checked:
        continue
    for r in rows:
        if r["question"].strip() not in final[s]:
            drop.append({"session": s, "domain": dom[s], "question": r["question"], "answer": r["answer"],
                         "status": r.get("status"), "source": Path(d).name})
print("세션", len(best), "| 되돌릴 쌍", len(drop), "| 세션 수", len({x["session"] for x in drop}), collections.Counter(x["status"] for x in drop))

emb = SentenceTransformer("BAAI/bge-m3", device="cpu")
qs = [json.loads(l) for l in (R / "260828_question_expansion/endpoint_qa_163.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
top = {r["qid"]: r for d in ("medical", "finance") for r in json.loads((R / "261029_evidence_decomposition/retrieval_top.json").read_text())[f"exp0_{d}"]}
E = lambda x: emb.encode(x, normalize_embeddings=True, batch_size=48)  # noqa: E731
qe, de = E([q["question"] for q in qs]), E([x["question"] + " " + x["answer"] for x in drop])
dd = np.array([x["domain"] for x in drop])
chg, near = {}, 0
for i, q in enumerate(qs):
    sims = np.where(dd == q["domain"], de @ qe[i], -1)
    third = top[q["id"]]["top_sim"][2]
    hit = np.where(sims > third)[0]
    near += bool((np.abs(sims - third) < 1e-3).any())
    if len(hit):
        chg[q["id"]] = [{"drop": int(j), "sim": float(sims[j]), "same_session": drop[j]["session"] == str(q["si_seq"])} for j in hit[np.argsort(-sims[hit])][:3]]
OUT.mkdir(exist_ok=True)
(OUT / "dropped_pairs.json").write_text(json.dumps(drop, ensure_ascii=False, indent=1))
(OUT / "changed_questions.json").write_text(json.dumps(chg, ensure_ascii=False, indent=1))
print("검색 결과가 바뀌는 질문", len(chg), "/", len(qs), "| 3위와 거의 같은 유사도", near)
print(sorted(chg))
