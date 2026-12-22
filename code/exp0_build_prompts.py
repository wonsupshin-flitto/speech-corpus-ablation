#!/usr/bin/env python3
"""새 Exp 0 의 검색 결과와 생성 입력을 만든다 (논문1-1, 261221, DATA-4468). 설계: .claude/progress/261221_p1prime_exp0_rebuild/design.md

새 Exp 0 = 기존 + 되돌린 152쌍. 유사도는 기존 상위 4개(retrieval_top.json)와 되돌린 쌍의 값을 합쳐 다시 정렬한다.
입력 문구는 gen_rag_ablation.py 와 같다. 재현 확인용으로 옛 Exp 0 입력도 함께 낸다.
"""
import json
import re
from pathlib import Path

R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261221_exp0_rebuild"
src = Path("scripts/rag/gen_rag_ablation.py").read_text(encoding="utf-8")
RAG_INSTR = eval(re.search(r"RAG_INSTR = (\(.*?\))\nMAX_NEW", src, re.S)[1])           # 원 문구를 그대로 가져온다
fmt = lambda ret: "\n\n".join(f"[참고 {i+1}] 질문: {q}\n답: {a}" for i, (q, a) in enumerate(ret))  # noqa: E731


def corpus(d):
    out = []
    for l in open(f"paper_works/1.expert_qa/data/training/main/exp0_{d}.jsonl", encoding="utf-8"):
        m = {x["role"]: x["content"] for x in json.loads(l)["messages"]}
        out.append((m.get("user", ""), m.get("assistant", "")))
    return out


drop = json.loads((OUT / "dropped_pairs.json").read_text(encoding="utf-8"))
chg = json.loads((OUT / "changed_questions.json").read_text(encoding="utf-8"))
top = json.loads((R / "261029_evidence_decomposition/retrieval_top.json").read_text())
qs = {q["id"]: q for q in map(json.loads, (R / "260828_question_expansion/endpoint_qa_163.jsonl").read_text(encoding="utf-8").strip().split("\n"))}
rows, ctx = [], {}
for d in ("medical", "finance"):
    K = corpus(d)
    for r in top[f"exp0_{d}"]:
        q = r["qid"]
        if q not in chg:
            continue
        old = [(s, "old", j) for s, j in zip(r["top_sim"][:3], r["top_idx"][:3])]
        new = sorted(old + [(h["sim"], "drop", h["drop"]) for h in chg[q]], key=lambda x: -x[0])[:3]
        assert any(k == "drop" for _, k, _ in new)
        text = lambda x: K[x[2]] if x[1] == "old" else (drop[x[2]]["question"], drop[x[2]]["answer"])  # noqa: E731
        ctx[q] = {"domain": d, "new": [{"sim": s, "from": k, "idx": j} for s, k, j in new],
                  "new_pairs": [text(x) for x in new], "old_pairs": [text(x) for x in old]}
        for name, ret in (("exp0_new", ctx[q]["new_pairs"]), ("exp0_old", ctx[q]["old_pairs"])):
            rows.append({"qid": q, "domain": d, "cond": name, "prompt": RAG_INSTR.format(ctx=fmt(ret), q=qs[q]["question"])})
(OUT / "contexts.json").write_text(json.dumps(ctx, ensure_ascii=False, indent=1))
with (OUT / "prompts.jsonl").open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("입력", len(rows), "문항", len(ctx), "되돌린 쌍이 들어간 자리 수", sum(x["from"] == "drop" for c in ctx.values() for x in c["new"]))
