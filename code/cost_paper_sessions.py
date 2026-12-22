#!/usr/bin/env python3
"""논문 40세션의 세션당 비용·시간 (논문1-1, 261222, DATA-4468).

`measure_pipeline_cost.py` 는 체크포인트 190개 전체(논문에 쓰지 않은 런 포함)의 중앙값을 냈다.
여기서는 논문 코퍼스를 만든 런만 골라 같은 회계(저장 토큰 × 공식 단가)로 세션당 값을 낸다.
런은 세션 raw 파일(`raw/{domain}/{si}/{cond}_2604xx.jsonl`)의 질문이 가장 많이 겹치는 체크포인트로 찾는다.
외부 API 호출 없음.

사용: python3 scripts/rag/cost_paper_sessions.py
"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import measure_pipeline_cost as M  # noqa: E402

RAW = Path("paper_works/1.expert_qa/data/raw")
OUT = Path("paper_works/1′speech_corpus_rag/report/261222_cost_per_session")
SESS = json.loads(json.dumps(__import__("yaml").safe_load(open("configs/sessions.yaml"))["experiments"]["main"]["sessions"]))
assert len(SESS) == 40

dirs = sorted(glob.glob(str(M.CKPT / "*/")))
mix, _ = M.generator_mix(dirs)
runs = {}
for d in dirs:
    f = Path(d) / "qa_pairs.jsonl"
    if f.exists():
        runs[d] = {json.loads(l)["question"].strip() for l in f.open() if l.strip()}


def cost(d):
    tp = json.loads((Path(d) / "meta.json").read_text()).get("tool_progress") or {}
    p1 = 0.0
    s = tp.get("summary_for_generate") or {}
    if "prompt_tokens" in s:
        p1 += M.usd(s.get("model") or M.STRATEGIST, s["prompt_tokens"], s["completion_tokens"])
    g = tp.get("strategize") or {}
    if "tokens" in g:
        p1 += M.usd(M.STRATEGIST, g["tokens"]["prompt"], g["tokens"]["completion"])
    g = tp.get("generate") or {}
    if "tokens" in g:
        p1 += M.blended(mix, g["tokens"]["prompt"], g["tokens"]["completion"])
    p1 += (tp.get("context_augment") or {}).get("cost_usd", 0.0)
    p0 = sum(M.usd(x["model"], x["prompt_tokens"], x["completion_tokens"])
             for x in (tp.get("proofread") or {}).get("details", []) if "prompt_tokens" in x and x.get("model"))
    return p0, p1, tp.get("_phase0_elapsed_sec", 0.0) / 60, tp.get("_phase1_elapsed_sec", 0.0) / 60, len(runs[d])


rows, miss = [], []
for si, dom in SESS.items():
    row = {"si": str(si), "domain": dom}
    for cond in ("exp0", "exp1_1"):
        fs = sorted(f for f in glob.glob(str(RAW / dom / str(si) / f"{cond}_2604*.jsonl")))
        if not fs:
            miss.append((si, cond, "raw")); continue
        q = {json.loads(l)["question"].strip() for l in open(fs[0]) if l.strip()}
        best = max((d for d in runs if Path(d).name.startswith(cond + "_eqv3")), key=lambda d: len(q & runs[d]))
        ov = len(q & runs[best]) / len(q)
        if ov < 0.9:
            miss.append((si, cond, f"overlap {ov:.2f}")); continue
        p0, p1, t0, t1, n = cost(best)
        row[cond] = {"run": Path(best).name, "overlap": ov, "p0": p0, "p1": p1, "t0": t0, "t1": t1, "pairs": n}
    rows.append(row)
both = [r for r in rows if "exp0" in r and "exp1_1" in r]
med = lambda v: st.median(v)  # noqa: E731
res = {
    "sessions_matched": len(both), "missing": miss,
    "exp0_llm_usd": med([r["exp0"]["p1"] for r in both]),
    "exp1_1_llm_usd": med([r["exp1_1"]["p0"] + r["exp1_1"]["p1"] for r in both]),
    "phase0_llm_usd": med([r["exp1_1"]["p0"] for r in both]),
    "ratio": med([(r["exp1_1"]["p0"] + r["exp1_1"]["p1"]) / r["exp0"]["p1"] for r in both]),
    "ratio_per_pair": med([((r["exp1_1"]["p0"] + r["exp1_1"]["p1"]) / r["exp1_1"]["pairs"]) / (r["exp0"]["p1"] / r["exp0"]["pairs"]) for r in both]),
    "exp0_min": med([r["exp0"]["t1"] for r in both]),
    "exp1_1_min": med([r["exp1_1"]["t0"] + r["exp1_1"]["t1"] for r in both]),
    "added_min": med([r["exp1_1"]["t0"] + r["exp1_1"]["t1"] - r["exp0"]["t1"] for r in both]),
    "phase0_min": med([r["exp1_1"]["t0"] for r in both]),
    "pairs_exp0": med([r["exp0"]["pairs"] for r in both]),
    "phase2_judge_per_pair": json.loads(M.PROBE.read_text()) and st.median(
        [s["judge_cost_usd"] / s["pairs"] for s in json.loads(M.PROBE.read_text())["sessions"]]),
    "mix": mix,
}
res["phase2_judge_session_usd"] = res["phase2_judge_per_pair"] * res["pairs_exp0"]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "cost.json").write_text(json.dumps({"summary": res, "rows": rows}, ensure_ascii=False, indent=1))
for k, v in res.items():
    print(k, v if not isinstance(v, float) else round(v, 3))
