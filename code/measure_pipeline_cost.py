#!/usr/bin/env python3
"""파이프라인 단계별 비용 실측 — 저장된 토큰 수 × 공식 단가 (논문1-1).

왜 다시 재는가
--------------
논문에 실린 쌍당 비용은 논문1 부록 A 에서 가져온 값이고, 그 값은 2026-05
OpenRouter 통합 단가를 로그 **부분표본**에 적용한 추정이다. 한편 세션당 배수는
우리가 공식 단가로 전체 로그를 재계산한 값이다. **두 회계가 섞여 있어** 어느
쪽을 믿을지 알 수 없었다.

여기서는 하나의 회계로 통일한다. 체크포인트(`meta.json`)의 `tool_progress` 가
도구별 prompt/completion 토큰을 남기므로, **모델별 공식 단가**를 곱해 다시 낸다.
**외부 API 를 호출하지 않는다.** 이미 남은 기록만 쓴다.

모델은 어디서 오는가
--------------------
`meta.json` 의 `model` 필드는 일부 도구에서 비어 있다. 파이프라인 소스의
상수에서 가져온다 (`dw_tool_qa_generator/adapters/domain/constants.py`).

    summary_for_generate  COMPRESSOR_MODEL   sonnet-4   (기록에도 있음)
    strategize            STRATEGIST_MODEL   sonnet-4
    generate              GENERATOR_MODELS   sonnet-4 + mimo-v2.5-pro 앙상블
    proofread_batch       기록된 model 사용  haiku-4-5 / sonnet-4
    ner_extract           기록된 model 사용  mimo-v2-flash

`generate` 는 두 모델을 섞어 쓰는데 비율이 기록에 없다. 그래서 **범위**로 낸다.
전부 mimo 로 돌렸을 때가 하한, 전부 sonnet 으로 돌렸을 때가 상한이다.

`context_augment` 는 토큰을 남기지 않아 재계산할 수 없다. 기록된 값을 그대로
쓰고 그 사실을 표시한다. Phase 1 의 5% 미만이다.

Phase 2 는 중간 저장본이 없다. 별도 실측(`report/260904_phase2_cost`)이 judge
단계를 실제로 재현해 쟀으므로 그 값을 쓴다.

사용:
    python3 scripts/rag/measure_pipeline_cost.py
"""
from __future__ import annotations

import argparse
import json
import glob
import statistics as st
from collections import defaultdict
from pathlib import Path

CKPT = Path("pipeline/artifacts/expert_qa/intermediate")
PROBE = Path(__file__).resolve().parents[2] / (
    "paper_works/1′speech_corpus_rag/report/260904_phase2_cost/judge_cost.json")

# 공식 단가 (USD per 1M tokens). OpenRouter 공개가, 2026-09 조회.
PRICE = {
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "anthropic/claude-sonnet-4-20250514": (3.00, 15.00),
    "anthropic/claude-haiku-4-5": (1.00, 5.00),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "anthropic/claude-haiku-4-5-20251001": (0.80, 4.00),
    "xiaomi/mimo-v2-flash": (0.14, 0.28),
    "xiaomi/mimo-v2.5-pro": (0.43, 0.87),
    "openai/gpt-5.2": (1.75, 14.00),
    "openai/gpt-4.1": (2.00, 8.00),
}
STRATEGIST = "anthropic/claude-sonnet-4"

# `generate` 는 앙상블이고 도구 단위 기록에는 모델이 없다. 그러나 산출물
# `qa_pairs.jsonl` 이 **쌍마다** `model_name` 을 남기므로 실제 비율을 셀 수 있다.
# 그 비율로 도구 토큰을 가중해 단일 값을 낸다.
# `xiaomi/mimo-v2-pro` 는 현재 카탈로그에 없어 후속판 `mimo-v2.5-pro` 단가를 쓴다.
GEN_ALIAS = {
    "openrouter/anthropic/claude-sonnet-4": "anthropic/claude-sonnet-4",
    "openrouter/xiaomi/mimo-v2-pro": "xiaomi/mimo-v2.5-pro",
    "openrouter/openai/gpt-5.2": "openai/gpt-5.2",
}


def generator_mix(dirs):
    """산출물에서 실제 생성 모델 비율을 센다."""
    from collections import Counter
    c = Counter()
    for d in dirs:
        f = Path(d) / "qa_pairs.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            try:
                m = json.loads(line).get("model_name", "")
            except Exception:
                continue
            if m in GEN_ALIAS:
                c[GEN_ALIAS[m]] += 1
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}, n


def blended(mix, pt, ct):
    return sum(w * usd(m, pt, ct) for m, w in mix.items())


def usd(model: str, pt: int, ct: int) -> float:
    p = PRICE[model]
    return pt / 1e6 * p[0] + ct / 1e6 * p[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] /
                    "paper_works/1′speech_corpus_rag/report/260907_pipeline_cost_measured"))
    args = ap.parse_args()

    dirs = sorted(glob.glob(str(CKPT / "*/")))
    mix, nmix = generator_mix(dirs)
    print("생성 모델 실측 비율 (쌍 %s 개)" % f"{nmix:,}")
    for m, w in sorted(mix.items(), key=lambda x: -x[1]):
        print(f"  {m:28s} {w:5.1%}")
    print()

    rows = []
    for d in dirs:
        p = Path(d) / "meta.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        tp = m.get("tool_progress") or {}
        cond = Path(d).name.split("_eqv3")[0]
        pairs = sum(1 for _ in (Path(d) / "qa_pairs.jsonl").open()) \
            if (Path(d) / "qa_pairs.jsonl").exists() else 0
        if not pairs:
            continue

        # ── Phase 1 ──
        p1_lo = p1_hi = 0.0
        s = tp.get("summary_for_generate") or {}
        if "prompt_tokens" in s:
            c = usd(s.get("model") or STRATEGIST, s["prompt_tokens"], s["completion_tokens"])
            p1_lo += c; p1_hi += c
        g = tp.get("strategize") or {}
        if "tokens" in g:
            c = usd(STRATEGIST, g["tokens"]["prompt"], g["tokens"]["completion"])
            p1_lo += c; p1_hi += c
        g = tp.get("generate") or {}
        if "tokens" in g:
            c = blended(mix, g["tokens"]["prompt"], g["tokens"]["completion"])
            p1_lo += c; p1_hi += c
        aug = (tp.get("context_augment") or {}).get("cost_usd", 0.0)   # 토큰 미기록

        # ── Phase 0 ──
        p0 = 0.0
        pr = tp.get("proofread") or {}
        for det in pr.get("details", []):
            if "prompt_tokens" in det and det.get("model"):
                p0 += usd(det["model"], det["prompt_tokens"], det["completion_tokens"])
        rows.append({"cond": cond, "pairs": pairs, "p0": p0,
                     "p1_lo": p1_lo, "p1_hi": p1_hi, "aug": aug})

    def med(key, sel=None):
        v = [r[key] for r in rows if sel is None or r["cond"] == sel]
        return st.median(v) if v else 0.0

    print(f"체크포인트 {len(rows)}개  (exp0 {sum(1 for r in rows if r['cond']=='exp0')}, "
          f"exp1_1 {sum(1 for r in rows if r['cond']=='exp1_1')})")
    print(f"세션당 쌍 수 중앙값 {med('pairs'):.0f}\n")

    print("세션당 비용 (중앙값, USD)")
    print(f"  Phase 1  ${med('p1_lo'):.3f} ~ ${med('p1_hi'):.3f}   (+ 재계산 불가 증강 ${med('aug'):.3f})")
    print(f"  Phase 0  ${med('p0', 'exp1_1'):.3f}   (exp1_1 {sum(1 for r in rows if r['cond']=='exp1_1')}건)")

    # 쌍당
    per = lambda k, sel=None: st.median([r[k] / r["pairs"] for r in rows
                                         if (sel is None or r["cond"] == sel) and r["pairs"]])
    print("\n쌍당 비용 (중앙값, USD)")
    print(f"  Phase 1  ${per('p1_lo'):.4f} ~ ${per('p1_hi'):.4f}")
    print(f"  Phase 0  ${per('p0', 'exp1_1'):.4f}")

    p2 = None
    if PROBE.exists():
        S = json.loads(PROBE.read_text())["sessions"]
        p2 = st.median([s["judge_cost_usd"] / s["pairs"] for s in S])
        print(f"  Phase 2  ${p2:.4f}   (judge 단계만, refine·dedup 제외, {len(S)}세션 실측)")

    # 배수
    lo, hi = per("p1_lo"), per("p1_hi")
    a = per("p0", "exp1_1")
    print("\nExp 0 대비 배수 (쌍당)")
    for lab, add in (("Exp 1-1 (+Phase 0)", a), ("Exp 1-2 (+Phase 2)", p2 or 0.0),
                     ("Exp 2   (둘 다)", a + (p2 or 0.0))):
        print(f"  {lab:20s} x{(hi+add)/hi:.2f} ~ x{(lo+add)/lo:.2f}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump({"n": len(rows), "per_pair": {
        "phase1_lo": lo, "phase1_hi": hi, "phase0": a, "phase2_judge": p2},
        "rows": rows}, (out / "measured.json").open("w"), ensure_ascii=False, indent=1)
    print(f"\n저장 {out}/measured.json")


if __name__ == "__main__":
    main()
