#!/usr/bin/env python3
"""Exp 0 재측정 채점: 배치 만들기, Codex 채점, 검사 (논문1-1, 261221, DATA-4468).

29문항 × 6모델 × 6묶음(저장된 네 조건 + 새 Exp 0 + 다시 생성한 옛 Exp 0) = 1,044개를 같은 자리에서 채점한다.
지침은 260828_rag_expand/JUDGE_INSTRUCTIONS.md. 입력은 {jid, question, gold, answer} 뿐이고 jid 는 난수 순서 번호다.

    python scripts/rag/exp0_judge.py build
    python scripts/rag/exp0_judge.py codex --workers 6
    python scripts/rag/exp0_judge.py check
"""
import argparse
import glob
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261221_exp0_rebuild"
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")
SIZE = 58
INSTR = """You are a strict reference-based grader for a Korean expert-QA benchmark. Do NOT reward longer answers; judge only factual agreement with the reference gold.
- "correct": the answer's core content matches gold (same entity/value/concept; paraphrase is fine).
- "partial": right area but misses the key point, or ambiguous.
- "incorrect": wrong, unrelated, or empty. If the answer says the material does not contain it and gold has the content, that is "incorrect".
Judge only factual agreement with gold, not style, politeness, or format. Use gold even if you think gold is wrong. Do not use outside knowledge.
Output ONLY a JSON array with one object per input item, copying jid: [{"jid": "...", "verdict": "correct|partial|incorrect"}, ...]. No prose, no code fences."""


def build():
    ctx = json.loads((OUT / "contexts.json").read_text(encoding="utf-8"))
    items = []
    for run in ("260827_rag_ablation", "260828_rag_expand"):
        d = R / run / "judge_inputs"
        m = json.loads((d / "correctness_map.json").read_text())
        for it in json.loads((d / "correctness_batch.json").read_text(encoding="utf-8")):
            c = m[it["jid"]]
            if c["qid"] in ctx and c["cond"] in CONDS:
                items.append(({"qid": c["qid"], "model": c["model"], "cond": c["cond"]}, it["question"], it["gold"], it["answer"]))
    qg = {i[0]["qid"]: (i[1], i[2]) for i in items}
    for f in sorted(glob.glob(str(OUT / "answers/*.jsonl"))):
        for r in map(json.loads, open(f, encoding="utf-8")):
            items.append(({"qid": r["qid"], "model": r["model"], "cond": r["cond"]}, *qg[r["qid"]], r["answer"]))
    n = len(ctx) * 6 * 6
    assert len(items) == n == len({tuple(i[0].values()) for i in items}), (len(items), n)
    rng = random.Random(4468)
    rng.shuffle(items)
    d = OUT / "judge"
    for s in ("", "gpt", "sonnet"):
        (d / s).mkdir(parents=True, exist_ok=True)
    mp, rows = {}, []
    for i, (k, q, g, a) in enumerate(items, 1):
        jid = f"c{i:05d}"
        mp[jid] = k
        rows.append({"jid": jid, "question": q, "gold": g, "answer": a})
    (OUT / "judge_map.json").write_text(json.dumps(mp, indent=0))
    for b in range(0, n, SIZE):
        s = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows[b:b + SIZE]) + "\n]\n"
        (d / f"batch_{b // SIZE + 1:03d}.json").write_text(s, encoding="utf-8")
    (OUT / "JUDGE_INSTRUCTIONS.md").write_text(INSTR + "\n")
    print("항목", n, "배치", len(glob.glob(str(d / "batch_*.json"))))


def load(p):
    s = p.read_text(encoding="utf-8").strip().removeprefix("```json").removesuffix("```")
    return json.loads(s)


def ok(p, src):
    try:
        o = load(p)
        return [x["jid"] for x in load(src)] and {x["jid"] for x in o} == {x["jid"] for x in load(src)} and len(o) == len(load(src)) \
            and all(x["verdict"] in ("correct", "partial", "incorrect") for x in o)
    except Exception:
        return False


def codex(workers):
    d = OUT / "judge"

    def run(b):
        o = d / "gpt" / b.name
        if ok(o, b):
            return f"skip {b.name}"
        cmd = ["codex", "exec", "--model", "gpt-5.6-sol", "-c", "model_reasoning_effort=high", "-c", "web_search=disabled",
               "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral", "--json", "-o", str(o),
               INSTR + "\n\nGrade these items:\n" + b.read_text(encoding="utf-8")]
        with (d / "gpt" / (b.stem + ".events.jsonl")).open("w") as f:
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=3600)
        return f"{'ok' if ok(o, b) else 'FAIL'} {b.name}"
    with ThreadPoolExecutor(workers) as ex:
        for m in ex.map(run, sorted(d.glob("batch_*.json"))):
            print(m, flush=True)


def check():
    d = OUT / "judge"
    for j in ("gpt", "sonnet"):
        bad = [b.name for b in sorted(d.glob("batch_*.json")) if not ok(d / j / b.name, b)]
        print(j, "문제", len(bad), bad[:6])


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=("build", "codex", "check"))
ap.add_argument("--workers", type=int, default=6)
a = ap.parse_args()
{"build": build, "codex": lambda: codex(a.workers), "check": check}[a.cmd]()
