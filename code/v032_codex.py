#!/usr/bin/env python3
"""v0.3.2 갱신용 Codex CLI(gpt-5.6-sol) 작업 (논문1-1, 261222, DATA-4468). 입력은 v032_build_judging.py 가 만든다.

  corr   Whisper Exp 0 답 재채점. 지시문은 exp0_judge.py 와 같다
  corr2  바뀐 29문항의 코퍼스 없음·다른 도메인, 전문가 문항의 Whisper Exp 2 재채점(같은 지시문)
  cb     폐쇄형 답(새 질문). 지시문은 closedbook_run.py 의 SYS 와 같다(수정 금지 문안)
  grade  신규성 3축: gpt 가 sonnet 의 폐쇄형 답을 채점. 지시문은 judge_novelty.py 의 SYS 와 같다

완료된 출력은 건너뛴다. web_search 끔, read-only, --json 이벤트로 도구 호출을 사후 확인한다.

    python scripts/rag/v032_codex.py corr|cb|grade
"""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
OUT = Path("paper_works/1′speech_corpus_rag/report/261222_v032_update")
src = lambda f: Path(f"scripts/rag/{f}").read_text(encoding="utf-8")  # noqa: E731
CORR = re.search(r'INSTR = """(.*?)"""', src("exp0_judge.py"), re.S)[1]
CB = eval(re.search(r"SYS = (\(.*?\))\nCHUNK", src("closedbook_run.py"), re.S)[1])
NOV = eval(re.search(r"SYS = (\(.*?\))\nCHUNK", src("judge_novelty.py"), re.S)[1])


def parse(p):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", p.read_text(encoding="utf-8").strip())
    return json.loads(s)


def call(prompt, out, ev):
    cmd = ["codex", "exec", "--model", "gpt-5.6-sol", "-c", "model_reasoning_effort=high", "-c", "web_search=disabled",
           "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral", "--json", "-o", str(out), prompt]
    with ev.open("w") as f:
        subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=3600)


def job(name, chunks, instr, key, fields):
    d = OUT / name / "gpt"
    d.mkdir(parents=True, exist_ok=True)

    def one(i_rows):
        i, rows = i_rows
        o = d / f"part_{i:03d}.json"
        want = {r[key] for r in rows}
        try:
            if {x[key] for x in parse(o)} == want:
                return f"skip {o.name}"
        except Exception:  # noqa: BLE001
            pass
        call(instr + "\n\nINPUT:\n" + json.dumps(rows, ensure_ascii=False, indent=0), o, d / f"part_{i:03d}.events.jsonl")
        try:
            got = parse(o)
            good = {x[key] for x in got} == want and len(got) == len(rows) and all(all(f in x for f in fields) for x in got)
        except Exception:  # noqa: BLE001
            good = False
        return f"{'ok' if good else 'FAIL'} {o.name}"
    with ThreadPoolExecutor(4) as ex:
        for m in ex.map(one, enumerate(chunks, 1)):
            print(name, m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=("corr", "corr2", "cb", "grade"))
a = ap.parse_args()
if a.cmd == "corr":
    rows = json.loads((OUT / "corr/batch_001.json").read_text(encoding="utf-8"))
    job("corr", [rows], CORR, "jid", ("verdict",))
elif a.cmd == "corr2":
    bs = sorted((OUT / "corr2").glob("batch_*.json"))
    job("corr2", [json.loads(b.read_text(encoding="utf-8")) for b in bs], CORR, "jid", ("verdict",))
elif a.cmd == "cb":
    rows = json.loads((OUT / "novelty/closedbook_questions.json").read_text(encoding="utf-8"))
    job("novelty/cb", [rows[i:i + 10] for i in range(0, len(rows), 10)], CB, "qid", ("closedbook",))
    got = [x for p in sorted((OUT / "novelty/cb/gpt").glob("part_*.json")) for x in parse(p)]
    if {x["qid"] for x in got} == {r["qid"] for r in rows}:
        (OUT / "novelty/closedbook_gpt.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in got))
        print("closedbook_gpt.jsonl", len(got))
else:
    rows = json.loads((OUT / "novelty/grade_by_gpt.json").read_text(encoding="utf-8"))
    job("novelty/grade", [rows[i:i + 20] for i in range(0, len(rows), 20)], NOV, "jid", ("novel", "correct", "grounded"))
