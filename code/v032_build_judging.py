#!/usr/bin/env python3
"""새 Exp 0 에 맞춰 남은 판정 입력을 만든다 (논문1-1, 261222, DATA-4468).

새 Exp 0 = 옛 Exp 0 + 되돌린 152쌍(261221_exp0_rebuild/dropped_pairs.json). 옛 판정은 그대로 두고 바뀐 부분만 판정한다.

  facts/judge_a  출처 세션: 되돌린 쌍이 생긴 세션의 163문항 핵심 사실 × 그 세션의 되돌린 쌍만.
                 새 Exp 0 의 출처 세션 포함 = 옛 판정 OR 이번 판정 (판정자마다)
  facts/judge_b  검색: 세 쌍이 바뀐 29문항 × 새 세 쌍
  corr/          Whisper 대조: 바뀐 29문항 중 전문가 문항의 whisper_medium_exp0 답(문항 × 6모델)을
                 새 Exp 0 과 같은 판정자로 다시 채점
  novelty/       되돌린 쌍 중 (질문, 답)이 이미 채점된 쌍과 글자까지 같지 않은 것. 폐쇄형 답이 없는 질문 목록과
                 채점 입력은 폐쇄형 답을 받은 뒤 `novelty-grade` 로 만든다

입력에는 조건·모델 식별자가 없다. id 는 난수 또는 순번, 대응표는 map 파일에만 둔다.

    python scripts/rag/v032_build_judging.py build
    python scripts/rag/v032_build_judging.py novelty-grade   # 폐쇄형 답 두 벌이 다 모인 뒤
"""
import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from primary_analysis import load_corpus  # noqa: E402

R = Path("paper_works/1′speech_corpus_rag/report")
OUT = R / "261222_v032_update"
REB = R / "261221_exp0_rebuild"
DOMS = ("medical", "finance")
CONDS = ("exp0", "exp1_1", "exp1_2", "exp2")
FORBIDDEN = {"model", "provider", "generator", "cond", "condition", "experiment", "exp_id", "domain",
             "cell", "cell_id", "group", "source", "origin", "treatment", "judge_target", "session", "si_seq"}
QS = {q["id"]: q for q in map(json.loads, (R / "260828_question_expansion/endpoint_qa_163.jsonl")
                             .read_text(encoding="utf-8").strip().split("\n"))}
DROP = json.loads((REB / "dropped_pairs.json").read_text(encoding="utf-8"))
CTX = json.loads((REB / "contexts.json").read_text(encoding="utf-8"))


def facts():
    f = {}
    for d in ("261029_evidence_decomposition", "261221_excluded48_facts"):
        for p in sorted((R / d / "facts").glob("facts_*.json")):
            f.update(json.loads(p.read_text(encoding="utf-8")))
    assert set(f) == set(QS), (len(f), len(set(QS) - set(f)))
    return f


def rid(rng, used, n=8):
    while True:
        s = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(n))
        if s not in used:
            used.add(s)
            return s


def dump(path, rows):
    leak = {k for r in rows for k in r if k in FORBIDDEN}
    assert not leak, leak
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")


def build_facts():
    rng, used, F = random.Random(4468), set(), facts()
    by_sess = defaultdict(list)
    for j, p in enumerate(DROP):
        by_sess[(p["domain"], p["session"])].append(j)
    items, amap = [], {}
    for (d, s), js in sorted(by_sess.items()):
        sq = [q for q in QS.values() if q["domain"] == d and str(q["si_seq"]) == s]
        if not sq:
            continue
        rng.shuffle(js)
        uid = rid(rng, used)
        fl, fmap = [], {}
        for q in sq:
            for k, t in enumerate(F[q["id"]]):
                fl.append({"fid": f"F{len(fl) + 1}", "fact": t})
                fmap[fl[-1]["fid"]] = [q["id"], k]
        pl = [{"pid": f"P{n + 1:03d}", "q": DROP[j]["question"], "a": DROP[j]["answer"]} for n, j in enumerate(js)]
        items.append({"uid": uid, "facts": fl, "pairs": pl})
        amap[uid] = {"domain": d, "si_seq": s, "facts": fmap, "pairs": {f"P{n + 1:03d}": j for n, j in enumerate(js)}}
    rng.shuffle(items)
    for b in range(0, len(items), 6):
        dump(OUT / "facts/judge_a" / f"batch_{b // 6 + 1:03d}.json", items[b:b + 6])
    (OUT / "facts/map_a.json").write_text(json.dumps(amap, ensure_ascii=False, indent=0))

    items, bmap = [], {}
    for q, c in sorted(CTX.items()):
        order = list(range(3))
        rng.shuffle(order)
        uid = rid(rng, used)
        pl = [{"pid": f"P{n + 1}", "q": c["new_pairs"][o][0], "a": c["new_pairs"][o][1]} for n, o in enumerate(order)]
        items.append({"uid": uid, "facts": [{"fid": f"F{k + 1}", "fact": t} for k, t in enumerate(F[q])], "pairs": pl})
        bmap[uid] = {"qid": q, "pairs": {f"P{n + 1}": c["new"][o] for n, o in enumerate(order)}}
    rng.shuffle(items)
    for b in range(0, len(items), 10):
        dump(OUT / "facts/judge_b" / f"batch_{b // 10 + 1:03d}.json", items[b:b + 10])
    (OUT / "facts/map_b.json").write_text(json.dumps(bmap, ensure_ascii=False, indent=0))
    na = sum(len(v["facts"]) for v in amap.values())
    print(f"(a) 세션 {len(amap)} / 사실 {na} / 되돌린 쌍 {sum(len(v['pairs']) for v in amap.values())}  (b) 문항 {len(bmap)}")


def build_corr():
    exp_q = sorted(q for q in CTX if QS[q]["origin"] == "base43")
    items = []
    for run in ("260827_rag_ablation", "260828_rag_expand"):
        d = R / run / "judge_inputs"
        m = json.loads((d / "correctness_map.json").read_text())
        for it in json.loads((d / "correctness_batch.json").read_text(encoding="utf-8")):
            c = m[it["jid"]]
            if c["qid"] in exp_q and c["cond"] == "whisper_medium_exp0":
                items.append(({"qid": c["qid"], "model": c["model"], "cond": c["cond"]}, it["question"], it["gold"], it["answer"]))
    assert len(items) == len(exp_q) * 6 == len({tuple(i[0].values()) for i in items}), len(items)
    random.Random(4469).shuffle(items)
    mp, rows = {}, []
    for i, (k, q, g, a) in enumerate(items, 1):
        mp[f"w{i:04d}"] = k
        rows.append({"jid": f"w{i:04d}", "question": q, "gold": g, "answer": a})
    dump(OUT / "corr/batch_001.json", rows)
    (OUT / "corr/map.json").write_text(json.dumps(mp, indent=0))
    print(f"Whisper 재채점: 전문가 문항 {len(exp_q)} × 6모델 = {len(rows)}")


def judged_pairs():
    """이미 신규성 판정을 받은 (질문, 답) -> novelty_map 키 목록"""
    nm = json.loads((R / "260906_novelty_cross/judge_inputs/novelty_map.json").read_text())
    corp = {(c, d): load_corpus(c, d) for c in CONDS for d in DOMS}
    out = defaultdict(list)
    for jid, v in nm.items():
        u, a = corp[(v["cond"], v["domain"])][v["idx"]]
        out[(u.strip(), a.strip())].append(jid)
    return out


def build_novelty():
    qa = judged_pairs()
    qmap = json.loads((R / "260906_novelty_cross/question_map.json").read_text(encoding="utf-8"))
    inv = {v.strip(): k for k, v in qmap.items()}
    reuse, todo = {}, []
    for j, p in enumerate(DROP):
        k = (p["question"].strip(), p["answer"].strip())
        if k in qa:
            reuse[j] = qa[k]
        else:
            todo.append(j)
    newq = sorted({DROP[j]["question"].strip() for j in todo if DROP[j]["question"].strip() not in inv})
    cbq = [{"qid": f"x{i + 1:04d}", "question": q} for i, q in enumerate(newq)]
    dump(OUT / "novelty/closedbook_questions.json", cbq)
    (OUT / "novelty/plan.json").write_text(json.dumps({"reuse": reuse, "todo": todo, "old_qid": {
        str(j): inv.get(DROP[j]["question"].strip()) for j in todo}}, ensure_ascii=False, indent=0))
    print(f"신규성: 재사용 {len(reuse)} / 새 판정 {len(todo)} / 폐쇄형 새 질문 {len(cbq)}")


def novelty_grade():
    """폐쇄형 답(두 모델)과 우리 답으로 채점 입력을 만든다. 한쪽 모델의 답을 다른 쪽이 채점한다."""
    plan = json.loads((OUT / "novelty/plan.json").read_text())
    cbq = {x["question"]: x["qid"] for x in json.loads((OUT / "novelty/closedbook_questions.json").read_text(encoding="utf-8"))}
    old_s = {}
    for p in sorted(glob.glob(str(R / "260827_novelty_closedbook/closedbook/cb_*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                old_s[r["qid"]] = r.get("closedbook", "")
    old_g = {}
    for p in sorted(glob.glob(str(R / "260906_novelty_cross/closedbook_sol/*.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                old_g[r["qid"]] = r.get("closedbook", "")
    new = {m: {r["qid"]: r["closedbook"] for r in map(json.loads, open(OUT / f"novelty/closedbook_{m}.jsonl", encoding="utf-8")) if r}
           for m in ("sonnet", "gpt")}
    rows = {"by_gpt": [], "by_sonnet": []}            # by_gpt: gpt 가 sonnet 의 폐쇄형 답을 채점
    mp = {}
    for i, j in enumerate(plan["todo"], 1):
        p, oq = DROP[j], plan["old_qid"][str(j)]
        cs = old_s[oq] if oq else new["sonnet"][cbq[p["question"].strip()]]
        cg = old_g[oq] if oq else new["gpt"][cbq[p["question"].strip()]]
        jid = f"m{i:04d}"
        mp[jid] = j
        rows["by_gpt"].append({"jid": jid, "question": p["question"], "gold": p["answer"], "closedbook": cs})
        rows["by_sonnet"].append({"jid": jid, "question": p["question"], "gold": p["answer"], "closedbook": cg})
    for k, v in rows.items():
        dump(OUT / f"novelty/grade_{k}.json", v)
    (OUT / "novelty/grade_map.json").write_text(json.dumps(mp, indent=0))
    print("채점 입력", {k: len(v) for k, v in rows.items()})


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=("build", "novelty-grade"))
a = ap.parse_args()
if a.cmd == "build":
    build_facts()
    build_corr()
    build_novelty()
else:
    novelty_grade()
