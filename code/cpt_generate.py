#!/usr/bin/env python3
"""Closed-book answers from the base model or the base model plus a LoRA adapter.

Every model uses the same format: three examples on unrelated topics as a few-shot prompt, then
"질문: ...\n답변:", greedy decoding, at most 320 new tokens, cut before the first "\n질문" so that a pair the
model continues writing is dropped.

Input jsonl: {"id", "question"}   Output jsonl: {"qid", "answer", "raw"}
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

FEWSHOT = (
    "질문: 한반도에서 가장 높은 산은 무엇인가요?\n"
    "답변: 한반도에서 가장 높은 산은 해발 2,744미터의 백두산입니다.\n\n"
    "질문: 물이 끓는 온도는 기압에 따라 어떻게 달라지나요?\n"
    "답변: 기압이 낮아지면 끓는점도 낮아집니다. 1기압에서 물은 섭씨 100도에서 끓지만 높은 산에서는 그보다 낮은 온도에서 끓습니다.\n\n"
    "질문: 훈민정음은 언제 반포되었나요?\n"
    "답변: 훈민정음은 세종대왕이 1446년에 반포했습니다.\n\n"
)


def cut(s: str) -> str:
    i = s.find("\n질문")
    return (s if i < 0 else s[:i]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=320)
    args = ap.parse_args()
    if Path(args.out).exists():
        print("skip", args.out)
        return
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    qs = [json.loads(line) for line in open(args.questions, encoding="utf-8")]
    res = []
    for i in range(0, len(qs), args.bs):
        chunk = qs[i:i + args.bs]
        enc = tok([FEWSHOT + f"질문: {q['question']}\n답변:" for q in chunk], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for q, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
            raw = tok.decode(g, skip_special_tokens=True)
            res.append({"qid": q["id"], "answer": cut(raw), "raw": raw})
    tmp = Path(args.out + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res), encoding="utf-8")
    tmp.rename(args.out)
    print("wrote", len(res), args.out)


if __name__ == "__main__":
    main()
