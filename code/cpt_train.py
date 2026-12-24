#!/usr/bin/env python3
"""Continued pretraining on one corpus with LoRA adapters (see SUPPLEMENT.md, Section 10).

LoRA on every linear layer, rank 16, alpha 32, dropout 0.05, adapter weights in fp32 with bf16 autocast,
AdamW, 3% warmup then cosine decay. The loss covers the whole text. Adapters are saved at the listed epochs
and not merged.

Input jsonl: {"text": "..."}, one line per pair ("질문: {question}\n답변: {answer}").
Output (--out): adapter_ep{N}/, metrics.jsonl (mean loss per epoch), config.json, train_stats.json
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--save-epochs", default="5,10,20")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--r", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=1))
    save = {int(x) for x in args.save_epochs.split(",")}
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    # Recompute activations to fit batch 8 in memory; the result is the same
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    print("lora params", sum(p.numel() for p in params), flush=True)

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    ex = [(tok(r["text"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id])[:args.max_len] for r in rows]
    print("examples", len(ex), "tokens", sum(map(len, ex)), "truncated", sum(len(x) == args.max_len for x in ex), flush=True)
    spe = math.ceil(len(ex) / args.bs)
    total = spe * args.epochs
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0, log = time.time(), (out / "metrics.jsonl").open("w")
    for ep in range(1, args.epochs + 1):
        order = list(range(len(ex)))
        rng.shuffle(order)
        tot, n = 0.0, 0
        for i in range(0, len(order), args.bs):
            chunk = [ex[j] for j in order[i:i + args.bs]]
            L = max(map(len, chunk))
            ids = torch.full((len(chunk), L), pad)
            lab = torch.full((len(chunk), L), -100)
            mask = torch.zeros((len(chunk), L), dtype=torch.long)
            for k, x in enumerate(chunk):
                ids[k, :len(x)], lab[k, :len(x)], mask[k, :len(x)] = torch.tensor(x), torch.tensor(x), 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=lab.cuda()).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(), sched.step(), opt.zero_grad(set_to_none=True)
            tot, n = tot + loss.item(), n + 1
        log.write(json.dumps(dict(epoch=ep, loss=round(tot / n, 5), lr=sched.get_last_lr()[0],
                                  sec=round(time.time() - t0, 1))) + "\n")
        log.flush()
        if ep in save:
            model.save_pretrained(out / f"adapter_ep{ep}")
        print("epoch", ep, round(tot / n, 4), flush=True)
    (out / "train_stats.json").write_text(json.dumps(dict(
        steps=total, train_sec=round(time.time() - t0, 1),
        peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), gpu=torch.cuda.get_device_name()), indent=1))


if __name__ == "__main__":
    main()
