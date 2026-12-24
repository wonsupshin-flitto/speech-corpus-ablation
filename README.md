# Speech corpora and retrieval: what preprocessing and refinement buy

Reproducibility package for the paper above.

The paper ablates two stages of a pipeline that turns conference speech into
question–answer pairs, and measures the four resulting corpora three ways:
corpus quality, retrieval utility, and knowledge novelty.

## What is here

| Folder | Contents |
|---|---|
| `sample_qa/` | **200 corpus pairs** — 25 per condition per domain, eight files |
| `eval_questions/` | **10 evaluation questions** with their reference answers |
| `verdicts/` | Per-item judge verdicts for every instrument, with the id maps that attach each verdict to a model, domain, question, and condition. The `*_final` files hold the verdicts behind every number in the current version |
| `code/` | The scripts that produce every number and figure in the paper |
| `prompts/` | The judge and closed-book prompts, verbatim |
| `SUPPLEMENT.md` | Pipeline settings and cost, the quality rubric, the continued-pretraining settings, and the further checks the paper mentions but does not report in full |

## The samples are filtered, not random

The source sessions are third-party conference talks. We release pairs and
questions that read as **domain knowledge on its own**, and drop anything that
points back at the talk or at a company. A pair is dropped when it contains

- contact-like strings (phone, national ID, account, email, URL),
- a reference to a person (`강연자`, `교수님`, a name plus `씨`/`님`),
- a reference to the occasion (`오늘`, `이번 발표`, `저희`, `이 슬라이드`),
- an organization or case identifier (`○○병원`, `주식회사`, `증례 3`), or
- a company's own business figures (`16,000가구`, `매출`, `고객사`, a company
  name such as `퀀텀 머신즈라는 기업`, an amount in won).

Among what survives we take the pairs whose wording is least tied to a
particular talk. `code/select_public_release.py` is the filter, and it runs
deterministically: the same input gives the same 200 pairs.

**The same filter runs on all four conditions, with no per-condition tuning.**
Pass rates are 72.3, 71.4, 71.0, and 69.9 percent for Exp 0, Exp 1-1, Exp 1-2,
and Exp 2. Nothing in the selection uses answer length, judge score, or any
other quality signal, so the sample does not favor one condition over another.

Because the sample is filtered, it is **not a random draw** from the corpora.
Use it to see what the pipeline produces and how the four conditions differ in
kind. Do not use it to estimate corpus-level statistics.

## Verdicts without text

`verdicts/` holds `{item id: verdict}` and `{item id: (model, domain, question
id, condition)}` as separate files. Joining them reproduces every contrast in
the paper. We do not release the judge input batches, because those carry the
questions, reference answers, and model answers in full, and with them the talk
content.

The separation is also how the judging ran. No judge saw which model or
condition produced an answer.

## Final verdict tables

Five files in `verdicts/` hold the verdicts behind every number in the current
version of the paper. They carry ids, labels, and scores only, no text.

| File | One row per | Used for |
|---|---|---|
| `retrieval_final.jsonl` | answer: model, question id, condition, label from each judge | retrieval accuracy (§6) |
| `questions.json` | question: domain, session, expert or model-written, wording gap | session resampling and the wording filter |
| `novelty_final.jsonl` | corpus pair: condition, domain, session, the three verdicts of each judge | novelty (§7) |
| `core_facts_final.jsonl` | core fact × condition: found in the source session, found in the retrieved pairs, per judge | core facts (§8) |
| `quality_final.jsonl` | sampled pair: condition, domain, session, scores of the four LLM judges and the domain experts | quality scores (§5) |

In 27 sessions, a fact-check step after Phase 2, which the design leaves off,
had run on Exp 0 alone and removed 152 pairs. We restored them. The 29 questions
whose retrieved Exp 0 pairs changed were rejudged in every condition in a later
round (`"round": "restored"`, judged by `gpt-5.6-sol` and `claude-sonnet-5-5`).
The other retrieval files in `verdicts/` are the original rounds and stay for
reference.

## Reproducing the numbers

```
python code/reproduce_retrieval.py   # runs from this package alone
python code/reproduce_cpt.py         # continued pretraining, also from this package alone
```

`reproduce_retrieval.py` needs only NumPy and the two files above. It prints the
mean accuracy per condition, the stage contrasts with their session-resampled
intervals and p-values, the wording-filter threshold, and the filtered contrasts,
as reported in the paper.

The other numbers come from these scripts:

```
python code/v032_numbers.py          # retrieval, corpus statistics, wording filter
python code/v032_novelty.py          # novelty
python code/v032_facts.py            # core facts
python code/quality_session_ci.py    # quality-score intervals
python code/cost_paper_sessions.py   # cost per session
```

They read the internal layout described in `MANIFEST.md`. Paths that point at
the full corpora will not resolve from this package alone; the verdict files are
what make the analysis reproducible here.

## Terms

Two licenses, because the two kinds of content carry different constraints.

| What | License | File |
|---|---|---|
| `code/` | MIT | `LICENSE-code` |
| `sample_qa/`, `eval_questions/`, `verdicts/` | CC BY-NC 4.0 | `LICENSE-data` |

`LICENSE` at the top level says which file governs what. We do not set a single
repository-wide license, because one label would misstate one half or the other.

The sessions come from service data where speakers consented to research and
non-commercial use, so the data carries a non-commercial term. That term is not
an open-source or open-data license, and we do not describe it as one. The
analysis code carries no such constraint and is MIT.
