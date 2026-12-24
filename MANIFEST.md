# Manifest

| File | Items | Size |
|---|---:|---:|
| `eval_questions/questions_sample.jsonl` | 10 | 6 KB |
| `sample_qa/exp0_finance.jsonl` | 25 | 16 KB |
| `sample_qa/exp0_medical.jsonl` | 25 | 14 KB |
| `sample_qa/exp1_1_finance.jsonl` | 25 | 15 KB |
| `sample_qa/exp1_1_medical.jsonl` | 25 | 13 KB |
| `sample_qa/exp1_2_finance.jsonl` | 25 | 17 KB |
| `sample_qa/exp1_2_medical.jsonl` | 25 | 14 KB |
| `sample_qa/exp2_finance.jsonl` | 25 | 14 KB |
| `sample_qa/exp2_medical.jsonl` | 25 | 16 KB |
| `verdicts/core_facts_final.jsonl` | 1,716 | 237 KB |
| `verdicts/cpt_coverage_final.jsonl` | 5,705 | 607 KB |
| `verdicts/novelty_final.jsonl` | 10,847 | 3,307 KB |
| `verdicts/novelty_map.json` | 10,695 | 973 KB |
| `verdicts/novelty_verdicts.jsonl` | 10,695 | 726 KB |
| `verdicts/quality_final.jsonl` | 200 | 44 KB |
| `verdicts/questions.json` | 163 | 18 KB |
| `verdicts/recall_at3.json` | 12 | 103 KB |
| `verdicts/retrieval_expanded_gpt.json` | 4,320 | 95 KB |
| `verdicts/retrieval_expanded_map.json` | 4,320 | 557 KB |
| `verdicts/retrieval_expanded_sonnet.json` | 4,320 | 96 KB |
| `verdicts/retrieval_expert_gpt.json` | 2,064 | 45 KB |
| `verdicts/retrieval_expert_map.json` | 2,064 | 216 KB |
| `verdicts/retrieval_expert_sonnet.json` | 2,064 | 46 KB |
| `verdicts/retrieval_final.jsonl` | 6,384 | 771 KB |

`SUPPLEMENT.md` holds the settings and checks that the paper mentions but does not report in full.

`code/` holds 39 scripts:

```
aggregate_ablation.py  aggregate_novelty_cross.py  build_judge_ablation.py  build_novelty_judge.py  build_provenance.py  build_release_package.py  check_lexical_confound.py  closedbook_prompt.py  closedbook_run.py  confound_decisive.py  cost_paper_sessions.py  cpt_generate.py  cpt_train.py  exp0_build_prompts.py  exp0_dropped_pairs.py  exp0_judge.py  judge_novelty.py  judge_run_ablation.py  make_figures.py  master_table.py  measure_pipeline_cost.py  merge_questions.py  mixed_effects.py  novelty_nonshared.py  primary_analysis.py  quality_session_ci.py  recall_at_k.py  reproduce_cpt.py  reproduce_retrieval.py  select_public_release.py  session_level.py  statlib.py  tost.py  v032_build_judging.py  v032_codex.py  v032_facts.py  v032_novelty.py  v032_numbers.py  variance_decomp.py
```

## Internal layout the scripts expect

```
paper_works/1.expert_qa/data/training/main/{cond}_{domain}.jsonl   corpora
paper_works/1.expert_qa/data/raw/{domain}/{si_seq}/                per-pair metadata
paper_works/1′speech_corpus_rag/report/{date}_{name}/             per-experiment outputs
pipeline/artifacts/expert_qa/intermediate/{run}/                   generation checkpoints (cost)
```
