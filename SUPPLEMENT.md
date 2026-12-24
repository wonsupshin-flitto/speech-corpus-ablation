# Supplementary material

This document holds the settings and checks that the paper mentions but does not
report in full. Section and table names refer to the paper.

## 1. Pipeline settings

**Phase 0.** The rewriting model reads five transcript sentences at a time at
temperature 0. It receives the in-house transcript, two transcripts of the same
audio from `gpt-4o-transcribe` and ElevenLabs, and entity candidates retrieved
from a domain knowledge base with k = 3 and a similarity floor of 0.15. Entity
extraction runs on `mimo-v2-flash`. When a batch fails, the pipeline keeps the
original sentences and continues. The rewriting model was `claude-sonnet-4` and
later `claude-haiku-4-5`.

**Generation.** All four conditions use the same generation step, through
OpenRouter. `claude-sonnet-4` plans the question types and summarizes the
session. An ensemble of `claude-sonnet-4` and `mimo-v2-pro` writes the pairs.
Among the pairs we can trace to a generation record, `claude-sonnet-4` wrote
51%, 52%, 54%, and 55% in Exp 0, 1-1, 1-2, and 2, and `mimo-v2-pro` the rest.

**Phase 2.** Six steps run in order. Two remove near-duplicates by embedding
similarity, one scores pairs with a judge, two drop pairs whose wording is tied
to the session, and one rewrites the pairs the judge rejected. The judge is a
single model, `gpt-5.2`, at temperature 0. It scores four dimensions from 0 to
10. A pair passes when every dimension reaches 7.0 and fails when any falls
below 4.0. In between it is marked for human review. Every pair that does not
pass, failed or marked alike, enters a refinement loop of at most three rounds,
which stops early when the pair passes, when the score drops, or when the gain
falls below 0.5. The export keeps passed and refined pairs and drops the rest,
so no pair waits on a human. Deduplication uses embedding similarity, at 0.95 in
the early pass and 0.85 in the late one.

**Table S1.** Where the pairs of the corpus without Phase 2 stand in the corpus
with it, matched on exact question text. Columns name the two contrasts that
toggle Phase 2 alone.

| Pair without Phase 2 | 0 → 1-2 | 1-1 → 2 |
|---|---:|---:|
| Unchanged, character for character | **67.8%** | **64.2%** |
| Kept, answer reworded | 0.7% | 1.0% |
| Kept, answer expanded | 0.2% | 0.4% |
| Kept, a fact changed | <0.1% | 0.1% |
| No pair with the same question | 31.2% | 34.3% |

**Cost accounting.** We price the recorded calls of the runs that built our 40
sessions from their prompt and completion tokens at the provider's public
per-token rates, with `mimo-v2-pro` at the rate of its listed successor. Over
the 40 sessions, language-model calls cost $49 without Phase 0 and $93 with it,
or $1.23 and $2.33 per session on average, so Phase 0 almost doubles the cost.
The median ratio per session is 1.71. Per generated pair, generation costs about
$0.017 and Phase 0 about $0.017. Phase 0 also sends the audio to the two
commercial ASR models. The logs do not record that cost, and it applies only to
Phase 0. Phase 0 runs for a median of 22 minutes per session. In a re-run on six
earlier generation runs, the Phase 2 judge costs about $0.006 per pair, not
counting the rewriting rounds.

**Sessions.** Medical sessions cover surgery, cardiology, endocrinology,
dentistry, and oncology. Finance sessions cover venture capital, banking,
fintech, AI policy, and trade. Segments spoken in another language are kept in
that language rather than translated.

## 2. Restoring Exp 0 and the later judging round

In 27 sessions, a fact-check step after Phase 2, which the design leaves off,
had run on Exp 0 alone and removed 152 pairs, 85 in medicine and 67 in finance.
We restored them, and every retrieval, novelty, and continued-pretraining
result uses the restored corpus. The quality sample for Exp 0 was drawn before the restoration, from the
other 2,663 pairs.

Restoring the pairs changed the three retrieved Exp 0 pairs of 29 questions.
Every condition of those 29 questions was scored in a later round, in which
`claude-sonnet-5-5` took the place of `claude-sonnet-5`, so the two sides of a
contrast always share their judges. For novelty, `claude-sonnet-5-5` took the
place of `claude-sonnet-5` for 48 of the restored Exp 0 pairs, both in answering
their 44 new questions and in grading.

## 3. Quality rubric

**Table S2.** The quality rubric. Each dimension runs 1 to 5, where 1 is very
poor, 3 acceptable, and 5 excellent. Raters are told not to reward length, since
a long recall answer is still shallow. A sixth dimension checks whether the
difficulty and type labels match the content. It rates the labels rather than
the pair, so it stays out of the average.

| Dimension | What the rater judges |
|---|---|
| Faithfulness | The answer is factually right and invents nothing. |
| Domain accuracy | The medical or finance content is right. |
| Question quality | The question is worth learning from. Plain recall scores 1–2, reasoning or synthesis 4–5. |
| Answer depth | The answer lists facts (1–2) or reasons through cause, comparison, or synthesis (4–5). |
| Coherence | The answer addresses the question it was asked. |

**Table S3.** Quality scores by scoring source. The first two rows repeat
Table 1 of the paper. The third averages only the two frontier-tier judges,
`opus-4.7` and `gpt-5.4`.

| Source | Exp 0 | Exp 1-1 | Exp 1-2 | Exp 2 |
|---|---:|---:|---:|---:|
| 4 LLM judges | 3.81 | 3.90 | 3.84 | **3.99** |
| 6 human experts | 3.36 | 3.46 | 3.46 | **3.58** |
| 2 frontier judges | 3.41 | 3.50 | 3.45 | **3.65** |

## 4. Why novelty had little room

**Table S4.** Percent of pairs whose core content the closed-book answer misses.
Model names abbreviate `claude-sonnet-5` and `gpt-5.6-sol`. Every row already
requires the grounded and correct axes, and a pair clears those only when both
models say yes. The last two rows are the lenient and strict counts of the
novelty setup. Only the strict count appears in Table 1 of the paper, since the
two gating axes barely move and the two models agree closely.

| Missed by | Exp 0 | Exp 1-1 | Exp 1-2 | Exp 2 |
|---|---:|---:|---:|---:|
| `sonnet-5` | 45.6 | 44.3 | 46.0 | 44.6 |
| `gpt-5.6` | 46.4 | 45.9 | 47.1 | 47.3 |
| either model | 55.8 | 54.2 | 56.1 | 55.3 |
| both models | 36.2 | 36.1 | 36.9 | 36.5 |

We built this measure expecting Exp 0 to carry transcription errors and filler,
which appear in no reference and so count as novel. That is not what happened.
The grounding axis stays near 99.6% everywhere, and it is a sensitive check
rather than one that always passes (Section 5). There was almost no noise to
filter, because Exp 0 is not a raw transcript. Phase 1 runs in every condition,
so even Exp 0 is QA that a language model wrote from the transcript. Filler and
recognition errors rarely survive that step. The starting point was clean, so
the two stages had little room to help.

**Non-shared pairs.** Phase 2 leaves most pairs untouched, so a contrast over all
pairs mixes those that can differ with those that cannot. Restricting to pairs
that appear in only one side of a contrast keeps the pairs that can differ.

**Table S5.** Effective novelty under the strict count, in percentage points.
Shared is the share of pairs whose question appears on both sides, which runs
slightly above the share left unchanged character for character (Table S1). The
last two columns score all pairs and then only the pairs one side does not
share.

| Contrast | Shared | All pairs | Non-shared |
|---|---:|---:|---:|
| Exp 0 → Exp 1-2 | 69% | +0.7 | +2.7 |
| Exp 1-1 → Exp 2 | 66% | +0.4 | +2.2 |

The non-shared intervals are [−1.7, +7.5] and [−1.5, +6.3], both covering zero.
On shared pairs the contrast is +0.10 and +0.04 points, confirming that
identical text receives near-identical judgments.

## 5. Confound checks

**Lexical drift under Phase 0.** Phase 0 rewrites the transcript, so the corpus
wording may move away from the wording of an incoming question. Retrieval could
then fail for reasons unrelated to content quality. We measure the drift as
character 3-gram overlap between each question and the three passages it
retrieves, averaged over the three. Overlap falls from 0.0505 in Exp 0 to 0.0472
in Exp 1-1, 0.0468 in Exp 1-2, and 0.0451 in Exp 2. The intervals for the Exp 1-2
and Exp 2 drops exclude zero.

The drift explains little. Across questions and corpora, the change in overlap
correlates with the change in accuracy at r = 0.14, which explains about two
percent of the variance. Regressing accuracy change on overlap change and
reading the intercept gives −0.037 [−0.075, +0.001] for Phase 0 alone,
+0.029 [+0.005, +0.056] for Phase 2 alone, and −0.006 [−0.049, +0.035] for both.
Both single stages keep their sign after the confound is controlled.

**Transcript quality interaction.** The gap between the in-house transcript and
Whisper-medium is +0.048 [−0.046, +0.144] with both stages off and +0.027
[−0.087, +0.135] with both on. The difference between the two gaps is +0.021
[−0.139, +0.178]. The 43 questions come from 18 sessions, so detecting a change
of this size would need more sessions. On the 34 expert questions that pass the
wording filter, the stages-off gap reads +0.022 [−0.085, +0.111], and that
interval also includes zero.

**Does the grounding axis fire?** A dimension that returns true on 99.6% of pairs
could be measuring nothing. It is not. The two judges flag 35 and 14 pairs, and 5
of those overlap, against 0.05 expected by chance. The flagged text is genuine
transcription damage, not arbitrary text. The axis is sensitive; the signal is
small because there is little noise to find.

## 6. Checks on the evaluation questions

**Verbatim overlap with the transcripts.** The transcripts the question writer
read are the corrected ones, not the raw ASR output, so they could sit closer to
the refined corpora. We measure how much of each corpus appears verbatim in
those transcripts. The four corpora sit within 1.7 points of one another, at
30.1, 29.8, 28.4, and 28.6 percent for Exp 0, Exp 1-1, Exp 1-2, and Exp 2, so
this possible lean does not appear in the corpora as a whole.

**Session-level recall.** Each question was written from one session's
transcript, so the pairs that can answer it are the pairs generated from that
session. We score a question as a hit when at least one of the top three
retrieved pairs comes from its own session. We use the session rather than the
individual pair because the four corpora share almost no pairs once Phase 0 is
on, which leaves the session as the only coordinate that survives every
condition. Provenance comes from the directory layout of the generation output,
and it resolves 99.7 to 100% of corpus pairs. The retriever, the index, and k
match the generation experiment. The Exp 0 minus Exp 2 gap is +0.0 points on the
expert questions and +2.5 on the model-written ones, and the difference between
those gaps is [−4.9, +9.3], which covers zero. We detect no difference in
session-level recall between the two question sets.

**Phase 0 coverage.** Phase 0 runs in batches, and a failed batch would leave the
original sentences in place and weaken the treatment. Across the 61 runs with
recorded metadata, all 5,182 batches returned a response, and every run logged
processing for the full transcript, a median of 419 sentences. Phase 0 covered
every session it was applied to.

**Validating the correctness axis.** Effective novelty requires a pair to pass a
*correct* check, so we test that check against independent raters. We draw 120
pairs on which the two judges agreed, 60 called correct and 60 called incorrect,
and give them to two raters who see only the question and the answer, with no
judge verdict and no condition label. Of the 60 pairs the judges called correct,
the raters confirm 60 and 59. Of the 60 called incorrect, they confirm 39 and 47,
so the judges reject somewhat more than independent raters would. The correct
axis removes 1,062 of the 10,847 pairs, so this over-rejection reaches a few
percent of the set at most, and it pushes effective novelty down rather than up.
The two raters agree with each other on 92.5% of the sample.

## 7. Statistical checks

**Do the two stages add up?** Taken alone the rewrite gives −0.045 and the filter
+0.023. Those would sum to −0.022, while running both gives −0.016. The
interaction contrast, Exp 2 minus Exp 1-1 minus Exp 1-2 plus Exp 0, is +0.006
[−0.048, +0.057], p = 0.83. We cannot reject additivity.

**Mixed-effects check.** We refit the three ablation contrasts on the difference
for each question, averaged over the six models, with a domain effect and a
random effect for session. A contrast can then differ from one session to the
next. Each estimate is close to the one it replaces (Table S6). Under this fit
the rewrite interval includes zero, with p = 0.081, so no contrast passes the
corrected level under either analysis.

**Table S6.** The three ablation contrasts under both analyses, with 95%
intervals. Session resampling draws the 40 sessions with replacement within each
domain. The mixed-effects fit lets the contrast differ from session to session.

| Contrast | Session resampling | Mixed effects |
|---|---|---|
| Exp 1-1 vs. Exp 0 | −0.045 [−0.086, −0.006] | −0.045 [−0.096, +0.006] |
| Exp 1-2 vs. Exp 0 | +0.023 [−0.000, +0.048] | +0.023 [−0.003, +0.049] |
| Exp 2 vs. Exp 0 | −0.016 [−0.059, +0.025] | −0.016 [−0.064, +0.033] |

**Why not resample cells?** We decompose the variance of the Exp 2 minus Exp 0
cell means into a between-cell and a within-cell part. The between-cell part is
zero. The observed variance of cell means, 0.0016, is smaller than the
within-cell variance divided by the number of questions. The twelve cells are
therefore not distinguishable from one another, and the clustering that matters
is at the question and session level, not the model level.

## 8. Additional observations

**Answer length.** Judges can reward a longer answer, so the gain from supplying
a corpus could be an artifact of answer length. It is not. Answers written with
the corpus are shorter than closed-book ones, 237 characters against 342, and
they score higher.

**How models fail under wrong-domain retrieval.** Models fail in two ways. Four
of the six stop answering and score near zero, 0.024 and 0.000 for Qwen at 4B
and 9B, 0.059 for Gemma and 0.062 for Llama. EXAONE keeps answering and lands
near its own closed-book baseline, 0.197 against 0.206 at 2.4B and 0.197 against
0.256 at 7.8B. Every model scores at or below its baseline, so the drop is not
one family's artifact.

## 9. Whisper-medium transcripts

Two of the eight retrieval conditions use corpora built from Whisper-medium
transcripts instead of the in-house transcript. Neither gap is detectable on the
43 expert questions. The gap is +0.048 [−0.046, +0.144] with both stages off and
+0.027 [−0.087, +0.135] with both on, positive in 9 and 8 of 12 cells. Section 5
gives the interaction test and the filtered counterpart. The Whisper-medium word
error rate against the in-house transcript runs from 21 to 37 percent, and its
character error rate from 8 to 15. Korean scoring counts a whole word wrong for
a one-character slip, so the word-level figure overstates how far the two
transcripts sit apart.

## 10. Continued pretraining

**Training.** For each corpus and domain we continue pretraining Qwen3-4B-Base
with LoRA adapters on every linear layer: rank 16, alpha 32, dropout 0.05,
adapter weights in fp32 with bf16 autocast. Each pair becomes one text,
`질문: {question}\n답변: {answer}`, and the loss covers the whole text. The
learning rate is 3e-4 with a 3% warmup and cosine decay, the batch size 8, the
maximum length 512 tokens, and training runs for 20 epochs with gradient
checkpointing. Adapters are saved after 5, 10, and 20 epochs. Every corpus is
trained with seeds 1337, 1338, and 1339, 24 runs in all. Training loss after
5 epochs is 0.27 to 0.31 and after 20 epochs 0.045 to 0.056. `code/cpt_train.py`
is the training script.

**Answers.** Each trained model answers every evaluation question with no
documents, and only the answers to its own domain's questions are scored. The
base model answers once. `prompts/cpt_generation.md` gives the prompt and
`code/cpt_generate.py` the generation script.

**Scoring.** The core facts are those of the core-fact analysis in the paper,
429 in all. Two judges, `claude-sonnet-5-5` and `gpt-5.6-sol`, decide for each
core fact whether the answer states it, following
`prompts/cpt_coverage_judge.md`. Judge inputs carry random identifiers and no
corpus, seed, or epoch. The two versions of the same question go to different
batches. An answer's closed-book coverage is the share of its question's core
facts that it states, averaged over the two judges.

**Reproducing the numbers.** `verdicts/cpt_coverage_final.jsonl` holds every
verdict, and `python code/reproduce_cpt.py` reproduces Table 3 of the paper,
the 20-epoch table in its appendix, and the checkpoint choice.

