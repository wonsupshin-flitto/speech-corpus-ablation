# Closed-book answers after continued pretraining

Every model, the base model and each trained model, receives the same few-shot prompt: three question-answer
examples on topics unrelated to medicine and finance, then the evaluation question. Decoding is greedy with at
most 320 new tokens, and the answer is cut before the first `\n질문` so that a pair the model continues writing
is dropped. `code/cpt_generate.py` builds the prompt.

```
질문: 한반도에서 가장 높은 산은 무엇인가요?
답변: 한반도에서 가장 높은 산은 해발 2,744미터의 백두산입니다.

질문: 물이 끓는 온도는 기압에 따라 어떻게 달라지나요?
답변: 기압이 낮아지면 끓는점도 낮아집니다. 1기압에서 물은 섭씨 100도에서 끓지만 높은 산에서는 그보다 낮은 온도에서 끓습니다.

질문: 훈민정음은 언제 반포되었나요?
답변: 훈민정음은 세종대왕이 1446년에 반포했습니다.

질문: {question}
답변:
```
