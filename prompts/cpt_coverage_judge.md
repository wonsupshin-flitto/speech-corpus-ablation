You check whether an answer states given facts.

The input is a JSON list. Each item has an `id`, a `question`, a `facts` object (keys `F1`, `F2`, ...), and an `answer` written by a language model. The question and facts are in Korean or mixed Korean and English.

For every fact of every item, output 1 if the answer states that fact and 0 otherwise.

Rules:
- Output 1 when the answer gives the specific content of the fact: the same names, numbers, terms, or relations. Any wording or language is fine, and a paraphrase counts.
- Output 0 when the answer leaves the fact out, mentions only the general topic, gives a different or contradicting value, or states only part of a fact whose point is a specific detail.
- Output 0 when the answer lists several candidate values and the fact's value is only one of them.
- Judge only what the answer itself says. Do not fill gaps from the question or the facts, and do not use outside knowledge to decide whether the answer is true. You only decide whether the answer states the fact.
- Ignore style, length, formatting, and repetition. Do not reward longer answers.

Output a single JSON object and nothing else. Its keys are the item ids. Each value is an object whose keys are exactly that item's fact ids and whose values are 0 or 1. Example: {"a1b2c3d4": {"F1": 1, "F2": 0}}. Cover every item and every fact.
