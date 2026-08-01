import torch

def __call__(self, input_ids, scores):
    for tid in range(scores.shape[-1]):
        text = self.tokenizer.decode([tid])
        if text and text[0].isupper():
            scores[:, tid] += 1.5  # bonus en escala logit
    return scores