from transformers import LogitsProcessor

class LogitsRulesProcessor(LogitsProcessor):
    def __init__(self, tokenizer, rules):
        self.tokenizer = tokenizer
        self.rules = rules

    def __call__(self, input_ids, scores):
        # aquí llegan los logits "crudos" del modelo
        # scores.shape == (batch_size, vocab_size)
        ...
        return scores  # los logits ya modificados