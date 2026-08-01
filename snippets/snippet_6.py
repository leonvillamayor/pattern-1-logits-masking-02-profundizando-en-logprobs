logprobs = torch.log_softmax(scores, dim=-1)
umbral = -8.0  # logprob demasiado bajo = palabra "improbable"
mask = logprobs < umbral
scores[mask] = float("-inf")  # vetamos esos tokens