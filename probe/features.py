import numpy as np
import torch

ENTROPY_FEATURES = ("first_entropy", "mean_entropy", "max_entropy", "mean_nll", "max_nll")
ATTENTION_FEATURES = ("question_share", "answer_share", "entropy")


def token_uncertainty(logits: torch.Tensor) -> tuple[int, float, float]:
    """Greedy token, entropy of the distribution in nats, negative log-probability of that token."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    token = int(log_probs.argmax())
    entropy = -(log_probs.exp() * log_probs).nan_to_num().sum().item()
    return token, entropy, -log_probs[token].item()


def entropy_features(entropies: list[float], nlls: list[float]) -> np.ndarray:
    return np.array(
        [entropies[0], np.mean(entropies), np.max(entropies), np.mean(nlls), np.max(nlls)],
        dtype=np.float32,
    )


def attention_features(
    attention: torch.Tensor, question_start: int, answer_start: int
) -> np.ndarray:
    """Summarises attention rows of shape (layers, heads, context) per head: mass on the
    question, mass on the answer generated so far, and entropy in nats."""
    attention = attention.float()
    question = attention[..., question_start:answer_start].sum(-1)
    answer = attention[..., answer_start:].sum(-1)
    entropy = -(attention * attention.clamp_min(1e-12).log()).sum(-1)
    return torch.stack([question, answer, entropy], dim=-1).numpy().astype(np.float32)
