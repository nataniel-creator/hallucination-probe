import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe import data, features

SIGNALS_FILE = "signals.npz"
ANSWERS_FILE = "answers.jsonl"


class Capture:
    """Records, for the last position of one forward pass, the output of every layer
    and the attention row of every head."""

    def __init__(self, layers: nn.ModuleList):
        self._layers = layers
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._hidden: list[torch.Tensor] = []
        self._attention: list[torch.Tensor] = []

    def __enter__(self) -> "Capture":
        self._hidden.clear()
        self._attention.clear()
        for layer in self._layers:
            self._handles.append(layer.register_forward_hook(self._on_layer))
            self._handles.append(layer.self_attn.register_forward_hook(self._on_attention))
        return self

    def __exit__(self, *exc) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _on_layer(self, module, args, output) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        self._hidden.append(hidden[0, -1].detach().float().cpu())

    def _on_attention(self, module, args, output) -> None:
        weights = output[1]
        if weights is None:
            raise RuntimeError("attention weights unavailable; load the model with eager attention")
        self._attention.append(weights[0, :, -1].detach().float().cpu())

    @property
    def hidden(self) -> torch.Tensor:
        """Tensor of shape (layers, hidden_size)."""
        return torch.stack(self._hidden)

    @property
    def attention(self) -> torch.Tensor:
        """Tensor of shape (layers, heads, context_length)."""
        return torch.stack(self._attention)


@dataclass(frozen=True)
class Signals:
    answer: str
    stopped: bool
    question_tokens: int
    entropies: list[float]
    nlls: list[float]
    hidden_first: np.ndarray
    hidden_last: np.ndarray
    attention_first: np.ndarray
    attention_last: np.ndarray


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_id: str, device: str = "auto"):
    device = resolve_device(device)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation="eager",
        dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    ).to(device)
    return model, AutoTokenizer.from_pretrained(model_id)


class Collector:
    """Answers questions greedily after a fixed few-shot prefix and records internal signals
    at two steps: "first" predicts the first answer token, "last" has read the whole answer."""

    def __init__(self, model, tokenizer, prefix: str, max_new_tokens: int = 16):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.max_new_tokens = max_new_tokens
        self._capture = Capture(model.model.layers)
        eos = model.generation_config.eos_token_id
        self._eos_ids = set(eos if isinstance(eos, list) else [eos])
        self._prefix_ids = tokenizer(prefix)["input_ids"]
        with torch.inference_mode():
            self._prefix_cache = self._forward(self._prefix_ids, None).cache

    def _forward(self, token_ids: list[int], cache):
        inputs = torch.tensor([token_ids], device=self.device)
        return self.model(input_ids=inputs, cache=cache, use_cache=True)

    def run(self, question: str) -> Signals:
        query_ids = self.tokenizer(data.build_query(question), add_special_tokens=False)["input_ids"]
        question_start = len(self._prefix_ids)
        answer_start = question_start + len(query_ids)
        limit = self.model.config.max_position_embeddings
        if answer_start + self.max_new_tokens > limit:
            raise ValueError(f"prompt and max_new_tokens exceed the context limit of {limit}")

        # The model extends the cache in place, so every question needs its own copy.
        cache = copy.deepcopy(self._prefix_cache)
        inputs = query_ids
        generated: list[int] = []
        entropies: list[float] = []
        nlls: list[float] = []
        first = last = None
        text = ""
        stopped = False

        for _ in range(self.max_new_tokens):
            with torch.inference_mode(), self._capture:
                output = self._forward(inputs, cache)
            cache = output.cache
            token, entropy, nll = features.token_uncertainty(output.logits[0, -1].cpu())
            entropies.append(entropy)
            nlls.append(nll)
            last = (
                self._capture.hidden.numpy(),
                features.attention_features(self._capture.attention, question_start, answer_start),
            )
            first = first or last
            generated.append(token)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if token in self._eos_ids or "\n" in text:
                stopped = True
                break
            inputs = [token]

        return Signals(
            answer=text.split("\n")[0].strip(),
            stopped=stopped,
            question_tokens=len(query_ids),
            entropies=entropies,
            nlls=nlls,
            hidden_first=first[0],
            hidden_last=last[0],
            attention_first=first[1],
            attention_last=last[1],
        )


def collect(
    model_id: str,
    count: int,
    out_dir: Path,
    shots: int = 8,
    seed: int = 0,
    device: str = "auto",
    max_new_tokens: int = 16,
) -> Path:
    shot_questions, questions = data.load_questions(count, shots, seed)
    model, tokenizer = load_model(model_id, device)
    collector = Collector(model, tokenizer, data.build_prefix(shot_questions), max_new_tokens)

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, list] = {
        key: []
        for key in (
            "correct", "entropy", "lengths",
            "hidden_first", "hidden_last", "attention_first", "attention_last",
        )
    }
    started = time.perf_counter()
    with open(out_dir / ANSWERS_FILE, "w", encoding="utf-8") as answers:
        for index, question in enumerate(questions, start=1):
            signals = collector.run(question.text)
            correct = data.is_correct(signals.answer, question.aliases)
            arrays["correct"].append(correct)
            arrays["entropy"].append(features.entropy_features(signals.entropies, signals.nlls))
            arrays["lengths"].append([signals.question_tokens, len(signals.entropies)])
            arrays["hidden_first"].append(signals.hidden_first.astype(np.float16))
            arrays["hidden_last"].append(signals.hidden_last.astype(np.float16))
            arrays["attention_first"].append(signals.attention_first.astype(np.float16))
            arrays["attention_last"].append(signals.attention_last.astype(np.float16))
            record = {
                "id": question.id,
                "question": question.text,
                "reference": question.answer,
                "answer": signals.answer,
                "correct": correct,
                "stopped": signals.stopped,
            }
            answers.write(json.dumps(record, ensure_ascii=False) + "\n")
            if index % 50 == 0 or index == len(questions):
                accuracy = float(np.mean(arrays["correct"]))
                elapsed = time.perf_counter() - started
                print(f"{index}/{len(questions)} accuracy={accuracy:.3f} elapsed={elapsed:.0f}s", flush=True)

    path = out_dir / SIGNALS_FILE
    np.savez(
        path,
        correct=np.array(arrays["correct"], dtype=bool),
        entropy=np.stack(arrays["entropy"]),
        lengths=np.array(arrays["lengths"], dtype=np.float32),
        hidden_first=np.stack(arrays["hidden_first"]),
        hidden_last=np.stack(arrays["hidden_last"]),
        attention_first=np.stack(arrays["attention_first"]),
        attention_last=np.stack(arrays["attention_last"]),
        model=np.array(model_id),
        seed=np.array(seed),
        shots=np.array(shots),
    )
    return path
