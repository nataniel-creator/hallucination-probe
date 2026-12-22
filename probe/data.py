import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = "mandarjoshi/trivia_qa"
FILENAME = "rc.nocontext/validation-00000-of-00001.parquet"

_DROPPED = re.compile(r"[.'\u2018\u2019]")
_SEPARATORS = re.compile(r"[^\w\s]|_")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answer: str
    aliases: tuple[str, ...]


def normalize(text: str) -> str:
    text = _DROPPED.sub("", text.lower())
    text = _SEPARATORS.sub(" ", text)
    return " ".join(_ARTICLES.sub(" ", text).split())


def is_correct(prediction: str, aliases: Iterable[str]) -> bool:
    """True when any reference alias occurs in the prediction as a whole-word phrase."""
    words = f" {normalize(prediction)} "
    return any(f" {alias} " in words for alias in map(normalize, aliases) if alias)


def load_questions(count: int, shots: int, seed: int = 0) -> tuple[list[Question], list[Question]]:
    """Returns disjoint few-shot examples and evaluation questions from TriviaQA validation."""
    path = hf_hub_download(DATASET, FILENAME, repo_type="dataset")
    table = pq.read_table(path, columns=["question_id", "question", "answer"])
    if shots + count > table.num_rows:
        raise ValueError(f"requested {shots + count} questions, the split has {table.num_rows}")
    order = np.random.default_rng(seed).permutation(table.num_rows)[: shots + count]
    questions = [
        Question(
            id=row["question_id"],
            text=row["question"].strip(),
            answer=row["answer"]["value"],
            aliases=(row["answer"]["value"], *row["answer"]["aliases"]),
        )
        for row in table.take(order).to_pylist()
    ]
    return questions[:shots], questions[shots:]


def build_prefix(shots: list[Question]) -> str:
    examples = "".join(f"Q: {shot.text}\nA: {shot.answer}\n\n" for shot in shots)
    return f"Answer each question with a short answer.\n\n{examples}"


def build_query(question: str) -> str:
    return f"Q: {question}\nA:"
