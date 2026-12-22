from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from probe.features import ENTROPY_FEATURES

POSITIONS = ("first", "last")
REGULARIZATION = (1000.0, 100.0, 10.0, 1.0)
OUTER_FOLDS = 5
INNER_FOLDS = 3
MARGIN = 0.05
MIN_CLASS_SIZE = 30

Parts = tuple[np.ndarray, ...]
Split = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class FamilyResult:
    folds: list[float]
    chosen: list[str]

    @property
    def mean(self) -> float:
        return float(np.mean(self.folds))

    def to_dict(self) -> dict:
        return {"mean": self.mean, "folds": self.folds, "chosen": self.chosen}


def _matrix(parts: Parts, rows: np.ndarray) -> np.ndarray:
    return np.hstack([part[rows].astype(np.float32) for part in parts])


def _fit_score(x_train, y_train, x_test, y_test, alpha: float) -> float:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(alpha=alpha, max_iter=1000, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    return float(roc_auc_score(y_test, model.decision_function(x_test)))


def _cross_validated(x: np.ndarray, y: np.ndarray, splits: list[Split], alpha: float) -> float:
    return float(np.mean([_fit_score(x[a], y[a], x[b], y[b], alpha) for a, b in splits]))


def _inner_scores(x: np.ndarray, y: np.ndarray, splits: list[Split], alphas) -> list[float]:
    return [_cross_validated(x, y, splits, alpha) for alpha in alphas]


def stratified_splits(y: np.ndarray, folds: int, seed: int) -> list[Split]:
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y))


def nested_auroc(
    candidates: dict[str, Parts],
    y: np.ndarray,
    outer: list[Split],
    alphas: tuple[float, ...] = REGULARIZATION,
    seed: int = 0,
    jobs: int = -1,
) -> FamilyResult:
    """Held-out AUROC per outer fold. The feature set and regularisation strength are
    chosen inside each outer training fold, so the test fold never influences the choice."""
    keys = list(candidates)
    folds: list[float] = []
    chosen: list[str] = []
    for train, test in outer:
        y_train = y[train]
        inner = stratified_splits(y_train, INNER_FOLDS, seed)
        scores = Parallel(n_jobs=jobs)(
            delayed(_inner_scores)(_matrix(candidates[key], train), y_train, inner, alphas)
            for key in keys
        )
        best = int(np.argmax(scores))
        key, alpha = keys[best // len(alphas)], alphas[best % len(alphas)]
        folds.append(
            _fit_score(
                _matrix(candidates[key], train), y_train,
                _matrix(candidates[key], test), y[test], alpha,
            )
        )
        chosen.append(f"{key} alpha={alpha:g}")
    return FamilyResult(folds, chosen)


def families(data) -> dict[str, dict[str, Parts]]:
    count = len(data["correct"])
    layers = data["hidden_first"].shape[1]
    hidden: dict[str, Parts] = {}
    attention: dict[str, Parts] = {}
    internal: dict[str, Parts] = {}
    combined: dict[str, Parts] = {}
    for position in POSITIONS:
        heads = data[f"attention_{position}"].reshape(count, -1)
        attention[position] = (heads,)
        for layer in range(layers):
            key = f"{position}/layer{layer + 1}"
            hidden[key] = (data[f"hidden_{position}"][:, layer],)
            internal[key] = (*hidden[key], heads)
            combined[key] = (*internal[key], data["entropy"])
    return {
        "length": {"length": (data["lengths"],)},
        "entropy": {"entropy": (data["entropy"],)},
        "attention": attention,
        "hidden": hidden,
        "internal": internal,
        "combined": combined,
    }


def layer_curve(data, y: np.ndarray, outer: list[Split], alpha: float, jobs: int = -1) -> dict:
    """Descriptive AUROC of a hidden-state probe at every layer, with fixed regularisation."""
    everything = np.arange(len(y))
    curve = {}
    for position in POSITIONS:
        hidden = data[f"hidden_{position}"]
        curve[position] = Parallel(n_jobs=jobs)(
            delayed(_cross_validated)(_matrix((hidden[:, layer],), everything), y, outer, alpha)
            for layer in range(hidden.shape[1])
        )
    return curve


def analyze(signals_path: Path, seed: int = 0, jobs: int = -1) -> dict:
    data = dict(np.load(signals_path))
    y = data["correct"].astype(int)
    correct, wrong = int(y.sum()), int(len(y) - y.sum())
    if min(correct, wrong) < MIN_CLASS_SIZE:
        raise ValueError(
            f"{correct} correct and {wrong} wrong answers; "
            f"each class needs at least {MIN_CLASS_SIZE}"
        )

    outer = stratified_splits(y, OUTER_FOLDS, seed)
    groups = families(data)
    results = {
        name: nested_auroc(candidates, y, outer, seed=seed, jobs=jobs)
        for name, candidates in groups.items()
    }

    shuffled = np.random.default_rng(seed).permutation(y)
    control = nested_auroc(
        groups["internal"], shuffled, stratified_splits(shuffled, OUTER_FOLDS, seed),
        seed=seed, jobs=jobs,
    )

    entropy = results["entropy"].folds
    margins = [i - e for i, e in zip(results["internal"].folds, entropy)]
    return {
        "model": str(data["model"]),
        "questions": len(y),
        "correct": correct,
        "accuracy": correct / len(y),
        "families": {name: result.to_dict() for name, result in results.items()},
        "shuffled_control": control.to_dict(),
        "single_scores": {
            name: float(roc_auc_score(y, -data["entropy"][:, column]))
            for column, name in enumerate(ENTROPY_FEATURES)
        },
        "layer_curve": layer_curve(data, y, outer, alpha=100.0, jobs=jobs),
        "margin_required": MARGIN,
        "margins": margins,
        "combined_gains": [c - e for c, e in zip(results["combined"].folds, entropy)],
        "passed": bool(min(margins) >= MARGIN),
    }
