import numpy as np
import pytest

from probe import report, train
from probe.features import ENTROPY_FEATURES


def labels(count=400, rate=0.3, seed=0):
    return (np.random.default_rng(seed).random(count) < rate).astype(int)


def noise(count, width, seed):
    return np.random.default_rng(seed).normal(size=(count, width)).astype(np.float32)


def informative(y, width, seed):
    return noise(len(y), width, seed) + 2.0 * y[:, None]


def test_nested_selects_informative_candidate():
    y = labels()
    candidates = {"noise": (noise(len(y), 6, 1),), "signal": (informative(y, 6, 2),)}
    result = train.nested_auroc(candidates, y, train.stratified_splits(y, 5, 0), jobs=1)
    assert len(result.folds) == 5
    assert all(choice.startswith("signal") for choice in result.chosen)
    assert result.mean > 0.95


def test_nested_on_noise_is_near_chance():
    y = labels()
    candidates = {f"noise{i}": (noise(len(y), 6, i),) for i in range(8)}
    result = train.nested_auroc(candidates, y, train.stratified_splits(y, 5, 0), jobs=1)
    assert 0.35 < result.mean < 0.65


def test_parts_are_concatenated():
    y = labels()
    candidates = {"both": (noise(len(y), 4, 1), informative(y, 2, 2))}
    result = train.nested_auroc(candidates, y, train.stratified_splits(y, 5, 0), jobs=1)
    assert result.mean > 0.9


def write_signals(path, y, hidden_signal):
    count = len(y)
    hidden_last = noise(count * 2 * 8, 1, 3).reshape(count, 2, 8)
    if hidden_signal:
        hidden_last[:, 1] += 2.0 * y[:, None]
    np.savez(
        path,
        correct=y.astype(bool),
        entropy=noise(count, len(ENTROPY_FEATURES), 4),
        lengths=noise(count, 2, 5),
        hidden_first=noise(count * 2 * 8, 1, 6).reshape(count, 2, 8).astype(np.float16),
        hidden_last=hidden_last.astype(np.float16),
        attention_first=noise(count * 12, 1, 7).reshape(count, 2, 2, 3).astype(np.float16),
        attention_last=noise(count * 12, 1, 8).reshape(count, 2, 2, 3).astype(np.float16),
        model=np.array("synthetic"),
    )


def test_analyze_detects_planted_signal(tmp_path):
    y = labels()
    write_signals(tmp_path / "signals.npz", y, hidden_signal=True)
    summary = train.analyze(tmp_path / "signals.npz", jobs=1)
    assert summary["passed"] is True
    assert summary["families"]["hidden"]["mean"] > 0.9
    assert summary["families"]["combined"]["mean"] > 0.9
    assert min(summary["combined_gains"]) > 0.2
    assert all(choice.startswith("last/layer2") for choice in summary["families"]["hidden"]["chosen"])
    assert 0.35 < summary["families"]["entropy"]["mean"] < 0.65
    assert 0.35 < summary["shuffled_control"]["mean"] < 0.65
    assert len(summary["layer_curve"]["last"]) == 2
    assert summary["layer_curve"]["last"][1] > 0.9

    path = report.write(summary, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "Result: passed" in text
    assert (tmp_path / report.PLOT_FILE).stat().st_size > 0


def test_analyze_without_signal_does_not_pass(tmp_path):
    y = labels()
    write_signals(tmp_path / "signals.npz", y, hidden_signal=False)
    summary = train.analyze(tmp_path / "signals.npz", jobs=1)
    assert summary["passed"] is False
    assert "Result: not passed" in report.render(summary)


def test_analyze_rejects_tiny_class(tmp_path):
    y = np.zeros(200, dtype=int)
    y[:5] = 1
    write_signals(tmp_path / "signals.npz", y, hidden_signal=False)
    with pytest.raises(ValueError, match="at least"):
        train.analyze(tmp_path / "signals.npz", jobs=1)
