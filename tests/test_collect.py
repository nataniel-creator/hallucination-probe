import numpy as np
import torch

from probe import data, features
from probe.collect import Capture, Collector

from conftest import HEADS, HIDDEN, LAYERS, PREFIX, ByteTokenizer


def make(model, max_new_tokens=6):
    return Collector(model, ByteTokenizer(), PREFIX, max_new_tokens)


def test_shapes(model):
    signals = make(model).run("what?")
    steps = len(signals.entropies)
    assert 1 <= steps <= 6
    assert len(signals.nlls) == steps
    assert signals.question_tokens == len(data.build_query("what?").encode())
    for hidden in (signals.hidden_first, signals.hidden_last):
        assert hidden.shape == (LAYERS, HIDDEN)
    for attention in (signals.attention_first, signals.attention_last):
        assert attention.shape == (LAYERS, HEADS, len(features.ATTENTION_FEATURES))
        assert np.all(attention[..., :2] >= 0)
        assert np.all(attention[..., 0] + attention[..., 1] <= 1 + 1e-5)
    assert np.all(signals.attention_first[..., 1] == 0)
    if steps > 1:
        assert np.all(signals.attention_last[..., 1] > 0)


def test_prefix_cache_matches_full_forward(model):
    signals = make(model).run("what?")
    ids = list((PREFIX + data.build_query("what?")).encode())
    capture = Capture(model.model.layers)
    with torch.inference_mode(), capture:
        output = model(input_ids=torch.tensor([ids]))
    _, entropy, nll = features.token_uncertainty(output.logits[0, -1])
    np.testing.assert_allclose(signals.hidden_first, capture.hidden.numpy(), atol=1e-4)
    assert abs(signals.entropies[0] - entropy) < 1e-4
    assert abs(signals.nlls[0] - nll) < 1e-4


def test_runs_do_not_leak_into_each_other(model):
    collector = make(model)
    before = collector.run("first question")
    collector.run("a different and longer question")
    after = collector.run("first question")
    assert before.answer == after.answer
    assert before.entropies == after.entropies
    np.testing.assert_array_equal(before.hidden_last, after.hidden_last)
    np.testing.assert_array_equal(before.attention_last, after.attention_last)


def test_respects_token_limit(model):
    signals = make(model, max_new_tokens=2).run("what?")
    assert len(signals.entropies) <= 2
