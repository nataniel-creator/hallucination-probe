import math

import numpy as np
import pytest
import torch

from probe import features


def test_token_uncertainty_uniform():
    token, entropy, nll = features.token_uncertainty(torch.zeros(8))
    assert 0 <= token < 8
    assert entropy == pytest.approx(math.log(8))
    assert nll == pytest.approx(math.log(8))


def test_token_uncertainty_peaked():
    logits = torch.full((8,), -1e9)
    logits[3] = 0.0
    token, entropy, nll = features.token_uncertainty(logits)
    assert token == 3
    assert entropy == pytest.approx(0.0, abs=1e-6)
    assert nll == pytest.approx(0.0, abs=1e-6)


def test_entropy_features_order():
    values = features.entropy_features([1.0, 3.0], [0.5, 0.1])
    assert values.tolist() == pytest.approx([1.0, 2.0, 3.0, 0.3, 0.5])
    assert len(values) == len(features.ENTROPY_FEATURES)


def test_attention_features_regions():
    row = torch.tensor([0.1, 0.1, 0.2, 0.2, 0.4])
    result = features.attention_features(row.expand(2, 3, 5), question_start=2, answer_start=4)
    assert result.shape == (2, 3, len(features.ATTENTION_FEATURES))
    expected_entropy = -(row * row.log()).sum().item()
    np.testing.assert_allclose(result[0, 0], [0.4, 0.4, expected_entropy], rtol=1e-5)


def test_attention_features_no_answer_yet():
    row = torch.tensor([0.5, 0.5]).expand(1, 1, 2)
    result = features.attention_features(row, question_start=1, answer_start=2)
    assert result[0, 0, 1] == 0.0
