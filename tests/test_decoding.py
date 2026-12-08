import pytest
import torch

from tokenspace.decoding import DecodingConfig, min_p_mask, sampling_distribution, select_token, top_k_mask, top_p_mask


def test_top_k():
    assert top_k_mask(torch.tensor([1.0, 3.0, 2.0, 0.0]), 2).tolist() == [False, True, True, False]


def test_top_p_keeps_smallest_set_reaching_p():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    assert top_p_mask(probs, 0.8).tolist() == [True, True, False, False]
    assert top_p_mask(probs, 0.81).tolist() == [True, True, True, False]


def test_min_p_is_relative_to_max():
    probs = torch.tensor([0.6, 0.3, 0.07, 0.03])
    assert min_p_mask(probs, 0.1).tolist() == [True, True, True, False]


def test_min_p_applied_after_temperature():
    logits = torch.tensor([2.0, 0.0])
    # T=1: p2/p1 = e^-2 ~ 0.135 < 0.2 -> cut. T=2: ratio e^-1 ~ 0.37 -> kept.
    cut = sampling_distribution(logits, DecodingConfig(strategy="sample", temperature=1.0, min_p=0.2))
    kept = sampling_distribution(logits, DecodingConfig(strategy="sample", temperature=2.0, min_p=0.2))
    assert cut[1] == 0 and kept[1] > 0
    assert torch.isclose(kept.sum(), torch.tensor(1.0))


def test_greedy_ignores_temperature():
    assert select_token(torch.tensor([0.1, 5.0, 0.2]), DecodingConfig(strategy="greedy", temperature=3.0)) == 1


def test_sampling_needs_positive_temperature():
    with pytest.raises(ValueError):
        DecodingConfig(strategy="sample", temperature=0.0)
