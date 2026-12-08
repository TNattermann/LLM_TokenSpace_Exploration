import math

import pytest
import torch

from tokenspace import DecodingConfig, ModelConfig, StepwiseGenerator, load_model
from tokenspace.decoding import apply_temperature, min_p_mask
from tokenspace.experiments.weakest_token import expand_branch
from tokenspace.thresholds import decision_points, min_p_threshold_temperatures, sweep_threshold, weakest


def admitted(logits, token_id, min_p, t):
    probs = torch.softmax(apply_temperature(logits, t), dim=-1)
    return bool(min_p_mask(probs, min_p)[token_id])


@pytest.mark.parametrize("min_p", [0.01, 0.1, 0.5])
def test_closed_form_matches_decoding_code(min_p):
    """Every token is rejected just below T* and admitted just above it."""
    logits = torch.randn(200, generator=torch.Generator().manual_seed(0)) * 3
    t_star = min_p_threshold_temperatures(logits, min_p)
    argmax = int(logits.argmax())
    assert t_star[argmax] == 0
    for j in torch.topk(logits, 20).indices[1:].tolist():
        assert not admitted(logits, j, min_p, float(t_star[j]) * 0.999)
        assert admitted(logits, j, min_p, float(t_star[j]) * 1.001)


def test_sweep_finds_first_grid_point_above_threshold():
    logits = torch.tensor([3.0, 2.0, -1.0])
    min_p = 0.1
    t_star = 1.0 / math.log(10)  # gap 1 / ln(1/0.1) ~ 0.434
    grid = torch.linspace(0.01, 2.0, 200)
    t_grid = sweep_threshold(logits, 1, min_p, grid)
    step = float(grid[1] - grid[0])
    assert t_star <= t_grid < t_star + step + 1e-6


@pytest.fixture(scope="module")
def lm():
    return load_model(ModelConfig(name="tiny", hf_id="hf-internal-testing/tiny-random-gpt2", device="cpu"))


def test_weakest_is_smallest_gap_and_branch_diverges(lm):
    greedy = DecodingConfig(strategy="greedy", max_new_tokens=10, stop_at_eos=False)
    trace = StepwiseGenerator(lm, greedy, keep_full_logits=True).run("p", "Once upon a time")
    points = decision_points(trace, 0.1, lm.tokenizer)
    weak = weakest(points)

    assert len(points) == len(trace.steps)
    assert weak.logit_gap == pytest.approx(min(s.top1_top2_logit_gap for s in trace.steps), abs=1e-5)
    assert weak.threshold_temperature == pytest.approx(weak.logit_gap / math.log(10))

    branch = expand_branch(lm, trace, weak, max_new_tokens=10)
    assert branch.token_ids[: weak.step] == trace.token_ids[: weak.step]
    assert branch.token_ids[weak.step] == weak.alt_token_id != trace.token_ids[weak.step]


def test_decision_points_require_full_logits(lm):
    trace = StepwiseGenerator(lm, DecodingConfig(max_new_tokens=3)).run("p", "Hi")
    with pytest.raises(ValueError):
        decision_points(trace, 0.1, lm.tokenizer)
