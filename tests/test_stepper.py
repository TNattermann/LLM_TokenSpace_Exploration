"""Stepwise inference must match Hugging Face generation exactly.

Uses a tiny randomly initialised model from the Hub (a few MB).
"""

import pytest
import torch

from tokenspace import DecodingConfig, ModelConfig, StepwiseGenerator, load_model

TINY = ModelConfig(name="tiny", hf_id="hf-internal-testing/tiny-random-gpt2", device="cpu")


@pytest.fixture(scope="module")
def lm():
    return load_model(TINY)


def greedy(max_new_tokens=12):
    return DecodingConfig(strategy="greedy", max_new_tokens=max_new_tokens, stop_at_eos=False)


def test_greedy_matches_generate(lm):
    prompt = "The capital of France is"
    trace = StepwiseGenerator(lm, greedy()).run("p", prompt)

    ids = lm.encode_prompt(prompt)
    ref = lm.model.generate(
        ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=12,
        min_new_tokens=12, pad_token_id=lm.tokenizer.eos_token_id,
    )
    assert trace.token_ids == ref[0, ids.shape[1]:].tolist()
    assert all(s.rank == 0 and not s.forced for s in trace.steps)


def test_logits_match_full_forward(lm):
    gen = StepwiseGenerator(lm, greedy(5), keep_full_logits=True)
    trace = gen.run("p", "Hello world")
    full_ids = torch.tensor([trace.prompt_token_ids + trace.token_ids[:-1]])
    with torch.no_grad():
        logits = lm.model(full_ids).logits[0, len(trace.prompt_token_ids) - 1 :].float()
    torch.testing.assert_close(trace.full_logits(), logits, atol=1e-4, rtol=1e-4)


def test_forced_token_and_fork(lm):
    gen = StepwiseGenerator(lm, greedy(6))
    gen.start(lm.encode_prompt("Once upon a time"))
    gen.step()
    alt_id = int(torch.topk(gen.next_logits, 2).indices[1])

    branch = gen.fork()
    rec = branch.step(alt_id)
    assert rec.forced and rec.rank == 1 and rec.token_id == alt_id

    # The original generator is unaffected by the branch.
    while not gen.done:
        gen.step()
    unforked = StepwiseGenerator(lm, greedy(6)).run("p", "Once upon a time")
    assert [s.token_id for s in gen.steps] == unforked.token_ids
