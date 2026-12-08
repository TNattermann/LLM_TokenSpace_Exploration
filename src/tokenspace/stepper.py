"""Token-by-token inference with full access to the logits at every step.

The generator keeps the KV cache between steps, so each step costs one
forward pass over a single token. At every step it records the raw
(pre-temperature) logits of the next-token distribution, which is what
temperature thresholds are computed from. Tokens can be chosen by the
decoding config or forced by the caller, and the generator can be forked
to expand alternative branches from the same prefix.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import torch

from tokenspace.decoding import DecodingConfig, select_token
from tokenspace.loading import LoadedModel


@dataclass
class Candidate:
    token_id: int
    token: str
    logit: float
    prob: float  # softmax of raw logits (T = 1)


@dataclass
class StepRecord:
    step: int
    token_id: int
    token: str
    forced: bool  # True if the caller chose the token instead of the decoding config
    logit: float
    logprob: float  # under the raw distribution (T = 1)
    rank: int  # 0 = most probable token
    entropy: float  # of the raw distribution, in nats
    top1_top2_logit_gap: float
    top: list[Candidate]
    logits: torch.Tensor | None = field(default=None, repr=False)  # full raw logits, if kept

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("logits")
        return d


@dataclass
class Trace:
    prompt_id: str
    prompt: str
    prompt_token_ids: list[int]
    steps: list[StepRecord]
    stop_reason: str  # "eos" | "max_new_tokens"

    @property
    def token_ids(self) -> list[int]:
        return [s.token_id for s in self.steps]

    def to_dict(self, tokenizer) -> dict:
        return {
            "prompt_id": self.prompt_id,
            "prompt": self.prompt,
            "prompt_token_ids": self.prompt_token_ids,
            "completion": tokenizer.decode(self.token_ids),
            "stop_reason": self.stop_reason,
            "steps": [s.to_dict() for s in self.steps],
        }

    def full_logits(self) -> torch.Tensor | None:
        """Stacked raw logits, shape (num_steps, vocab), if they were kept."""
        if not self.steps or self.steps[0].logits is None:
            return None
        return torch.stack([s.logits for s in self.steps])


class StepwiseGenerator:
    """Generate one token at a time from a single prompt."""

    def __init__(
        self,
        lm: LoadedModel,
        decoding: DecodingConfig,
        record_top_k: int = 10,
        keep_full_logits: bool = False,
        seed: int = 0,
    ) -> None:
        self.lm = lm
        self.decoding = decoding
        self.record_top_k = record_top_k
        self.keep_full_logits = keep_full_logits
        self.generator = torch.Generator().manual_seed(seed)

        self._cache = None
        self._next_logits: torch.Tensor | None = None
        self.prompt_ids: list[int] = []
        self.steps: list[StepRecord] = []
        self.done = False

    # --- state -------------------------------------------------------------

    @torch.no_grad()
    def start(self, prompt_ids: torch.Tensor) -> None:
        """Prefill the prompt (shape (1, seq_len)) and compute the first next-token logits."""
        self.prompt_ids = prompt_ids[0].tolist()
        self.steps = []
        self.done = False
        out = self.lm.model(input_ids=prompt_ids, use_cache=True)
        self._cache = out.past_key_values
        self._next_logits = out.logits[0, -1].float().cpu()

    @property
    def next_logits(self) -> torch.Tensor:
        """Raw logits of the next-token distribution, shape (vocab,), on CPU."""
        if self._next_logits is None:
            raise RuntimeError("call start() first")
        return self._next_logits

    def fork(self) -> StepwiseGenerator:
        """Independent copy of the current state, e.g. to expand an alternative token."""
        clone = copy.copy(self)
        clone._cache = copy.deepcopy(self._cache)
        clone.steps = list(self.steps)
        clone.generator = torch.Generator().set_state(self.generator.get_state())
        return clone

    # --- stepping ----------------------------------------------------------

    @torch.no_grad()
    def step(self, token_id: int | None = None) -> StepRecord:
        """Append one token: the given one, or the one the decoding config selects."""
        if self.done:
            raise RuntimeError("generation already finished")
        logits = self.next_logits
        forced = token_id is not None
        if token_id is None:
            token_id = select_token(logits, self.decoding, self.generator)

        record = self._record(len(self.steps), token_id, forced, logits)
        self.steps.append(record)

        if self.decoding.stop_at_eos and token_id in self.lm.eos_token_ids:
            self.done = True
        elif len(self.steps) >= self.decoding.max_new_tokens:
            self.done = True
        else:
            inp = torch.tensor([[token_id]], device=self.lm.device)
            out = self.lm.model(input_ids=inp, past_key_values=self._cache, use_cache=True)
            self._cache = out.past_key_values
            self._next_logits = out.logits[0, -1].float().cpu()
        return record

    def run(self, prompt_id: str, prompt: str) -> Trace:
        """Generate a full response for a text prompt."""
        self.start(self.lm.encode_prompt(prompt))
        while not self.done:
            self.step()
        last = self.steps[-1].token_id if self.steps else None
        stop = "eos" if self.decoding.stop_at_eos and last in self.lm.eos_token_ids else "max_new_tokens"
        return Trace(prompt_id, prompt, self.prompt_ids, list(self.steps), stop)

    # --- recording ---------------------------------------------------------

    def _record(self, step: int, token_id: int, forced: bool, logits: torch.Tensor) -> StepRecord:
        tok = self.lm.tokenizer
        logprobs = torch.log_softmax(logits, dim=-1)
        probs = logprobs.exp()
        top = torch.topk(logits, max(self.record_top_k, 2))
        return StepRecord(
            step=step,
            token_id=token_id,
            token=tok.decode([token_id]),
            forced=forced,
            logit=float(logits[token_id]),
            logprob=float(logprobs[token_id]),
            rank=int((logits > logits[token_id]).sum()),
            entropy=float(-(probs * logprobs).nan_to_num().sum()),
            top1_top2_logit_gap=float(top.values[0] - top.values[1]),
            top=[
                Candidate(int(i), tok.decode([int(i)]), float(v), float(probs[i]))
                for v, i in zip(top.values[: self.record_top_k], top.indices[: self.record_top_k])
            ],
            logits=logits.clone() if self.keep_full_logits else None,
        )
