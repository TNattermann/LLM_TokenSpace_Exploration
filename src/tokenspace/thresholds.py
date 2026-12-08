"""Threshold temperatures under relative min-p applied after temperature.

Relative min-p keeps token j at temperature T iff

    p_j(T) / p_max(T) >= min_p.

Under softmax(z / T) the normaliser cancels in this ratio:

    p_j(T) / p_max(T) = exp((z_j - z_max) / T),

so token j becomes admissible exactly when

    T >= T*_j = (z_max - z_j) / ln(1 / min_p).

T*_j is zero for the argmax, grows linearly with the logit gap, and is
reached from below as T increases (the ratio is monotone in T). Along a
greedy sequence, the alternative that becomes reachable first at a step is
the runner-up, so the step's threshold is its top-1/top-2 logit gap divided
by ln(1 / min_p).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

from tokenspace.decoding import apply_temperature, min_p_mask
from tokenspace.stepper import Trace


def min_p_threshold_temperatures(logits: torch.Tensor, min_p: float) -> torch.Tensor:
    """T*_j for every token: the lowest temperature at which min-p admits it."""
    if not 0.0 < min_p < 1.0:
        raise ValueError(f"min_p must be in (0, 1), got {min_p}")
    logits = logits.float()
    gaps = logits.max(dim=-1, keepdim=True).values - logits
    return gaps / math.log(1.0 / min_p)


def sweep_threshold(
    logits: torch.Tensor, token_id: int, min_p: float, temperatures: torch.Tensor
) -> float | None:
    """Iterative check: the first temperature on a grid at which min-p admits the token.

    Uses the decoding code itself, so it is independent of the closed form.
    Returns None if the token is not admitted anywhere on the grid.
    """
    for t in temperatures.tolist():
        probs = torch.softmax(apply_temperature(logits.float(), t), dim=-1)
        if min_p_mask(probs, min_p)[token_id]:
            return t
    return None


@dataclass
class DecisionPoint:
    step: int
    token_id: int  # greedy token at this step
    token: str
    alt_token_id: int  # runner-up: the first alternative to become reachable
    alt_token: str
    logit_gap: float  # z_greedy - z_alt
    threshold_temperature: float  # T* at which alt becomes admissible

    def to_dict(self) -> dict:
        return asdict(self)


def decision_points(trace: Trace, min_p: float, tokenizer) -> list[DecisionPoint]:
    """One decision point per step of a greedy trace (requires keep_full_logits=True)."""
    logits = trace.full_logits()
    if logits is None:
        raise ValueError("trace has no full logits; generate with keep_full_logits=True")
    if any(s.rank != 0 for s in trace.steps):
        raise ValueError("decision points are defined for greedy traces (every token rank 0)")

    points = []
    for s, z in zip(trace.steps, logits):
        top2 = torch.topk(z.float(), 2)
        # With a tie the greedy token may be either of the two; take the other one.
        alt_id = int(top2.indices[1] if int(top2.indices[0]) == s.token_id else top2.indices[0])
        gap = float(z[s.token_id] - z[alt_id])
        points.append(
            DecisionPoint(
                step=s.step,
                token_id=s.token_id,
                token=s.token,
                alt_token_id=alt_id,
                alt_token=tokenizer.decode([alt_id]),
                logit_gap=gap,
                threshold_temperature=gap / math.log(1.0 / min_p),
            )
        )
    return points


def weakest(points: list[DecisionPoint]) -> DecisionPoint:
    """The decision point that opens at the lowest temperature (earliest step on ties)."""
    return min(points, key=lambda p: (p.threshold_temperature, p.step))
