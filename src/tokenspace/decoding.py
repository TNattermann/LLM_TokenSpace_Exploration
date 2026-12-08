"""Decoding transforms: raw logits -> sampling distribution -> next token.

The order follows the thesis setup: temperature first, then truncation
(top-k, top-p, relative min-p) on the tempered distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DecodingConfig:
    """Mirrors a file in configs/decoding/."""

    # "greedy" takes the argmax of the raw logits; "sample" draws from the processed distribution.
    strategy: str = "greedy"
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    # Relative min-p: keep tokens with p >= min_p * p_max (after temperature).
    min_p: float | None = None
    max_new_tokens: int = 32
    stop_at_eos: bool = True

    def __post_init__(self) -> None:
        if self.strategy not in ("greedy", "sample"):
            raise ValueError(f"strategy must be 'greedy' or 'sample', got {self.strategy!r}")
        if self.strategy == "sample" and self.temperature <= 0:
            raise ValueError("sampling needs temperature > 0; use strategy=greedy for T=0")


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return logits / temperature


def top_k_mask(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask of tokens kept by top-k."""
    k = min(k, logits.shape[-1])
    kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
    return logits >= kth


def top_p_mask(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Boolean mask of the smallest set of tokens whose mass reaches p."""
    sorted_probs, order = torch.sort(probs, descending=True, dim=-1)
    mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
    keep_sorted = mass_before < p
    return torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)


def min_p_mask(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    """Boolean mask of tokens with probability >= min_p * max probability."""
    return probs >= min_p * probs.max(dim=-1, keepdim=True).values


def sampling_distribution(logits: torch.Tensor, cfg: DecodingConfig) -> torch.Tensor:
    """Probabilities the sampler draws from, after temperature and truncation."""
    scaled = apply_temperature(logits.float(), cfg.temperature)
    keep = torch.ones_like(scaled, dtype=torch.bool)
    if cfg.top_k is not None:
        keep &= top_k_mask(scaled, cfg.top_k)
    probs = torch.softmax(scaled, dim=-1)
    if cfg.top_p is not None:
        keep &= top_p_mask(probs, cfg.top_p)
    if cfg.min_p is not None:
        keep &= min_p_mask(probs, cfg.min_p)
    probs = probs * keep
    return probs / probs.sum(dim=-1, keepdim=True)


def select_token(logits: torch.Tensor, cfg: DecodingConfig, generator: torch.Generator | None = None) -> int:
    """Pick the next token id from 1-D logits."""
    if cfg.strategy == "greedy":
        return int(torch.argmax(logits))
    probs = sampling_distribution(logits, cfg)
    return int(torch.multinomial(probs, 1, generator=generator))
