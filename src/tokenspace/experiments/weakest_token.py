"""Experiment: find the weakest token of a greedy response and the temperature
at which its alternative becomes reachable under relative min-p.

    uv run tokenspace-weakest                              # configs/weakest_token.yaml
    uv run tokenspace-weakest model=qwen2.5-0.5b-instruct min_p=0.05
    uv run tokenspace-weakest -m min_p=0.01,0.05,0.1,0.2   # sweep min-p

Per prompt:
1. Greedy pass with full logits.
2. Closed-form threshold temperature T* for every step; the weakest token is
   the step with the lowest T*.
3. Optional check: sweep T on a grid with the decoding code and compare the
   first admitting temperature with T*.
4. Optional branch: force the alternative at the weakest step, continue
   greedily, and record the response that becomes reachable above T*.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from tokenspace.decoding import DecodingConfig
from tokenspace.loading import LoadedModel, ModelConfig, load_model
from tokenspace.stepper import StepwiseGenerator, Trace
from tokenspace.thresholds import DecisionPoint, decision_points, sweep_threshold, weakest

log = logging.getLogger(__name__)

CONFIG_DIR = str(Path(__file__).resolve().parents[3] / "configs")


def expand_branch(lm: LoadedModel, trace: Trace, point: DecisionPoint, max_new_tokens: int) -> Trace:
    """Greedy continuation after forcing the alternative token at the decision point."""
    gen = StepwiseGenerator(lm, DecodingConfig(strategy="greedy", max_new_tokens=max_new_tokens))
    gen.start(torch.tensor([trace.prompt_token_ids], device=lm.device))
    for token_id in trace.token_ids[: point.step]:
        gen.step(token_id)
    if not gen.done:
        gen.step(point.alt_token_id)
    while not gen.done:
        gen.step()
    last = gen.steps[-1].token_id
    stop = "eos" if last in lm.eos_token_ids else "max_new_tokens"
    return Trace(trace.prompt_id, trace.prompt, trace.prompt_token_ids, list(gen.steps), stop)


def _grid_consistent(t_exact: float, t_grid: float | None, grid: torch.Tensor, eps: float = 1e-5) -> bool:
    """Does the sweep result agree with the closed form, up to the grid resolution?

    The sweep returns the first grid point at or above T*, so T* must lie in
    (previous grid point, t_grid]. Not found means T* lies beyond the grid.
    """
    if t_grid is None:
        return t_exact > float(grid[-1])
    idx = int(torch.argmin((grid - t_grid).abs()))
    lower = float(grid[idx - 1]) if idx > 0 else 0.0
    return lower - eps < t_exact <= t_grid + eps


@hydra.main(config_path=CONFIG_DIR, config_name="weakest_token", version_base="1.3")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    lm = load_model(ModelConfig(**cfg.model))
    greedy = DecodingConfig(strategy="greedy", max_new_tokens=cfg.max_new_tokens, stop_at_eos=True)
    grid = torch.linspace(cfg.verify.t_min, cfg.verify.t_max, cfg.verify.num)
    grid_step = float(grid[1] - grid[0])

    results = []
    for prompt in cfg.prompts.entries:
        trace = StepwiseGenerator(lm, greedy, keep_full_logits=True).run(prompt.id, prompt.text)
        points = decision_points(trace, cfg.min_p, lm.tokenizer)
        weak = weakest(points)

        log.info("[%s] %r -> %r", prompt.id, prompt.text, lm.tokenizer.decode(trace.token_ids))
        log.info("  step  gap(1-2)     T*   token -> alternative")
        for p in sorted(points, key=lambda p: p.threshold_temperature)[: cfg.show_top]:
            mark = "  <- weakest" if p is weak else ""
            log.info("  %4d  %8.4f  %6.3f  %r -> %r%s", p.step, p.logit_gap, p.threshold_temperature, p.token, p.alt_token, mark)

        result = {
            "prompt_id": prompt.id,
            "prompt": prompt.text,
            "min_p": cfg.min_p,
            "greedy_completion": lm.tokenizer.decode(trace.token_ids),
            "weakest": weak.to_dict(),
            "decision_points": [p.to_dict() for p in points],
        }

        if cfg.verify.enabled:
            logits = trace.full_logits()[weak.step]
            t_grid = sweep_threshold(logits, weak.alt_token_id, cfg.min_p, grid)
            consistent = _grid_consistent(weak.threshold_temperature, t_grid, grid)
            result["verify"] = {"grid_threshold": t_grid, "grid_step": grid_step, "consistent": consistent}
            log.info("  check: sweep finds T = %s (grid step %.4f), closed form T* = %.4f -> %s",
                     "none on grid" if t_grid is None else f"{t_grid:.4f}", grid_step, weak.threshold_temperature, "consistent" if consistent else "MISMATCH")

        if cfg.branch.enabled:
            branch = expand_branch(lm, trace, weak, cfg.max_new_tokens)
            result["branch_completion"] = lm.tokenizer.decode(branch.token_ids)
            log.info("  greedy : %r", result["greedy_completion"])
            log.info("  T>%.3f: %r", weak.threshold_temperature, result["branch_completion"])

        results.append(result)

    with open(out_dir / "weakest_token.json", "w") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    log.info("Wrote %s", out_dir / "weakest_token.json")


if __name__ == "__main__":
    main()
