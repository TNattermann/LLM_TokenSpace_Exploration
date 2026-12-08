"""Entry point: run stepwise inference for every prompt in the config.

    uv run tokenspace-run                                  # defaults from configs/config.yaml
    uv run tokenspace-run model=qwen2.5-0.5b-instruct decoding=sampling
    uv run tokenspace-run +experiment=smoke
    uv run tokenspace-run -m decoding=sampling decoding.temperature=0.5,1.0,1.5   # sweep

Each run writes to outputs/<date>/<time>_<model>/: the resolved config
(.hydra/), one JSON trace per prompt, and optionally the full logits.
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
from tokenspace.loading import ModelConfig, load_model
from tokenspace.stepper import StepwiseGenerator, Trace

log = logging.getLogger(__name__)

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


def _print_trace(trace: Trace) -> None:
    log.info("[%s] %r", trace.prompt_id, trace.prompt)
    log.info("  step  rank  logprob   gap(1-2)  entropy  token")
    for s in trace.steps:
        log.info("  %4d  %4d  %7.3f  %8.3f  %7.3f  %r", s.step, s.rank, s.logprob, s.top1_top2_logit_gap, s.entropy, s.token)
    log.info("  stop: %s", trace.stop_reason)


@hydra.main(config_path=CONFIG_DIR, config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("Config:\n%s", OmegaConf.to_yaml(cfg))

    torch.manual_seed(cfg.seed)
    lm = load_model(ModelConfig(**cfg.model))
    decoding = DecodingConfig(**cfg.decoding)
    log.info("Loaded %s on %s", lm.config.hf_id, lm.device)

    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    for prompt in cfg.prompts.entries:
        gen = StepwiseGenerator(
            lm,
            decoding,
            record_top_k=cfg.record.top_k,
            keep_full_logits=cfg.record.save_full_logits,
            seed=cfg.seed,
        )
        trace = gen.run(prompt.id, prompt.text)
        _print_trace(trace)

        with open(traces_dir / f"{prompt.id}.json", "w") as f:
            json.dump(trace.to_dict(lm.tokenizer), f, indent=1, ensure_ascii=False)
        if cfg.record.save_full_logits:
            torch.save(trace.full_logits(), traces_dir / f"{prompt.id}_logits.pt")

    log.info("Wrote %d traces to %s", len(cfg.prompts.entries), traces_dir)


if __name__ == "__main__":
    main()
