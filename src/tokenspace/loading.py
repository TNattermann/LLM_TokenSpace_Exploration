"""Load open-access causal language models from the Hugging Face Hub."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class ModelConfig:
    """Mirrors a file in configs/model/."""

    name: str
    hf_id: str
    # Pin a commit hash for reproducible experiments; "main" follows the latest upload.
    revision: str = "main"
    dtype: str = "float32"
    # "auto" picks CUDA if available, else CPU. Set "mps" explicitly to use Apple GPUs.
    device: str = "auto"
    # Format prompts with the tokenizer's chat template (instruct models only).
    chat_template: bool = False
    trust_remote_code: bool = False


@dataclass
class LoadedModel:
    config: ModelConfig
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device

    @property
    def eos_token_ids(self) -> set[int]:
        """All token ids that end generation (generation config and tokenizer)."""
        ids: set[int] = set()
        eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif eos is not None:
            ids.update(eos)
        if self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    def encode_prompt(self, text: str) -> torch.Tensor:
        """Token ids of a prompt, shape (1, seq_len), on the model's device."""
        if self.config.chat_template:
            if self.tokenizer.chat_template is None:
                raise ValueError(f"{self.config.hf_id} has no chat template; set model.chat_template=false")
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
        else:
            ids = self.tokenizer(text, return_tensors="pt").input_ids
        return ids.to(self.device)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(config: ModelConfig) -> LoadedModel:
    """Download (or read from the HF cache) and load a model in eval mode."""
    if config.dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {config.dtype!r}")
    device = resolve_device(config.device)

    tokenizer = AutoTokenizer.from_pretrained(
        config.hf_id, revision=config.revision, trust_remote_code=config.trust_remote_code
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.hf_id,
        revision=config.revision,
        torch_dtype=_DTYPES[config.dtype],
        trust_remote_code=config.trust_remote_code,
    )
    model.to(device).eval()
    return LoadedModel(config=config, model=model, tokenizer=tokenizer, device=device)
