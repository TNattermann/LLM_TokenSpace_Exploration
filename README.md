# Master Thesis

RPTU Kaiserslautern-Landau

Exploring the token space of LLMs along the temperature axis: load open-access
models, run them token by token, and record the raw logits at every decision point.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync          # creates .venv with all dependencies and installs the package
uv run pytest    # checks stepwise inference against Hugging Face generate()
```

## Running experiments

Experiments are steered by [Hydra](https://hydra.cc) configs in `configs/`.
Each run writes to `outputs/<date>/<time>_<model>/`: the resolved config in
`.hydra/`, a log, and one JSON trace per prompt in `traces/`.

```bash
uv run tokenspace-run                                        # defaults: gpt2, greedy, example prompts
uv run tokenspace-run model=qwen2.5-0.5b-instruct            # switch model
uv run tokenspace-run decoding=sampling decoding.min_p=0.05  # switch decoding, override a value
uv run tokenspace-run +experiment=smoke                      # a bundled experiment
uv run tokenspace-run -m decoding=sampling decoding.temperature=0.5,1.0,1.5  # sweep
uv run tokenspace-run record.save_full_logits=true           # also save all raw logits (float32)
```

| Config group | Selects | Add a new one by |
| --- | --- | --- |
| `configs/model/` | Hugging Face model, revision, dtype, device, chat template | copying a file and changing `hf_id` |
| `configs/decoding/` | greedy or sampling; temperature, top-k, top-p, relative min-p | copying a file |
| `configs/prompts/` | a prompt set (`entries` with `id` and `text`) | adding a YAML file |
| `configs/experiment/` | a bundle of overrides for a reproducible run | adding a file starting with `# @package _global_` |

## Code

| Module | Purpose |
| --- | --- |
| `src/tokenspace/loading.py` | `load_model()`: tokenizer and model from the Hub, prompt encoding (with chat template) |
| `src/tokenspace/decoding.py` | Temperature, then top-k / top-p / relative min-p; token selection |
| `src/tokenspace/stepper.py` | `StepwiseGenerator`: one forward pass per token with KV cache; records raw logits, rank, log-probability, entropy and top-1/top-2 logit gap per step; `step(token_id)` forces a token, `fork()` branches the state |
| `src/tokenspace/run.py` | Hydra entry point (`tokenspace-run`) |

Stepping through a response in Python:

```python
from tokenspace import DecodingConfig, ModelConfig, StepwiseGenerator, load_model

lm = load_model(ModelConfig(name="gpt2", hf_id="openai-community/gpt2"))
gen = StepwiseGenerator(lm, DecodingConfig(strategy="greedy", max_new_tokens=20))
gen.start(lm.encode_prompt("The capital of France is"))

while not gen.done:
    logits = gen.next_logits          # raw logits of the next token, shape (vocab,)
    record = gen.step()               # or gen.step(token_id) to force a token
    print(record.token, record.top1_top2_logit_gap)
```

## Platform notes

This machine is an Intel Mac, which pins `torch==2.2.2` (the last release with
macOS x86_64 wheels). That in turn requires `numpy<2` and `transformers<5`
(5.x needs torch >= 2.6). On a Linux or Apple-silicon machine these pins can be lifted.

## Experiment: weakest token

`uv run tokenspace-weakest` (config: `configs/weakest_token.yaml`) finds, for each
prompt, the step of the greedy response whose alternative becomes reachable at
the lowest temperature under relative min-p applied after temperature.

Token j is admissible at temperature T iff p_j / p_max ≥ min_p. The softmax
normaliser cancels in that ratio, which gives the closed form

    T*_j = (z_max − z_j) / ln(1 / min_p)

so the weakest token is the step with the smallest top-1/top-2 logit gap
(`src/tokenspace/thresholds.py`). The run also checks T* against an iterative
temperature sweep through the decoding code, and forces the alternative to show
the response that becomes reachable above T*. Results go to
`outputs/weakest_token/<date>/<time>_<model>/weakest_token.json`. Full write-up:
[docs/experiments/01_weakest_token.md](docs/experiments/01_weakest_token.md).

```bash
uv run tokenspace-weakest model=qwen2.5-0.5b-instruct min_p=0.05
uv run tokenspace-weakest -m min_p=0.01,0.05,0.1,0.2
```
