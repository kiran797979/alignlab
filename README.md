# AlignLab

AlignLab is a controlled, small-scale comparison of supervised fine-tuning (SFT), direct preference optimization (DPO), and group relative policy optimization (GRPO). It uses the [Hugging Face TRL](https://github.com/huggingface/trl) trainers as a pinned dependency, a tiny randomly initialized GPT-2 style model, and a locally authored arithmetic dataset. It is a research smoke test, not a useful arithmetic model or a claim about large-model alignment.

## Problem and features

SFT, DPO, and GRPO use different objectives, so their training losses cannot be compared directly. AlignLab instead starts all three from identical model weights, holds prompt splits, tokenizer, random seed, batch size, and 50 optimizer steps fixed, then evaluates the same five held-out prompts with common metrics: exact-match generation, answer negative log likelihood, and preference ranking. It records raw generations and GRPO rollout rewards in JSON, a comparison CSV, and a reward histogram.

## Architecture

```mermaid
flowchart LR
  A[Authored arithmetic pairs] --> B[Disjoint train/test prompts]
  B --> C[Shared word-level tokenizer]
  C --> D[Same random initial GPT-2 model]
  D --> E[SFTTrainer]
  D --> F[DPOTrainer + frozen reference]
  D --> G[GRPOTrainer + numeric reward]
  E --> H[Shared held-out evaluation]
  F --> H
  G --> H
  H --> I[JSON, CSV, reward plot]
```

The application is a local command line experiment. There is no web frontend, database, or HTTP API. `alignlab/experiment.py` creates a 16-token vocabulary and a one-layer, 32-dimensional GPT-2 style language model. TRL supplies the three trainers. AlignLab supplies the data, model initialization controls, reward design, common evaluation, and reporting.

## Installation and configuration

The recorded run used Windows, Python 3.12, PyTorch 2.10.0+cpu, TRL 1.19.0, Transformers 4.57.3, Datasets 4.7.0, Accelerate 1.12.0, and PEFT 0.18.0. From this directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe data/generate.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m alignlab.experiment --steps 50
```

The included `.env.example` confirms that no API key is needed. The experiment initializes its model locally and uses no external data or model download. It accepts `--data`, `--output`, `--steps`, and `--seed`. Runs write to `results/cpu-smoke/` by default. A GPU experiment would require a CUDA-enabled PyTorch build and a revised device configuration; no GPU result is claimed here.

## Actual CPU results

Twenty authored examples train each method; five disjoint examples are held out. The initial untrained model had 0% exact match, answer NLL 2.85675, and 20% preference accuracy. After 50 steps per method:

| Method | Exact match | Answer NLL ↓ | Preference accuracy | Train seconds |
|---|---:|---:|---:|---:|
| SFT | 20% (1/5) | 2.62285 | 20% | 0.796 |
| DPO | 0% (0/5) | 2.90641 | 40% | 0.910 |
| GRPO | 20% (1/5) | 2.57525 | 40% | 1.183 |

These are observed values on this tiny dataset, not evidence that one method is generally better. Each method's loss is objective-specific. A second local run reproduced all three held-out metrics exactly. The raw results are in [results.json](results/cpu-smoke/results.json) and [comparison.csv](results/cpu-smoke/comparison.csv). The plot below shows the observed GRPO reward distribution, not model quality.

![GRPO rollout rewards from the CPU run](results/cpu-smoke/grpo_rewards.png)

## Testing and research limitations

`python -m unittest discover -s tests -v` checks prompt disjointness, leakage rejection, tokenizer boundary alignment, and reward ordering. `RESEARCH_REPORT.md` documents the hypothesis, split, controls, metrics, results, and limitations. Five held-out prompts are too few for a reliable estimate; the synthetic task is intentionally narrow. No natural-language benchmark, multiple seeds, GPU experiment, or large-model result was run. See [VALIDATION.md](VALIDATION.md) for PASS/FAIL/NOT RUN checks.

## Engineering decisions and attribution

Using a locally initialized small model avoids hidden checkpoint and dataset license issues and makes the CPU run fast. A frozen reference is passed explicitly to DPO. GRPO uses a shaped numeric reward with exact answers highest and nearby numbers lower. Reward traces are retained to verify that sampling produced a learning signal. AlignLab's code and data are MIT licensed; TRL and its trainer implementations remain the work of Hugging Face contributors under Apache 2.0. See [UPSTREAM.md](UPSTREAM.md) and [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
