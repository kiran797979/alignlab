# Upstream architecture inspection

TRL is a Python library layered on Transformers and Accelerate. It supplies dedicated SFT, DPO, and GRPO trainers, with optional PEFT and quantization integrations. The repository has package code under `trl/`, examples, tests, documentation, and CI. Its core is a training library, not an application with a frontend, HTTP backend, or database.

The current upstream examples use much larger models and optional CUDA infrastructure. The local machine has an RTX 3050 Laptop GPU with 4 GB VRAM, but the installed PyTorch build is CPU-only. At the pre-implementation baseline, Python 3.12 had `transformers`; `trl`, `datasets`, `peft`, and `accelerate` were absent. Upstream baseline runtime was **NOT RUN** for that reason. Source and dependency inspection preceded AlignLab code changes; no upstream code was modified.

AlignLab now supplies a controlled local dataset and one small model, keeping the tokenizer, train/evaluation splits, seed, optimizer budget, and evaluation prompts fixed across SFT, DPO, and GRPO where those objectives permit fair comparison. Differences in training objectives must be stated explicitly; raw loss values are not directly comparable across algorithms. All three pinned trainer APIs completed a CPU run and their generated outputs are in `results/cpu-smoke/`.
