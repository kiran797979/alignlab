# AlignLab implementation plan

1. Pin `trl==1.19.0` and compatible Transformers, Datasets, Accelerate, and PEFT versions in an isolated Python environment. Record successful import and CPU baseline before implementing experiments.
2. Use an openly licensed or newly authored small prompt, response, and preference dataset. Record source and license, use disjoint splits, and keep evaluation prompts untouched during tuning.
3. Use one small model family and tokenizer. Implement SFT, DPO, and GRPO configurations with common seed and documented compute budget. Keep objective-specific hyperparameters visible.
4. Run a lightweight CPU smoke test for each feasible method; document any method that cannot run within local hardware limits. Prepare a reproducible GPU configuration but do not claim unexecuted results.
5. Evaluate generations on the same held-out prompts using consistent metrics, save raw JSON/CSV, generate plots and a research report, and clearly separate observed outcomes from expectations.
6. Add tests, CI, environment example, licensing, README, contributions, validation, interview guide, and resume draft. Commit original code in a separate local repository. Request approval before publishing publicly.
