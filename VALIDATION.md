# Validation record, 2026-12-08

| Category | Result | Evidence / limit |
|---|---|---|
| Installation | PASS | Pinned TRL, Transformers, Datasets, Accelerate, and PEFT imported in isolated `.venv` with inherited CPU PyTorch; editable package install succeeded. A fully fresh dependency download has not been tested. |
| Build | PASS | Python source imports and executes. |
| Application startup | PASS | `python -m alignlab.experiment --steps 50` completed SFT, DPO, and GRPO trainers. |
| Unit/integration tests | PASS | Four tests passed. |
| Evaluation | PASS | All methods evaluated on the same five untouched test prompts; raw generations and metrics saved. |
| Reproducibility | PASS | Second run in a separate output directory reproduced exact match, answer NLL, and preference accuracy exactly for all methods. |
| API endpoints | NOT RUN | No HTTP API. |
| Frontend | NOT RUN | No frontend. |
| Dependency compatibility | PASS | Relevant TRL imports and all three trainers worked. `pip check` also reports unrelated inherited global `gtts`/`click` and `thinc`/`numpy` conflicts; those packages are unused by AlignLab. |
| Exposed secrets | PASS | No credentials required; original source/config scan found no credential-like assignments. |
| License and attribution | PASS | Original code/data MIT; TRL Apache-2.0 dependency pinned and attributed. |
| Benchmark authenticity | PASS | JSON/CSV/PNG from actual CPU run; objective losses and timings are not cross-method benchmarks. |
| GPU experiment | NOT RUN | Installed PyTorch is CPU-only. |

The small CPU comparison scope is complete. No broad alignment or GPU performance claim is made.
