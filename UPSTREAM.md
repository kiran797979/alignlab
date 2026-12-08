# Upstream provenance

- Repository: https://github.com/huggingface/trl
- Current main commit inspected on 2026-12-08: `2e57fb650fd00b07c33db01735226228d5178c9c`.
- Latest published release found on 2026-12-08: `v1.19.0`, published 2026-11-25; tag resolves to commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`.
- License: Apache License 2.0, with a standalone `LICENSE` in the repository.
- Acquisition decision: TRL is a large framework. AlignLab will install a pinned release as a dependency and build an independent experiment application; no TRL source archive has been copied into this directory.
- The training algorithms and trainer implementations belong to Hugging Face contributors. AlignLab will claim only its own experiment design, dataset preparation, evaluation, and reporting.
