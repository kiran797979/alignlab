# AlignLab research report

## Question and hypothesis

Under a shared small-model initialization and 50-step CPU budget, do SFT, DPO, and GRPO change held-out answer likelihood, exact-match generation, and preference ranking differently? The expectation is that the objectives can produce different behaviors; this experiment is too small to identify a generally superior method.

## Data and controls

`data/generate.py` authors 25 arithmetic prompts of the form `add a b = `. The prompt and preference labels are original data under the AlignLab MIT license. Five pairs (one per left operand, chosen by a fixed right-operand rule) are held out before training; 20 pairs remain for training. No prompt appears in both splits. The tokenizer vocabulary includes digits, prompt tokens, and special tokens. The same tokenizer and randomly initialized one-layer GPT-2 style model are reused across methods. Each trainer receives a copy of identical starting weights, seed 2027, batch size 2, learning rate 0.001, and 50 optimizer steps. DPO also receives a frozen copy as its reference model. GRPO samples two completions and scores exact sums highest, nearby numbers progressively lower, and non-numeric outputs below numeric answers.

The training objectives are not identical, so their loss values must not be compared as if they had the same scale. The common held-out metrics are exact-match greedy generation, one-token answer negative log likelihood (lower is better), and chosen-over-rejected logit ranking. The test prompts are used only after training. A second independent run reproduced all three held-out metrics for all three methods exactly.

## Actual CPU results, 2026-12-08

| Model | Exact match | Answer NLL ↓ | Preference accuracy |
|---|---:|---:|---:|
| Untrained baseline | 0/5 | 2.85675 | 1/5 |
| SFT | 1/5 | 2.62285 | 1/5 |
| DPO | 0/5 | 2.90641 | 2/5 |
| GRPO | 1/5 | 2.57525 | 2/5 |

Raw generations, preference margins, GRPO reward traces, dependency versions, and data hashes are in `results/cpu-smoke/results.json`; the comparison CSV and reward histogram are in the same directory. The observed GRPO rewards ranged from -0.2 to 1.0 and produced nonzero gradients in the run. Training seconds were 0.796, 0.910, and 1.183 respectively, excluding import, data preparation, and evaluation; these single-run times are not a speed benchmark.

## Compute and limitations

Windows build 26300, 16.83 GB RAM, RTX 3050 Laptop GPU with 4 GB VRAM, but installed PyTorch 2.10.0+cpu. All training was CPU only. The model and dataset are intentionally tiny; five test prompts cannot support statistical conclusions, and the arithmetic task is not representative of instruction following or preference alignment on natural language. There is one seed, one model architecture, one budget, and no large-model or GPU experiment. DPO and GRPO optimize different preferences/rewards, so even the controlled setup cannot isolate only algorithm implementation. A stronger study needs a suitably licensed natural-language dataset, multiple seeds, larger models, confidence intervals, and a separate final test set.

## References

- Hugging Face contributors, [TRL](https://github.com/huggingface/trl), pinned release and license in `UPSTREAM.md`.
- [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer), [DPOTrainer documentation](https://huggingface.co/docs/trl/dpo_trainer), and [GRPOTrainer documentation](https://huggingface.co/docs/trl/grpo_trainer).
