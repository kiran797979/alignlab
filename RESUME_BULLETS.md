# AlignLab resume draft

**Stack:** Python, PyTorch, Hugging Face TRL/Transformers/Datasets, Matplotlib, GitHub Actions. **Target roles:** AI Research Intern, AI Engineer. **GitHub URL:** https://github.com/kiran797979/alignlab and user approval.

```latex
\item Built a controlled CPU experiment comparing TRL SFT, DPO and GRPO on identical tiny-model initial weights, disjoint synthetic arithmetic prompts, and a fixed 50-step budget.
\item Implemented a shared held-out evaluator for exact match, answer negative log likelihood and preference ranking; saved raw generations and rewards and reproduced all metrics in a second run.
```

On five held-out prompts, SFT and GRPO each reached 1/5 exact match while DPO reached 0/5. This is a smoke result, not a general model-quality claim. The trainer algorithms are inherited from Hugging Face TRL; the experiment setup and evaluation are original.
