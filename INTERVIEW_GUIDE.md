# AlignLab interview guide

## Explain the setup

The project constructs one tiny tokenizer and GPT-2 style causal model, copies identical random weights into three runs, and uses TRL's SFT, DPO, and GRPO trainers for 50 steps each. Train/test prompt pairs are disjoint. The same held-out evaluator records greedy exact match, answer-token NLL, and chosen-over-rejected logit ranking. GRPO also records every sampled reward.

## Algorithms and trade-offs

SFT maximizes likelihood of preferred completions. DPO optimizes chosen versus rejected preferences relative to a frozen reference policy. GRPO samples groups of completions and updates the policy from relative rewards. Their training losses measure different objectives, so the shared evaluator is essential. The shaped numeric reward gives exact sums top score and near misses partial credit, but it is specific to the synthetic arithmetic task.

## Expected questions

1. Why must the prompt be token-aligned with the completion for SFT/DPO?
2. Why does DPO need a reference model, and how is it frozen?
3. How does GRPO use reward variation within a sampled group?
4. Which controls make the three runs comparable, and what remains incomparable?
5. Why are five held-out prompts inadequate for a broad conclusion?
6. How would you scale this to a licensed natural-language dataset and multiple seeds?
7. Why can answer NLL improve while greedy exact match stays unchanged?
