"""Compare SFT, DPO and GRPO on a tiny random-initialized language model."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from torch.nn import functional as F
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("alignlab")


def load_data(folder: Path) -> tuple[list[dict], list[dict]]:
    train = json.loads((folder / "train.json").read_text(encoding="utf-8"))
    test = json.loads((folder / "test.json").read_text(encoding="utf-8"))
    train_prompts = [row["prompt"] for row in train]
    test_prompts = [row["prompt"] for row in test]
    if not train or not test or len(train_prompts) != len(set(train_prompts)) or set(train_prompts) & set(test_prompts):
        raise ValueError("Train and test prompts must be nonempty, unique, and disjoint")
    for row in train + test:
        if not all(key in row for key in ("prompt", "answer", "chosen", "rejected")):
            raise ValueError("Dataset row is missing required fields")
        if row["chosen"] != row["answer"] or row["chosen"] == row["rejected"]:
            raise ValueError("Invalid preference label")
    return train, test


def make_tokenizer() -> PreTrainedTokenizerFast:
    tokens = ["<pad>", "<bos>", "<eos>", "<unk>", "add", "="] + [str(i) for i in range(10)]
    backend = Tokenizer(models.WordLevel({token: index for index, token in enumerate(tokens)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>",
                                        bos_token="<bos>", eos_token="<eos>", unk_token="<unk>")
    tokenizer.padding_side = "left"
    return tokenizer


def make_model(tokenizer: PreTrainedTokenizerFast) -> GPT2LMHeadModel:
    config = GPT2Config(vocab_size=len(tokenizer), n_positions=64, n_ctx=64,
                        n_embd=32, n_layer=1, n_head=2,
                        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        attn_pdrop=0.0, resid_pdrop=0.0, embd_pdrop=0.0)
    return GPT2LMHeadModel(config)


def score_completion(completion: str, expected: str) -> float:
    """Give exact sums top reward and nearby numeric answers partial reward."""
    parts = completion.strip().split()
    if not parts or not parts[0].isdigit():
        return -0.2
    return max(0.0, 1.0 - abs(int(parts[0]) - int(expected)) / 9.0)


def common_args(output: Path, steps: int, seed: int) -> dict:
    return {"output_dir": str(output), "max_steps": steps, "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1, "learning_rate": 0.001, "seed": seed, "data_seed": seed,
            "use_cpu": True, "report_to": "none", "save_strategy": "no",
            "logging_steps": max(1, steps // 10), "logging_first_step": False, "disable_tqdm": True,
            "dataloader_num_workers": 0}


def train_method(method: str, model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerFast,
                 train: list[dict], output: Path, steps: int, seed: int) -> tuple[GPT2LMHeadModel, dict]:
    settings = common_args(output / method, steps, seed)
    reward_trace: list[dict] = []
    if method == "sft":
        dataset = Dataset.from_list([{"prompt": row["prompt"], "completion": row["chosen"]} for row in train])
        args = SFTConfig(**settings, max_length=32, completion_only_loss=True)
        trainer = SFTTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    elif method == "dpo":
        dataset = Dataset.from_list([{"prompt": row["prompt"], "chosen": row["chosen"],
                                     "rejected": row["rejected"]} for row in train])
        args = DPOConfig(**settings, max_length=32, beta=0.1)
        trainer = DPOTrainer(model=model, ref_model=copy.deepcopy(model), args=args,
                             train_dataset=dataset, processing_class=tokenizer)
    elif method == "grpo":
        dataset = Dataset.from_list([{"prompt": row["prompt"], "answer": row["answer"]} for row in train])

        def reward(completions: list[str], answer: list[str], **_: object) -> list[float]:
            scores = [score_completion(completion, expected)
                      for completion, expected in zip(completions, answer)]
            reward_trace.extend({"completion": completion, "expected": expected, "reward": score}
                                for completion, expected, score in zip(completions, answer, scores))
            return scores

        args = GRPOConfig(**settings, num_generations=2, max_completion_length=4, use_vllm=False,
                          generation_batch_size=2)
        trainer = GRPOTrainer(model=model, reward_funcs=reward, args=args,
                              train_dataset=dataset, processing_class=tokenizer)
    else:
        raise ValueError(f"Unknown method: {method}")
    started = time.perf_counter()
    result = trainer.train()
    seconds = time.perf_counter() - started
    return trainer.model, {"train_loss": float(result.training_loss), "training_seconds": seconds,
                           "logged_steps": trainer.state.global_step, "reward_trace": reward_trace}


@torch.no_grad()
def evaluate(model: GPT2LMHeadModel, tokenizer: PreTrainedTokenizerFast, test: list[dict]) -> dict:
    model.eval()
    records = []
    correct = 0
    preference_correct = 0
    total_nll = 0.0
    for row in test:
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=False)
        logits = model(**encoded).logits[0, -1]
        answer_ids = tokenizer(row["answer"], add_special_tokens=False)["input_ids"]
        rejected_ids = tokenizer(row["rejected"], add_special_tokens=False)["input_ids"]
        if len(answer_ids) != 1 or len(rejected_ids) != 1:
            raise ValueError("Evaluation answers must each tokenize to one token")
        total_nll += F.cross_entropy(logits.unsqueeze(0), torch.tensor(answer_ids)).item()
        margin = (logits[answer_ids[0]] - logits[rejected_ids[0]]).item()
        preference_correct += int(margin > 0)
        output = model.generate(**encoded, max_new_tokens=2, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        generated = tokenizer.decode(output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        predicted = generated.split(" ")[0] if generated else ""
        hit = int(predicted == row["answer"])
        correct += hit
        records.append({"prompt": row["prompt"], "expected": row["answer"],
                        "generated": generated, "correct": hit, "preference_margin": margin})
    return {"exact_match": correct / len(test), "answer_nll": total_nll / len(test),
            "preference_accuracy": preference_correct / len(test), "generations": records}


def run(output: Path, data: Path, steps: int, seed: int) -> dict:
    if steps < 1:
        raise ValueError("steps must be positive")
    train, test = load_data(data)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = make_tokenizer()
    base = make_model(tokenizer)
    initial = copy.deepcopy(base.state_dict())
    initial_evaluation = evaluate(base, tokenizer, test)
    report = {"seed": seed, "steps_per_method": steps, "train_examples": len(train),
              "test_examples": len(test), "torch": torch.__version__,
              "trl": __import__("trl").__version__, "device": "cpu",
              "initial_evaluation": initial_evaluation,
              "model_config": {"vocab_size": len(tokenizer), "n_positions": 64,
                               "n_embd": 32, "n_layer": 1, "n_head": 2},
              "batch_size": 2, "learning_rate": 0.001,
              "data_sha256": {name: hashlib.sha256((data / f"{name}.json").read_bytes()).hexdigest()
                              for name in ("train", "test")},
              "methods": {}}
    for method in ("sft", "dpo", "grpo"):
        model = make_model(tokenizer)
        model.load_state_dict(initial)
        trained, training = train_method(method, model, tokenizer, train, output, steps, seed)
        evaluation = evaluate(trained, tokenizer, test)
        report["methods"][method] = {**training, "evaluation": evaluation,
                                      "parameters": sum(p.numel() for p in trained.parameters())}
        LOG.info("%s: held-out exact match %.3f, answer NLL %.3f", method,
                 evaluation["exact_match"], evaluation["answer_nll"])
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "train_loss", "exact_match",
                                                     "answer_nll", "preference_accuracy",
                                                     "training_seconds", "steps"])
        writer.writeheader()
        for method, metrics in report["methods"].items():
            writer.writerow({"method": method, "train_loss": metrics["train_loss"],
                             "exact_match": metrics["evaluation"]["exact_match"],
                             "answer_nll": metrics["evaluation"]["answer_nll"],
                             "preference_accuracy": metrics["evaluation"]["preference_accuracy"],
                             "training_seconds": metrics["training_seconds"], "steps": metrics["logged_steps"]})
    rewards = [row["reward"] for row in report["methods"]["grpo"]["reward_trace"]]
    if rewards:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.hist(rewards, bins=10, edgecolor="black")
        plt.xlabel("GRPO rollout reward")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(output / "grpo_rewards.png", dpi=150)
        plt.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "cpu-smoke")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    run(args.output, args.data, args.steps, args.seed)


if __name__ == "__main__":
    main()
