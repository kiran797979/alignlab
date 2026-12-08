import json
import tempfile
import unittest
from pathlib import Path

from alignlab.experiment import load_data, make_tokenizer, score_completion


class AlignLabTests(unittest.TestCase):
    def test_train_and_test_prompts_are_disjoint(self):
        folder = Path(__file__).resolve().parents[1] / "data"
        train, test = load_data(folder)
        self.assertFalse({row["prompt"] for row in train} & {row["prompt"] for row in test})

    def test_rejects_leaked_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            row = {"prompt": "add 1 2 = ", "answer": "3", "chosen": "3", "rejected": "4"}
            for name in ("train", "test"):
                (folder / f"{name}.json").write_text(json.dumps([row]), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_data(folder)

    def test_prompt_boundary_is_token_aligned(self):
        tokenizer = make_tokenizer()
        prompt = "add 1 2 = "
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        combined = tokenizer(prompt + "3", add_special_tokens=False)["input_ids"]
        self.assertEqual(prefix, combined[:len(prefix)])

    def test_reward_prefers_correct_and_near_numeric(self):
        self.assertGreater(score_completion("3", "3"), score_completion("4", "3"))
        self.assertGreater(score_completion("4", "3"), score_completion("garbage", "3"))


if __name__ == "__main__":
    unittest.main()
