"""Create authored, deterministic arithmetic instruction and preference data."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent
rows = []
for left in range(5):
    for right in range(5):
        answer = str(left + right)
        rows.append({"prompt": f"add {left} {right} = ", "answer": answer,
                     "chosen": answer, "rejected": str((left + right + 1) % 9),
                     "left": left, "right": right})
split = {"train": [row for row in rows if row["right"] != (row["left"] + 2) % 5],
         "test": [row for row in rows if row["right"] == (row["left"] + 2) % 5]}
for name, content in split.items():
    (base / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
