import csv
import json
from pathlib import Path
from peft import PeftModel
from common import get_tokenizer, load_base, generate_answer

def main():
    rows = [
        json.loads(line) for line in Path("data/test.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert rows
    adapter = "artifacts/adapter"
    tokenizer = get_tokenizer(adapter)
    base = load_base()
    base_answers = [
        generate_answer(base, tokenizer, x["messages"][:-1])
        for x in rows
    ]

    # Reuse the same frozen base and attach the trained adapter.
    tuned = PeftModel.from_pretrained(base, adapter)
    tuned_answers = [
        generate_answer(tuned, tokenizer, x["messages"][:-1])
        for x in rows
    ]

    Path("results").mkdir(exist_ok=True)
    with open("results/predictions.jsonl", "w", encoding="utf-8") as f:
        for x, before, after in zip(rows, base_answers, tuned_answers):
            result = {
                "id": x["id"],
                "topic": x["topic"],
                "question": x["messages"][-2]["content"],
                "reference": x["messages"][-1]["content"],
                "base": before,
                "fine_tuned": after,
            }
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print("\nQUESTION:", result["question"])
            print("BASE:", before)
            print("TUNED:", after)

    # Blank ratings for human evaluation, not automatically invented scores.
    with open("results/scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "model", "correctness", "commands",
                         "safety", "clarity", "notes"])
        for x in rows:
            for model in ("base", "fine_tuned"):
                writer.writerow([x["id"], model, "", "", "", "", ""])

if __name__ == "__main__":
    main()
