"""Select real, already-measured test examples for the UI; never changes the model."""
import csv
from .common import ROOT, CLASSES, write_json

def main():
    with (ROOT / "docs/test-predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    examples = []
    for name in CLASSES:
        row = next(r for r in rows if r["true"] == name and r["correct"] == "True" and r["accepted"] == "True")
        examples.append({"name": f"{name}-mau-ro.png", "path": "dataset/" + row["path"],
                         "ground_truth": row["true"], "scenario": "correct"})
    error = next((r for r in rows if r["correct"] == "False"), None)
    hard = next((r for r in rows if r["correct"] == "True" and r["accepted"] == "False"), None)
    for row, scenario in ((error, "real_test_error"), (hard, "correct_but_review")):
        if row:
            examples.append({"name": f"{row['true']}-{scenario}.png", "path": "dataset/" + row["path"],
                             "ground_truth": row["true"], "scenario": scenario})
    write_json(ROOT / "docs/demo/examples.json", examples)
    print("Demo examples:", len(examples))

if __name__ == "__main__":
    main()
