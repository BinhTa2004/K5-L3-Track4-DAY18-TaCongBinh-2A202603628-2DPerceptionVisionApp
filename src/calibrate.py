"""Recalibrate ONLY on validation before test; useful when the counting policy changes."""
from datetime import datetime, timezone
import json
import torch
from .common import ROOT, Predictor, load_split, write_json
from .train import choose_threshold, logits_for

def main():
    if (ROOT / "docs/test-metrics.json").exists():
        raise SystemExit("Test already measured: model and policy must stay frozen.")
    torch.set_num_threads(4)
    predictor = Predictor()
    x, y, _ = load_split("val")
    choice, sweep, met = choose_threshold(logits_for(predictor.model, x).softmax(1), y)
    previous = predictor.selection
    write_json(ROOT / "docs/initial-selection.json", previous)
    selection = dict(previous)
    selection.update(
        threshold=choice["threshold"], threshold_validation=choice, threshold_target_met=met,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        selection_rule="Highest val_accuracy; tie-break lower val_loss. Among thresholds 0.80..0.99, maximize val coverage subject to accepted_accuracy>=0.95 and coverage>=0.5; ties prefer higher threshold.",
        policy_note="A minimum confidence of 0.80 was introduced before test evaluation to support manual review. No model weights changed.")
    write_json(ROOT / "models/selection.json", selection)
    (ROOT / "models/conf.txt").write_text(str(choice["threshold"]) + "\n", encoding="utf-8")
    write_json(ROOT / "docs/validation-thresholds.json", sweep)
    print(json.dumps(choice), "target_met", met)

if __name__ == "__main__":
    main()
