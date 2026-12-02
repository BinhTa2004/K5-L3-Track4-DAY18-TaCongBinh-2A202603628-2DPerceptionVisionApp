"""Compare translation augmentation on validation, then freeze model and threshold."""
import argparse
import csv
from datetime import datetime, timezone
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .common import ROOT, CLASSES, load_split, sha256, write_json
from .model import ShapeCNN

SEED = 17

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

def translate_batch(x, generator, pixels=4):
    if not pixels:
        return x
    p = pixels
    padded = nn.functional.pad(x, (p, p, p, p), value=1)
    shifts = torch.randint(-p, p + 1, (len(x), 2), generator=generator)
    return torch.stack([padded[i, :, p+dy:p+dy+64, p+dx:p+dx+64]
                        for i, (dy, dx) in enumerate(shifts.tolist())])

@torch.inference_mode()
def logits_for(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(128)])

def fit(tag, shift, xtr, ytr, xval, yval, epochs):
    seed_everything()
    model = ShapeCNN()
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=96, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    aug_rng = torch.Generator().manual_seed(SEED + 1000)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.002,
                                                   total_steps=epochs * len(loader))
    best_key, best_state, history = (-1, -float("inf")), None, []
    start = time.perf_counter()
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for x, y in loader:
            out = model(translate_batch(x, aug_rng, shift))
            loss = nn.functional.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            scheduler.step()
            total_loss += loss.item() * len(y)
        logits = logits_for(model, xval)
        acc = (logits.argmax(1) == yval).float().mean().item()
        val_loss = nn.functional.cross_entropy(logits, yval).item()
        history.append(dict(trial=tag, shift_pixels=shift, seed=SEED, epoch=epoch,
                            train_loss=total_loss / len(ytr), val_loss=val_loss,
                            val_accuracy=acc, elapsed_s=time.perf_counter()-start))
        key = acc, -val_loss
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"{tag} epoch {epoch:02d}/{epochs}: val_acc={acc:.4f}, val_loss={val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    probabilities = logits_for(model, xval).softmax(1)
    return {"tag": tag, "shift_pixels": shift, "best_epoch": best_epoch,
            "val_accuracy": best_key[0], "val_loss": -best_key[1],
            "train_s": time.perf_counter()-start, "state": best_state,
            "probabilities": probabilities}, history

def choose_threshold(probabilities, labels, target=0.95, min_coverage=0.5):
    confidence, predictions = probabilities.max(1)
    sweep = []
    # The app only auto-counts above a conservative confidence floor.
    for threshold in [round(0.80 + i * 0.01, 2) for i in range(20)]:
        accepted = confidence >= threshold
        count = int(accepted.sum())
        accuracy = float((predictions[accepted] == labels[accepted]).float().mean()) if count else 0.0
        sweep.append({"threshold": threshold, "accepted": count,
                      "coverage": count / len(labels), "accepted_accuracy": accuracy})
    eligible = [r for r in sweep if r["accepted_accuracy"] >= target and r["coverage"] >= min_coverage]
    if eligible:
        chosen = max(eligible, key=lambda r: (r["coverage"], r["accepted_accuracy"], r["threshold"]))
    else:
        # Report failure to meet the declared target instead of inventing a successful threshold.
        chosen = max((r for r in sweep if r["coverage"] >= min_coverage),
                     key=lambda r: (r["accepted_accuracy"], r["coverage"], -r["threshold"]))
    return chosen, sweep, bool(eligible)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("--epochs must be positive")
    model_dir, doc_dir = args.out / "models", args.out / "docs"
    if (model_dir / "selection.json").exists():
        raise SystemExit("Frozen model exists; reproduce with --out runs/reproduce instead.")
    model_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    # The test split is never loaded by training or threshold selection.
    xtr, ytr, _ = load_split("train", args.dataset)
    xval, yval, _ = load_split("val", args.dataset)
    trials, history = [], []
    for tag, shift in (("baseline", 0), ("shift4", 4)):
        trial, log = fit(tag, shift, xtr, ytr, xval, yval, args.epochs)
        trials.append(trial)
        history.extend(log)
    best = max(trials, key=lambda t: (t["val_accuracy"], -t["val_loss"]))
    threshold, sweep, target_met = choose_threshold(best["probabilities"], yval)
    with (doc_dir / "train-log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    torch.save({"state_dict": best["state"], "classes": list(CLASSES)}, model_dir / "final.pt")
    selection = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "ShapeCNN", "chosen_trial": best["tag"], "seed": SEED,
        "epochs_per_trial": args.epochs, "selected_epoch": best["best_epoch"],
        "threshold": threshold["threshold"], "threshold_validation": threshold,
        "threshold_target_met": target_met, "target_accepted_accuracy": 0.95,
        "target_min_coverage": 0.5, "target_raw_accuracy": 0.90,
        "selection_rule": "Highest val_accuracy; tie-break lower val_loss. Among thresholds 0.80..0.99, maximize val coverage subject to accepted_accuracy>=0.95 and coverage>=0.5; ties prefer higher threshold.",
        "trials": [{k: t[k] for k in ("tag","shift_pixels","best_epoch","val_accuracy","val_loss","train_s")} for t in trials],
        "checkpoint_sha256": sha256(model_dir / "final.pt"),
        "manifest_sha256": sha256(args.dataset / "manifest.csv"),
        "train_log_sha256": sha256(doc_dir / "train-log.csv"),
        "parameter_count": sum(p.numel() for p in ShapeCNN().parameters()),
        "train_images": len(ytr), "validation_images": len(yval),
        "test_used_for_selection": False, "cpu_threads": 4, "torch": torch.__version__}
    write_json(model_dir / "selection.json", selection)
    (model_dir / "conf.txt").write_text(str(threshold["threshold"]) + "\n", encoding="utf-8")
    write_json(doc_dir / "validation-thresholds.json", sweep)
    print("FROZEN:", json.dumps(selection, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
