"""Check source isolation, image hashes and create test-label review sheets."""
import argparse
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
from .common import ROOT, CLASSES, load_rows, sha256, write_json

def audit(dataset):
    rows = load_rows(dataset)
    sources = {split: {r["source"] for r in rows if r["split"] == split}
               for split in ("train", "val", "test")}
    assert not (sources["train"] & sources["val"] or sources["train"] & sources["test"]
                or sources["val"] & sources["test"]), "Source leakage."
    assert len({r["path"] for r in rows}) == len(rows), "Duplicate paths."
    assert len({r["sha256"] for r in rows}) == len(rows), "Duplicate file hashes."
    for r in rows:
        assert CLASSES[int(r["label"])] == r["class_name"], "Label mapping mismatch."
        assert sha256(Path(dataset) / r["path"]) == r["sha256"], r["path"]
        with Image.open(Path(dataset) / r["path"]) as image:
            assert image.size == (64, 64) and image.mode == "L"
            image.verify()
    return {"images": len(rows), "source_overlap": 0, "duplicate_hashes": 0,
            "counts": dict(Counter(r["split"] for r in rows)),
            "sources": {s: len(v) for s, v in sources.items()},
            "manifest_sha256": sha256(Path(dataset) / "manifest.csv")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--output", type=Path, default=ROOT / "docs/data-audit")
    args = ap.parse_args()
    result = audit(args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    test = [r for r in load_rows(args.dataset) if r["split"] == "test"]
    pages = []
    for start in range(0, len(test), 48):
        sheet = Image.new("RGB", (8 * 106, 6 * 99), "#eef1f4")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(test[start:start + 48]):
            x, y = k % 8 * 106, k // 8 * 99
            with Image.open(args.dataset / row["path"]) as image:
                sheet.paste(image.resize((76, 76)).convert("RGB"), (x + 15, y + 2))
            draw.text((x + 3, y + 80), f"{start+k:03d} {row['class_name']}", fill="#182230")
        name = f"test-labels-{start//48+1:02d}.jpg"
        sheet.save(args.output / name, quality=92)
        pages.append(name)
    result["test_review_sheets"] = pages
    result["review_status"] = "Automatic checks passed; visual review is recorded separately."
    write_json(args.output / "audit.json", result)
    print(result)

if __name__ == "__main__":
    main()
