"""Integration checks for source leakage, provenance, inference and app counting."""
import csv
from datetime import datetime
import json
import io
from pathlib import Path
import sys
import unittest
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit_data import audit
from src.common import ROOT, Predictor, CLASSES, decide, summarize, preprocess, sha256, load_split, image_from_bytes
from src.generate_data import render
from src.train import choose_threshold, logits_for

class ShapeSortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.predictor = Predictor()

    def test_source_isolation_hashes_and_balance(self):
        result = audit(ROOT / "dataset")
        self.assertEqual(result["counts"], {"train":2688,"val":576,"test":576})
        self.assertEqual(result["source_overlap"], 0)
        from src.common import load_rows
        rows = load_rows()
        from collections import Counter
        for source in {r["source"] for r in rows}:
            counts = Counter(r["class_name"] for r in rows if r["source"] == source)
            self.assertEqual(counts, {name:24 for name in CLASSES})

    def test_generated_labels_reproduce_pixels_across_sources(self):
        for source in (0, 28, 34, 39):
            for label, name in enumerate(CLASSES):
                split = "train" if source == 0 else "val" if source == 28 else "test"
                path = ROOT / f"dataset/images/{split}/s{source:02d}-{name}-00.png"
                generated, _ = render(source, label, 0)
                with Image.open(path) as saved:
                    np.testing.assert_array_equal(np.asarray(saved), np.asarray(generated))

    def test_low_confidence_predictions_are_not_counted(self):
        probabilities = [[.79,.07,.07,.07], [.01,.96,.02,.01], [.01,.01,.97,.01]]
        decisions = decide(probabilities, .8)
        result = summarize(decisions)
        self.assertEqual(result["counts"], {"circle":0,"square":1,"triangle":1,"star":0})
        self.assertEqual(result["review"], 1)
        self.assertEqual(sum(result["counts"].values())+result["review"],result["total"])

    def test_transparency_is_composited_on_white(self):
        white = Image.new("RGB", (80, 40), "white")
        transparent = Image.new("RGBA", (80,40), (0,0,0,0))
        self.assertTrue(torch.equal(preprocess(white), preprocess(transparent)))
        self.assertEqual(tuple(preprocess(white).shape), (1,64,64))
        self.assertEqual(float(preprocess(white).min()), 1.0)

    def test_frozen_checkpoint_and_metrics_provenance(self):
        selection = self.predictor.selection
        metrics = json.loads((ROOT/"docs/test-metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(sha256(ROOT/"models/final.pt"), selection["checkpoint_sha256"])
        self.assertEqual(sha256(ROOT/"docs/train-log.csv"), selection["train_log_sha256"])
        self.assertEqual(selection["checkpoint_sha256"],metrics["checkpoint_sha256"])
        self.assertEqual(selection["manifest_sha256"],metrics["manifest_sha256"])
        self.assertFalse(selection["test_used_for_selection"])
        self.assertLess(datetime.fromisoformat(selection["frozen_at_utc"]),
                        datetime.fromisoformat(metrics["evaluated_at_utc"]))

    def test_empty_or_invalid_upload_is_rejected(self):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buffer, format="PNG")
        with self.assertRaises(ValueError):
            image_from_bytes(buffer.getvalue())
        with self.assertRaises(OSError):
            image_from_bytes(b"not an image")

    def test_validation_alone_reproduces_the_selected_threshold(self):
        x,y,_ = load_split("val")
        choice,_,met=choose_threshold(logits_for(self.predictor.model,x).softmax(1),y)
        self.assertEqual(choice["threshold"],self.predictor.threshold)
        self.assertEqual(choice["accepted"],self.predictor.selection["threshold_validation"]["accepted"])
        self.assertTrue(met)

    def test_test_log_numbers_are_consistent(self):
        with (ROOT/"docs/test-predictions.csv").open(newline="",encoding="utf-8") as handle:
            rows=list(csv.DictReader(handle))
        metrics=json.loads((ROOT/"docs/test-metrics.json").read_text(encoding="utf-8"))
        correct=sum(r["correct"]=="True" for r in rows)
        accepted=[r for r in rows if r["accepted"]=="True"]
        self.assertEqual(len(rows),metrics["test_images"])
        self.assertEqual(len(rows)-correct,metrics["errors"])
        self.assertAlmostEqual(correct/len(rows),metrics["accuracy"],places=6)
        self.assertEqual(len(accepted),metrics["accepted"])
        self.assertAlmostEqual(sum(r["correct"]=="True" for r in accepted)/len(accepted),
                               metrics["accepted_accuracy"],places=6)

    def test_batch_and_single_image_inference_agree(self):
        entries=json.loads((ROOT/"docs/demo/examples.json").read_text(encoding="utf-8"))
        images=[]
        for r in entries:
            with Image.open(ROOT/r["path"]) as image:
                images.append(image.copy())
        batched=self.predictor.predict(images)
        for image,many in zip(images,batched):
            single=self.predictor.predict([image])[0]
            self.assertEqual(many["class"],single["class"])
            self.assertEqual(many["accepted"],single["accepted"])
            self.assertAlmostEqual(many["confidence"],single["confidence"],places=5)

if __name__=="__main__":
    unittest.main()
