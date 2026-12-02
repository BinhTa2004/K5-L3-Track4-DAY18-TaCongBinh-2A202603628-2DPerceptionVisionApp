# ShapeSort — data card

- 3,840 synthetic grayscale PNG images, 64 × 64, one geometric shape per image.
- Four balanced classes: circle, square, triangle, star; 960 images per class.
- 40 independent rendering sessions, each containing 24 examples of every class.
- Source split fixed before rendering: s00–s27 train (2,688); s28–s33 validation (576); s34–s39 test (576).
- A session shares background intensity, foreground intensity, noise strength and blur. Position, size, rotation and filled/outline appearance vary per image. Classes are balanced inside each session to avoid a class/source shortcut.
- Seed: 20261202; implementation: src/generate_data.py; exact parameters and SHA256 for every PNG: manifest.csv; generator hash and source plan: provenance.json.
- Labels are the geometric primitive drawn by the renderer, not predictions from another model. src.audit_data checks label mapping, pixel hashes, duplicate images, source isolation and PNG validity.
- Visual test-label audit: all 576 images inspected by the coding assistant across 12 contact sheets under docs/data-audit/. No label/shape mismatch found; no images removed. This is AI-assisted review, not a claim of independent human annotation. Review record: docs/data-audit/visual-review.json.
- Origin: all images and labels are generated specifically for this project. No downloaded dataset, third-party photograph, face, plate, font asset or pretrained model is used.
- Licensing: no third-party image license applies. No separate public data license is assigned in this submission; the generator and images are included for educational reproduction and assessment.
- Limitations: all splits use the same renderer family. Source isolation prevents shared sessions, but does not prove performance on real camera images, arbitrary handwriting, colored backgrounds, multiple objects or unknown classes.
- Keep test fixed. Use validation alone to select models, epochs and thresholds. New data or improved models require a new independent final evaluation protocol.

Reproduce in a NEW directory, without replacing the submitted dataset:

    python -m src.generate_data --output runs/reproduced-dataset
    python -m src.audit_data --dataset runs/reproduced-dataset --output runs/reproduced-audit
