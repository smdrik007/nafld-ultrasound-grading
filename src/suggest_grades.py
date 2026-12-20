"""Model-suggested grades for ungraded patients, for a radiologist to confirm or correct.

Usage: python src/suggest_grades.py configs/combined.yaml OUT_DIR IMG_DIR [IMG_DIR ...]
Each IMG_DIR holds one folder per patient (<pid>/<image>.png). Images are cleaned exactly as in
predict.py. Probabilities are averaged per patient, as in evaluate.py.
Writes OUT_DIR/suggested_grades.csv (radiologist_grade left empty) and
OUT_DIR/review/<suggested grade>/<pid>.jpg: the patient's cleaned scans side by side, no heatmap,
so the reviewer judges the image rather than the model's attention.
These are NOT ground truth until the radiologist_grade column is filled.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

import dataset as D
from clean_images import clean
from predict import load
from prepare_images import unmark


def scan_of(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return clean(unmark(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb))[0]


def main(cfg_path, out_dir, *img_dirs):
    cfg = yaml.safe_load(open(cfg_path))
    model = load(cfg)
    out = Path(out_dir)
    tf = D.transforms(False, cfg["size"], cfg.get("gain_norm", False), False, cfg.get("common_res", 0))
    rows = []
    for pdir in sorted(p for d in img_dirs for p in Path(d).iterdir() if p.is_dir()):
        files = sorted(pdir.glob("*.png"))
        if not files:
            continue
        scans = [scan_of(f) for f in files]
        x = torch.stack([tf(Image.fromarray(s).convert("RGB")) for s in scans])
        with torch.no_grad():
            p = torch.softmax(model(x), 1).mean(0).numpy()
        g = int(p.argmax())
        rows.append({"patient_id": pdir.name, "n_images": len(files), "suggested_grade": g,
                     "suggested_class": D.CLASSES[g], "confidence": round(float(p[g]), 3),
                     **{f"p_{c}": round(float(v), 3) for c, v in zip(D.CLASSES, p)},
                     "radiologist_grade": "", "comment": ""})
        sheet = np.hstack([cv2.resize(s, (int(s.shape[1] * 360 / s.shape[0]), 360)) for s in scans])
        (out / "review" / str(g)).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "review" / str(g) / f"{pdir.name}.jpg"), sheet)
        print(pdir.name, D.CLASSES[g], rows[-1]["confidence"], flush=True)
    assert rows, "no patient folders found"
    with (out / "suggested_grades.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} patients -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
