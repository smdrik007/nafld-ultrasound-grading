"""Grade raw liver ultrasound images end to end, no manual step:
coloured-mark removal (prepare_images.unmark) + overlay removal + sector crop (clean_images.clean), as in training -> CNN -> grade, probabilities, steatosis score, Grad-CAM.

    .venv/Scripts/python.exe src/predict.py configs/combined.yaml scan1.jpg scan2.png ...

Needs results/<name>/final/model.pt (train.py --final). Writes results/<name>/predict/<stem>_cam.png and
predictions.csv. Steatosis score = expected grade sum_k k*p_k, a continuous 0-3 value next to the class.
shortcut: one scan per image file; dual-view screenshots must be split first (prepare_images.py does that).
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import dataset as D
import models as M
from clean_images import clean
from prepare_images import unmark
from gradcam import target_layer


def load(cfg):
    model = M.build(cfg["model"], False, len(D.CLASSES), cfg["drop"])
    model.load_state_dict(torch.load(Path("results") / cfg["name"] / "final" / "model.pt", map_location="cpu", weights_only=True))
    return model.eval()


def predict(model, cam, path, size, gain_norm=False, common_res=0):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # same order as training data: coloured calipers inpainted on the grey image, then white overlays + crop
    scan, _ = clean(unmark(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), rgb))
    rgb = Image.fromarray(scan).convert("RGB")
    x = D.transforms(False, size, gain_norm, False, common_res)(rgb)[None]
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].numpy()
    heat = cam(x, targets=None)[0]
    vis = show_cam_on_image((np.asarray(rgb.resize((size, size))) / 255).astype(np.float32), heat, use_rgb=True)
    return p, vis


def main(cfg_path, *images):
    cfg = yaml.safe_load(open(cfg_path))
    model = load(cfg)
    out = Path("results") / cfg["name"] / "predict"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with GradCAM(model=model, target_layers=[target_layer(model)]) as cam:
        for f in map(Path, images):
            p, vis = predict(model, cam, f, cfg["size"], cfg.get("gain_norm", False), cfg.get("common_res", 0))
            g = int(p.argmax())
            Image.fromarray(vis).save(out / f"{f.parent.name}_{f.stem}_cam.png")  # folder = patient id, stems repeat
            rows.append({"image": str(f), "grade": g, "class": D.CLASSES[g],
                         "steatosis_score": round(float((p * np.arange(len(p))).sum()), 2),
                         "fatty_probability": round(float(p[1:].sum()), 3),
                         **{f"p_{c}": round(float(v), 3) for c, v in zip(D.CLASSES, p)}})
            print(f"{f.name}: {D.CLASSES[g]} (grade {g}), score {rows[-1]['steatosis_score']}, "
                  f"P(fatty) {rows[-1]['fatty_probability']}")
    with (out / "predictions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
