"""Do liver-vs-vessel/gallbladder measures inside marked regions follow the grades? No learning.

Usage: python src/region_features.py CONFIG REGIONS_CSV OUT_CSV
Dev patients of CONFIG only (its drop_groups / drop_images applied); external split untouched.
"""
import sys

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import dataset as D


def image_features(path, boxes):
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    flat = np.asarray(D.flatten_gain(Image.open(path)).convert("L"), np.float32)  # same gain removal as training
    crop = lambda im, b: im[b.y0:b.y1, b.x0:b.x1]
    liver = boxes[boxes.region == "liver"]
    if liver.empty:
        return None
    lv = liver.iloc[0]
    f = {"liver_raw": crop(raw, lv).mean(), "liver_flat": crop(flat, lv).mean(),
         "liver_texture": crop(raw, lv).std() / max(crop(raw, lv).mean(), 1)}
    ves = boxes[boxes.region == "vessel"]
    f["n_vessels"] = len(ves)
    if len(ves):
        dark = np.mean([np.percentile(crop(raw, b), 10) for b in ves.itertuples()])  # lumen, not the box's wall pixels
        f["liver_vessel_ratio"] = f["liver_raw"] / max(dark, 1)
        f["vessel_wall_contrast"] = np.mean([np.percentile(crop(raw, b), 90) - np.percentile(crop(raw, b), 10) for b in ves.itertuples()]) / max(f["liver_raw"], 1)
    gb = boxes[boxes.region == "gallbladder"]
    if len(gb):
        f["liver_gb_ratio"] = f["liver_raw"] / max(np.percentile(crop(raw, gb.iloc[0]), 10), 1)
    return f


def main(cfg_path, regions_csv, out_csv):
    cfg = yaml.safe_load(open(cfg_path))
    dev, _ = D.external_split(D.load_table(cfg["csv"]), cfg["external_frac"], cfg["seed"])
    dev = dev[~dev.group.isin(cfg.get("drop_groups", [])) & ~dev.image_file.isin(cfg.get("drop_images", []))]
    reg = pd.read_csv(regions_csv)
    rows = []
    for r in dev.itertuples():
        f = image_features(f"{cfg['img_root']}/{r.image_file}", reg[reg.image_file == r.image_file])
        if f:
            rows.append({"patient_id": r.patient_id, "label": r.label, "source": r.source, **f})
    img = pd.DataFrame(rows)
    feats = [c for c in img if c not in ("patient_id", "label", "source")]
    pat = img.groupby("patient_id").agg({"label": "first", "source": "first", **{c: "mean" for c in feats}})
    pat.to_csv(out_csv)
    out = []
    for src, g in [("all", pat)] + list(pat.groupby("source")):
        for c in feats:
            h = g[[c, "label"]].dropna()
            if len(h) < 10 or h.label.nunique() < 2:
                continue
            out.append({"source": src, "feature": c, "n": len(h), "spearman": round(spearmanr(h[c], h.label).correlation, 3),
                        "auc_fatty": round(roc_auc_score(h.label > 0, h[c]), 3)})
    print(f"{len(img)} images, {len(pat)} patients")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
