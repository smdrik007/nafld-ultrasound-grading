"""No-learning check: do simple whiteness measures of the scan follow the radiologist grades?
Usage: brightness_baseline.py CONFIG OUT_CSV. Uses the config's dev patients only (external split untouched)."""
import sys
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import dataset as D


def features(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    fan = cv2.erode((cv2.medianBlur(img.astype(np.uint8), 5) > 3).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    v = img[fan]
    rows = np.where(fan.any(1))[0]
    third = (rows.max() - rows.min()) // 3
    near = img[rows.min():rows.min() + third][fan[rows.min():rows.min() + third]]
    far = img[rows.max() - third:rows.max()][fan[rows.max() - third:rows.max()]]
    return {"mean": v.mean(), "median": np.median(v), "p90": np.percentile(v, 90),
            "near_far_ratio": near.mean() / max(far.mean(), 1),  # fat attenuates the beam: far field darker
            "dark_frac": (v < 25).mean(),                        # anechoic structures (gallbladder, vessels) still visible
            "contrast": np.percentile(v, 95) - np.percentile(v, 5), **depth_and_vessels(path)}


def depth_and_vessels(path):
    """Gain-free measures in the middle of the sector (mostly liver; no segmentation available)."""
    g = np.asarray(D.flatten_gain(Image.open(path)).convert("L"), np.float32)
    ys, xs = np.where(g > 0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    H, W = y1 - y0, x1 - x0
    col = g[y0 + int(.10 * H):y0 + int(.75 * H), x0 + int(.4 * W):x0 + int(.6 * W)]
    prof = np.log(np.maximum(col.mean(1), 1))
    box = g[y0 + int(.15 * H):y0 + int(.75 * H), x0 + int(.25 * W):x0 + int(.75 * W)]
    box = box[box > 0]
    med = np.median(box)
    return {"att_slope": np.polyfit(np.linspace(0, 1, len(prof)), prof, 1)[0],  # fat: faster fading with depth
            "vessel_frac": (box < 0.4 * med).mean(),                            # fat: vessels/gallbladder harder to see
            "vessel_contrast": med / max(np.percentile(box, 3), 1),
            "texture": box.std() / max(box.mean(), 1)}


def main(cfg_path, out_csv):
    cfg = yaml.safe_load(open(cfg_path))
    df = D.load_table(cfg["csv"])
    dev, _ = D.external_split(df, cfg["external_frac"], cfg["seed"])
    dev = dev[~dev.group.isin(cfg.get("drop_groups", []))]
    f = pd.DataFrame([features(f"{cfg['img_root']}/{p}") for p in dev.image_file], index=dev.index)
    pat = pd.concat([dev[["patient_id", "label", "source"]], f], axis=1).groupby("patient_id").agg(
        {"label": "first", "source": "first", **{c: "mean" for c in f}})
    pat.to_csv(out_csv)
    rows = []
    for src, g in [("all", pat)] + list(pat.groupby("source")):
        for c in f:
            rho = spearmanr(g[c], g.label).correlation
            auc = roc_auc_score(g.label > 0, g[c]) if (g.label > 0).nunique() == 2 else np.nan
            rows.append({"source": src, "n": len(g), "feature": c, "spearman": round(rho, 3), "auc_fatty": round(auc, 3)})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
