"""Does a model grade the liver, or the machine? Run on ungraded scans (no labels needed).

Usage: python src/shortcut_check.py CONFIG MODEL_PT OUT_JSON IMG_DIR [IMG_DIR ...]
For each patient: steatosis score = expected grade (sum k * p_k), averaged over the patient's scans.
1. Nuisance changes: gain down (x0.6), gain up (x1.4), half resolution. None of these changes the
   fat, so the score should barely move. Reports mean |score change| and how often the grade flips.
2. Brightness following: Spearman correlation of score with the scan's median grey level, per group.
   A model that reads gain gives a strong correlation; one that reads the liver should not.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from scipy.stats import spearmanr

import dataset as D
import models as M
from suggest_grades import scan_of

PERTURB = {
    "gain_down": lambda g: (g.astype(np.float32) * 0.6).astype(np.uint8),
    "gain_up": lambda g: np.clip(g.astype(np.float32) * 1.4, 0, 255).astype(np.uint8),
    "half_res": lambda g: np.asarray(Image.fromarray(g).resize((g.shape[1] // 2, g.shape[0] // 2), Image.BILINEAR)
                                     .resize((g.shape[1], g.shape[0]), Image.BILINEAR)),
}


def score(model, tf, scans):
    x = torch.stack([tf(Image.fromarray(s).convert("RGB")) for s in scans])
    with torch.no_grad():
        p = torch.softmax(model(x), 1).mean(0).numpy()
    return float(p @ np.arange(len(p))), int(p.argmax())


def main(cfg_path, model_pt, out_json, *img_dirs):
    cfg = yaml.safe_load(open(cfg_path))
    model = M.build(cfg["model"], False, len(D.CLASSES), cfg["drop"])
    model.load_state_dict(torch.load(model_pt, map_location="cpu", weights_only=True))
    model.eval()
    tf = D.transforms(False, cfg["size"], cfg.get("gain_norm", False), False, cfg.get("common_res", 0))
    rows = []
    for pdir in sorted(p for d in img_dirs for p in Path(d).iterdir() if p.is_dir()):
        files = sorted(pdir.glob("*.png"))
        if not files:
            continue
        scans = [s if s.ndim == 2 else s[..., 0] for s in (scan_of(f) for f in files)]
        r = {"patient_id": pdir.name, "group": pdir.name[0],
             "brightness": float(np.median(np.concatenate([s[s > 8] for s in scans])))}
        r["score"], r["grade"] = score(model, tf, scans)
        for k, f in PERTURB.items():
            r[k + "_score"], r[k + "_grade"] = score(model, tf, [f(s) for s in scans])
        rows.append(r)
    assert rows, "no patient folders found"
    res = {"model": model_pt, "n_patients": len(rows),
           "grade_counts": {D.CLASSES[k]: sum(r["grade"] == k for r in rows) for k in range(len(D.CLASSES))}}
    for k in PERTURB:
        res[k] = {"mean_abs_score_change": round(float(np.mean([abs(r[k + "_score"] - r["score"]) for r in rows])), 3),
                  "grade_flip_rate": round(float(np.mean([r[k + "_grade"] != r["grade"] for r in rows])), 3)}
    for g in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == g]
        rho = spearmanr([r["brightness"] for r in sub], [r["score"] for r in sub])[0]
        res[f"brightness_vs_score_rho_{g}"] = round(float(rho), 3)
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
