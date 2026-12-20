"""Confound checks for a probe_features.py run: does the number of images per folder predict the grade,
and does the probe still work with one image per folder (so averaging cannot be what helps)?

Usage: python src/probe_checks.py CONFIG OUT_DIR   (OUT_DIR = the probe_features.py OUT_DIR; embeddings cached there)
Writes OUT_DIR/checks.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

import dataset as D
import probe_features as P


def main(cfg_path, out_dir):
    cfg, out = yaml.safe_load(open(cfg_path)), Path(out_dir)
    dev = P.dev_table(cfg, [])
    gcol = "group" if "group" in dev else "patient_id"
    pat = dev.groupby("patient_id").agg(label=("label", "first"), group=(gcol, "first"), files=("image_file", list))
    y, groups = pat.label.values, pat.group.values
    n_img = pat.files.map(len).values
    res = {"n_images_auc_fatty": round(roc_auc_score(y, n_img), 3),
           "mean_images": {"fatty": round(float(n_img[y == 1].mean()), 2), "normal": round(float(n_img[y == 0].mean()), 2)}}
    folds = [(np.flatnonzero(pat.index.isin(a.patient_id)), np.flatnonzero(pat.index.isin(b.patient_id)))
             for a, b in D.split_patients(dev, cfg["folds"], cfg["seed"])]
    for f in sorted(out.glob("emb_*.npz")):
        name = f.stem[4:]
        emb = P.embeddings(dev, cfg, name, out)
        X1 = np.stack([emb[fs[0]] for fs in pat.files])  # first image of each folder only
        res[f"first_image_only_auc_{name}"] = round(roc_auc_score(y, P.probe(X1, y, groups, folds, cfg["seed"])), 3)
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:])
