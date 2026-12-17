"""Does near-duplicate leakage inflate the external result? NFLD_Dataset_2 has no patient ids, so frames were grouped
by thumbnail similarity (prepare_nfld2.py); that can miss two frames of one exam. For every external NFLD2 image this
finds the closest development image (same 32x32 metric, any grade), then re-scores the external cohort without the
patients that have a development neighbour closer than each threshold. Stable accuracy = no inflation.

    .venv/Scripts/python.exe src/leakage_check.py configs/combined.yaml data/nfld2/raw
-> results/<name>/final/leakage_check.json (needs final/predictions.csv)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

THRESHOLDS = [7, 8, 10, 12]


def thumb(path):
    return cv2.resize(cv2.imread(str(path), 0), (32, 32), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)


def scores(g):
    pred, y = g[["p0", "p1", "p2", "p3"]].values.argmax(1), g.label.values
    return {"patients": len(g), "accuracy": float((pred == y).mean()), "binary_accuracy": float(((pred > 0) == (y > 0)).mean())}


def main(cfg_path, raw):
    cfg = yaml.safe_load(open(cfg_path))
    res = Path("results") / cfg["name"]
    m = pd.read_csv(cfg["csv"])
    m = m[m.dataset == "nfld2"].copy()
    m["split"] = m.patient_id.map(pd.read_csv(res / "splits.csv").set_index("patient_id").split)
    # source = nfld2_<class folder>_<file name>
    t = np.stack([thumb(Path(raw) / c / "image" / n) for c, n in (s.split("_", 2)[1:] for s in m.source)])
    dev, ext = t[(m.split == "dev").values], (m.split == "external").values
    near = pd.Series([np.abs(dev - v).mean(1).min() for v in t[ext]], index=m.patient_id[ext]).groupby(level=0).min()

    p = pd.read_csv(res / "final" / "predictions.csv")
    g = p.groupby("patient_id").agg({"p0": "mean", "p1": "mean", "p2": "mean", "p3": "mean", "label": "first"})
    out = {"all_external": scores(g),
           "without_near_patients": {str(th): {"removed": int((near < th).sum()), **scores(g[~g.index.isin(near[near < th].index)])}
                                     for th in THRESHOLDS}}
    assert out["without_near_patients"][str(THRESHOLDS[-1])]["patients"] < len(g)  # the check actually removed someone
    (res / "final" / "leakage_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
