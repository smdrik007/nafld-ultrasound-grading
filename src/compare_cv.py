"""Pool out-of-fold predictions of several CV runs that share the same folds.

Usage: python src/compare_cv.py OUT_JSON RUN [RUN ...]
Writes, for each run, for the mean of all runs (ensemble) and for the Byra patients alone:
patient-level 4-class accuracy, quadratic kappa, Normal-vs-steatosis accuracy, sensitivity, specificity, AUC.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

P = [f"p{k}" for k in range(4)]


def scores(y, prob):
    pred, yb = prob.argmax(1), y > 0
    pb = pred > 0
    return {"patients": int(len(y)), "accuracy": round(float((pred == y).mean()), 3),
            "kappa_quadratic": round(float(cohen_kappa_score(y, pred, weights="quadratic")), 3),
            "binary_accuracy": round(float((pb == yb).mean()), 3),
            "sensitivity": round(float(pb[yb].mean()), 3), "specificity": round(float((~pb[~yb]).mean()), 3),
            "auc": round(float(roc_auc_score(yb, 1 - prob[:, 0])), 3)}


def main(out, *runs):
    pts = {r: pd.read_csv(f"results/{r}/cv/predictions.csv").groupby("patient_id").mean(numeric_only=True).sort_index()
           for r in runs}
    idx = pts[runs[0]].index
    assert all((p.index.equals(idx)) for p in pts.values()), "runs do not share the same CV patients"
    y = pts[runs[0]].label.astype(int).values
    probs = {r: p[P].values for r, p in pts.items()}
    probs["ensemble_mean"] = np.mean(list(probs.values()), 0)
    byra = idx.str.startswith("B")
    res = {r: {"all": scores(y, pr), "byra": scores(y[byra], pr[byra])} for r, pr in probs.items()}
    json.dump(res, open(out, "w"), indent=1)
    for r, v in res.items():
        print(f"{r:32s} all {v['all']}\n{'':32s} byra {v['byra']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
