"""Second opinion for model-suggested grades: match each own image to the labelled online images.

Usage: python src/match_online.py configs/combined.yaml OUT_DIR IMG_DIR [IMG_DIR ...]
Features come from an ImageNet ResNet-50 (not the trained grading model, so the match is independent
of it). Each own image gets the grade vote of its k most similar online images (cosine similarity),
votes are averaged per patient. The same matching is first scored on the online set itself
(neighbours from other patients only), so we know how far a match can be trusted.
Reads OUT_DIR/suggested_grades.csv, writes OUT_DIR/online_match.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from PIL import Image
from sklearn.metrics import cohen_kappa_score

import dataset as D
from suggest_grades import scan_of

K = 15


def embed(net, imgs, tf, dev):
    out = []
    for i in range(0, len(imgs), 64):
        x = torch.stack([tf(im.convert("RGB")) for im in imgs[i:i + 64]]).to(dev)
        with torch.no_grad():
            out.append(torch.nn.functional.normalize(net(x), dim=1).cpu())
    return torch.cat(out).numpy()


def votes(sim, labels, k=K):
    idx = np.argsort(-sim, axis=1)[:, :k]
    return np.stack([(labels[idx] == g).mean(1) for g in range(4)], 1)


def main(cfg_path, out_dir, *img_dirs):
    cfg = yaml.safe_load(open(cfg_path))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = timm.create_model("resnet50", pretrained=True, num_classes=0).eval().to(dev)
    tf = D.transforms(False, cfg["size"], cfg.get("gain_norm", False))
    root = Path(cfg["csv"]).parent

    ref = pd.read_csv(cfg["csv"])
    ref = ref[ref.dataset.isin(["nfld2", "byra"])].reset_index(drop=True)  # online, labelled
    R = embed(net, [Image.open(root / f) for f in ref.image_file], tf, dev)
    y, pid = ref.us_grade.to_numpy(), ref.patient_id.to_numpy()

    # self-check on the online set: never let a patient match its own images
    sim = R @ R.T
    sim[pid[:, None] == pid[None, :]] = -2
    v = pd.DataFrame(votes(sim, y)).groupby(pid).mean()
    truth = ref.groupby("patient_id").us_grade.first().loc[v.index]
    pred = v.to_numpy().argmax(1)
    print(f"online self-check: {len(v)} patients, accuracy {(pred == truth).mean():.3f}, "
          f"kappa(qw) {cohen_kappa_score(truth, pred, weights='quadratic'):.3f}")
    assert len(v) == ref.patient_id.nunique()

    rows = []
    for pdir in sorted(p for d in img_dirs for p in Path(d).iterdir() if p.is_dir()):
        files = sorted(pdir.glob("*.png"))
        if not files:
            continue
        E = embed(net, [Image.fromarray(scan_of(f)) for f in files], tf, dev)
        pv = votes(E @ R.T, y).mean(0)
        rows.append({"patient_id": pdir.name, "matched_grade": int(pv.argmax()),
                     "match_share": round(float(pv.max()), 3),
                     **{f"match_{c}": round(float(x), 3) for c, x in zip(D.CLASSES, pv)}})
    m = pd.DataFrame(rows)
    s = pd.read_csv(Path(out_dir) / "suggested_grades.csv").merge(m, on="patient_id")
    s.to_csv(Path(out_dir) / "online_match.csv", index=False)
    agree = (s.suggested_grade == s.matched_grade)
    print(f"own patients: {len(s)}, model vs online match agree {agree.sum()} ({agree.mean():.2f}), "
          f"kappa(qw) {cohen_kappa_score(s.suggested_grade, s.matched_grade, weights='quadratic'):.3f}")
    print(pd.crosstab(s.suggested_grade, s.matched_grade, rownames=["model"], colnames=["online match"]))
    print(pd.crosstab(s.patient_id.str[0], s.matched_grade, rownames=["group"], colnames=["online match"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
