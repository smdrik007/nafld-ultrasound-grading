"""Frozen foundation-model features + a linear classifier: do the labels follow any image signal?

Usage: python src/probe_features.py CONFIG BACKBONE OUT_DIR [--skip-source NAME ...] [--fold-seeds N]
       python src/probe_features.py --selftest
BACKBONE: dinov3 (timm vit_base_patch16_dinov3.lvd1689m) or biomedclip (open_clip).
Only the config's dev patients are read (split_from or external_split, then drop_groups / drop_images);
the external split is never touched. Images get the training pipeline's deterministic preprocessing
(flatten_gain, common_res), then the backbone's own resize and normalisation.
Patient embedding = mean over its images. L2 logistic regression; C picked by inner grouped CV inside each
training fold; outer folds = the training script's patient folds. Reports Normal-vs-fatty AUC with a
bootstrap 95% CI, overall and within each source.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dataset as D

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def backbone(name):
    """-> (preprocess: PIL -> tensor, embed: batch -> (B, d) tensor)"""
    if name == "dinov3":
        import timm
        m = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0).eval().to(DEV)
        tf = timm.data.create_transform(**timm.data.resolve_model_data_config(m), is_training=False)

        def embed(x):
            t = m.forward_features(x)
            return torch.cat([t[:, 0], t[:, m.num_prefix_tokens:].mean(1)], 1)  # CLS + mean patch token
        return tf, embed
    if name == "biomedclip":
        import open_clip
        m, tf = open_clip.create_model_from_pretrained("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        return tf, m.eval().to(DEV).encode_image
    raise ValueError(f"unknown backbone {name}")


def prep(img, cfg):
    img = img.convert("RGB")
    if cfg.get("gain_norm"):
        img = D.flatten_gain(img)
    if cfg.get("common_res"):
        img = img.resize((cfg["common_res"], cfg["common_res"]), Image.BILINEAR)
    return img


def dev_table(cfg, skip_sources):
    df = D.load_table(cfg["csv"])
    if cfg.get("split_from"):
        sp = pd.read_csv(cfg["split_from"])
        dev = df[df.patient_id.isin(sp[sp.split == "dev"].patient_id)]
    else:
        dev, _ = D.external_split(df, cfg["external_frac"], cfg["seed"])
    if cfg.get("drop_groups"):
        dev = dev[~dev.group.isin(cfg["drop_groups"])]
    dev = dev[~dev.image_file.isin(cfg.get("drop_images", []))]
    src = dev["dataset"] if "dataset" in dev else dev["source"]
    dev = dev.assign(src=src, label=(dev.label > 0).astype(int))  # Normal vs fatty, after the split as in train.py
    return dev[~dev.src.isin(skip_sources)].reset_index(drop=True)


def embeddings(dev, cfg, name, out):
    files = list(dict.fromkeys(dev.image_file))
    cache = out / f"emb_{name}.npz"
    key = f"{cfg['img_root']}|{cfg.get('gain_norm', False)}|{cfg.get('common_res', 0)}"  # preprocessing the embeddings depend on
    if cache.exists():
        z = np.load(cache)
        if list(z["files"]) == files and "key" in z and str(z["key"]) == key:
            return dict(zip(files, z["emb"]))
    tf, embed = backbone(name)
    chunks = []
    with torch.no_grad(), torch.autocast("cuda", enabled=DEV == "cuda"):
        for i in range(0, len(files), 32):
            x = torch.stack([tf(prep(Image.open(f"{cfg['img_root']}/{f}"), cfg)) for f in files[i:i + 32]]).to(DEV)
            chunks.append(embed(x).float().cpu().numpy())
    emb = np.concatenate(chunks)
    np.savez(cache, files=np.array(files), emb=emb, key=key)
    return dict(zip(files, emb))


def fit(X, y, C):
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / C, max_iter=5000, class_weight="balanced")).fit(X, y)


def probe(X, y, groups, folds, seed=0):
    """Out-of-fold P(fatty) per row; C chosen inside each training fold only."""
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X[tr], y[tr], groups[tr]))
        score = {C: np.mean([roc_auc_score(y[tr][b], fit(X[tr][a], y[tr][a], C).predict_proba(X[tr][b])[:, 1])
                             for a, b in inner]) for C in CS}
        oof[te] = fit(X[tr], y[tr], max(score, key=score.get)).predict_proba(X[te])[:, 1]
    return oof


def auc_ci(y, p, n=2000, seed=0):
    r, a = np.random.default_rng(seed), []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return [round(float(v), 3) for v in np.percentile(a, [2.5, 97.5])]


def main(cfg_path, name, out_dir, skip_sources, fold_seeds=1):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = dev_table(cfg, skip_sources)
    emb = embeddings(dev, cfg, name, out)
    gcol = "group" if "group" in dev else "patient_id"
    pat = dev.groupby("patient_id").agg(label=("label", "first"), src=("src", "first"), group=(gcol, "first"),
                                        files=("image_file", list))
    X = np.stack([np.mean([emb[f] for f in fs], 0) for fs in pat.files])
    y, groups = pat.label.values, pat.group.values
    folds = [(np.flatnonzero(pat.index.isin(a.patient_id)), np.flatnonzero(pat.index.isin(b.patient_id)))
             for a, b in D.split_patients(dev, cfg["folds"], cfg["seed"])]
    p = probe(X, y, groups, folds, cfg["seed"])
    res = {"backbone": name, "config": cfg_path, "n_patients": len(y), "n_fatty": int(y.sum()), "n_images": len(dev),
           "dim": X.shape[1], "auc": round(roc_auc_score(y, p), 3), "auc_ci95": auc_ci(y, p),
           "balanced_acc": round(balanced_accuracy_score(y, p > 0.5), 3), "per_source": {}}
    if fold_seeds > 1:  # one fold split can be lucky; repeat with other patient splits (same embeddings)
        a = [roc_auc_score(y, probe(X, y, groups, [(np.flatnonzero(pat.index.isin(tr.patient_id)), np.flatnonzero(pat.index.isin(te.patient_id)))
                                                    for tr, te in D.split_patients(dev, cfg["folds"], k)], k)) for k in range(fold_seeds)]
        res["auc_fold_seeds"] = {"values": [round(v, 3) for v in a], "mean": round(float(np.mean(a)), 3), "sd": round(float(np.std(a)), 3)}
    for s, g in pat.assign(p=p).groupby("src"):
        if len(g) >= 10 and g.label.nunique() == 2:
            res["per_source"][s] = {"n": len(g), "n_fatty": int(g.label.sum()), "auc": round(roc_auc_score(g.label, g.p), 3)}
    pat.assign(p_fatty=p).drop(columns="files").to_csv(out / f"oof_{name}.csv")
    (out / f"metrics_{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def _selftest():
    r = np.random.default_rng(0)
    n = 120
    y = r.integers(0, 2, n)
    X = r.normal(size=(n, 50))
    X[:, 0] += 3 * y  # ideal AUC ~0.98
    groups = np.arange(n)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups))
    assert roc_auc_score(y, probe(X, y, groups, folds)) > 0.9
    yp = r.permutation(y)
    assert roc_auc_score(yp, probe(X, yp, groups, folds)) < 0.7
    lo, hi = auc_ci(y, X[:, 0])
    assert lo < roc_auc_score(y, X[:, 0]) < hi
    print("probe self-check ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        _selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("config")
        ap.add_argument("backbone", choices=["dinov3", "biomedclip"])
        ap.add_argument("out_dir")
        ap.add_argument("--skip-source", nargs="*", default=[])
        ap.add_argument("--fold-seeds", type=int, default=1, help="also report AUC mean/sd over this many fold splits")
        a = ap.parse_args()
        main(a.config, a.backbone, a.out_dir, a.skip_source, a.fold_seeds)
