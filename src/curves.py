"""Learning curves for the first CV fold (development patients only, external cohort untouched): per-epoch train and
validation loss and accuracy with the same schedule as train.train_one, to check for under- or over-fitting.

    .venv/Scripts/python.exe src/curves.py configs/combined.yaml
-> results/<name>/curves_fold1.csv and curves_fold1.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

import dataset as D
import models as M
import train as T


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path("results") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    dev, _ = D.external_split(D.load_table(cfg["csv"]), cfg["external_frac"], cfg["seed"])
    tr, va = next(iter(D.split_patients(dev, cfg["folds"], cfg["seed"])))
    torch.manual_seed(cfg["seed"])
    model = M.build(cfg["model"], cfg["pretrained"], len(D.CLASSES), cfg["drop"]).to(T.DEV)
    counts = np.bincount(tr.label, minlength=len(D.CLASSES))
    w = torch.tensor(len(tr) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w.to(T.DEV))
    nll = nn.NLLLoss(weight=w)  # same weighted loss on validation probabilities
    rows = []
    for phase, epochs, lr in [("head", cfg["epochs_head"], cfg["lr_head"]), ("finetune", cfg["epochs_ft"], cfg["lr_ft"])]:
        M.freeze_backbone(model) if phase == "head" else M.unfreeze_top(model, cfg["unfreeze_tensors"])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        for _ in range(epochs):
            model.train()
            loss, acc = [], []
            for x, y in T.loader(tr, cfg, True):
                x, y = x.to(T.DEV), y.to(T.DEV)
                opt.zero_grad()
                o = model(x)
                l = loss_fn(o, y)
                l.backward()
                opt.step()
                loss.append(l.item())
                acc.append((o.argmax(1) == y).float().mean().item())
            p = T.predict(model, va, cfg)
            rows.append({"epoch": len(rows) + 1, "phase": phase, "train_loss": np.mean(loss), "train_acc": np.mean(acc),
                         "val_loss": nll(torch.log(torch.tensor(p) + 1e-8), torch.tensor(va.label.values)).item(),
                         "val_acc": float((p.argmax(1) == va.label.values).mean())})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "curves_fold1.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for a, k in zip(ax, ["loss", "acc"]):
        a.plot(df.epoch, df[f"train_{k}"], label="training")
        a.plot(df.epoch, df[f"val_{k}"], label="validation")
        a.axvline(cfg["epochs_head"] + 0.5, color="grey", ls=":")
        a.set_xlabel("epoch"); a.set_ylabel("weighted loss" if k == "loss" else "image accuracy"); a.legend()
    fig.tight_layout(); fig.savefig(out / "curves_fold1.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1])
