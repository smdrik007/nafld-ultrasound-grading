"""python src/train.py configs/smoke.yaml          -> 5-fold patient-level CV on the development set
python src/train.py configs/smoke.yaml --final    -> train on all dev patients, evaluate once on the external set

Fixed epochs, no checkpoint picking on validation data, so CV numbers are not selection-biased."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
import dataset as D, evaluate as E, models as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def loader(df, cfg, train):
    return DataLoader(D.USDataset(df, cfg["img_root"], train, cfg["size"], cfg.get("gain_norm", False), cfg.get("scanner_aug", False), cfg.get("common_res", 0), cfg.get("robust_aug", False)), batch_size=cfg["batch_size"],
                      shuffle=train, drop_last=train and len(df) > cfg["batch_size"],
                      num_workers=cfg.get("workers", 4), pin_memory=DEV == "cuda")  # image decode + augmentation on CPU would starve the GPU


@torch.no_grad()
def predict(model, df, cfg):
    model.eval()
    return torch.cat([torch.softmax(model(x.to(DEV)), 1).cpu() for x, _ in loader(df, cfg, False)]).numpy()


def train_one(tr, cfg):
    if cfg.get("extra_train_csv"):  # extra images used for training only, never validated or tested on
        tr = pd.concat([tr, D.load_table(cfg["extra_train_csv"])], ignore_index=True)
    torch.manual_seed(cfg["seed"])
    model = M.build(cfg["model"], cfg["pretrained"], len(D.CLASSES), cfg["drop"]).to(DEV)
    if cfg.get("init"):  # start from an earlier run's weights (e.g. the online-trained model) instead of ImageNet
        model.load_state_dict(torch.load(cfg["init"], map_location=DEV, weights_only=True))
    counts = np.bincount(tr.label, minlength=len(D.CLASSES))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32).to(DEV))
    for phase, epochs, lr in [("head", cfg["epochs_head"], cfg["lr_head"]), ("finetune", cfg["epochs_ft"], cfg["lr_ft"])]:
        M.freeze_backbone(model) if phase == "head" else M.unfreeze_top(model, cfg["unfreeze_tensors"])
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        for _ in range(epochs):
            model.train()
            for x, y in loader(tr, cfg, True):
                opt.zero_grad()
                loss_fn(model(x.to(DEV)), y.to(DEV)).backward()
                opt.step()
    return model


def save_preds(ids, y, probs, d):
    # per-frame probabilities, so results can be broken down by source afterwards
    pd.DataFrame(probs, columns=[f"p{k}" for k in range(probs.shape[1])]).assign(patient_id=ids, label=y) \
        .to_csv(d / "predictions.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--fit", action="store_true", help="train on dev patients and save the model; the external set is not touched")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    out = Path("results") / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    df = D.load_table(cfg["csv"])
    if cfg.get("split_from"):  # reuse an earlier run's dev/external patients (this table lost images, which would move the split)
        sp = pd.read_csv(cfg["split_from"])
        dev, ext = (df[df.patient_id.isin(sp[sp.split == s].patient_id)] for s in ("dev", "external"))
    else:
        dev, ext = D.external_split(df, cfg["external_frac"], cfg["seed"])
    if cfg.get("drop_groups"):  # known-bad labels: dropped from dev only, so the external split stays the same
        dev = dev[~dev.group.isin(cfg["drop_groups"])]
    if cfg.get("drop_images"):  # non-liver images; dropped after the split for the same reason
        dev = dev[~dev.image_file.isin(cfg["drop_images"])]
    if cfg.get("group_max_grade"):  # one grade per liver: the highest any of its folders got (dev only; the external set is final)
        dev = dev.assign(label=dev.groupby("group").label.transform("max"))
    if cfg.get("binary"):  # Normal vs fatty, relabelled after the external split so that split stays the same
        dev, ext = (d.assign(label=(d.label > 0).astype(int)) for d in (dev, ext))
    (out / "splits.csv").write_text("patient_id,split\n" + "".join(
        f"{p},{s}\n" for s, d in [("dev", dev), ("external", ext)] for p in d.patient_id.unique()))

    if args.fit:
        (out / "fit").mkdir(exist_ok=True)
        torch.save(train_one(dev, cfg).state_dict(), out / "fit" / "model.pt")
        print("saved", out / "fit" / "model.pt")
        return
    if args.final:
        model = train_one(dev, cfg)
        probs = predict(model, ext, cfg)
        res = E.evaluate(ext.label.values, probs, ext.patient_id.values)
        E.save(res, out / "final")
        save_preds(ext.patient_id.values, ext.label.values, probs, out / "final")
        torch.save(model.state_dict(), out / "final" / "model.pt")
    else:
        parts, fold_acc = [], []
        for tr, va in D.split_patients(dev, cfg["folds"], cfg["seed"]):
            p = predict(train_one(tr, cfg), va, cfg)
            parts.append((va.label.values, p, va.patient_id.values))
            fold_acc.append(E.evaluate(*parts[-1])["patient_level"]["accuracy"])
        res = E.evaluate(*(np.concatenate(z) for z in zip(*parts)))
        res["fold_patient_accuracy"] = {"values": fold_acc, "mean": float(np.mean(fold_acc)), "sd": float(np.std(fold_acc))}
        E.save(res, out / "cv")
        y, probs, ids = (np.concatenate(z) for z in zip(*parts))
        save_preds(ids, y, probs, out / "cv")
    print(f"patient-level accuracy: {res['patient_level']['accuracy']:.3f}  "
          f"kappa(qw): {res['patient_level']['kappa_quadratic']:.3f}  -> {out}")


if __name__ == "__main__":
    main()
