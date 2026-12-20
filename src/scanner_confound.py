"""How much of the benchmark result rests on NFLD_Dataset_2's two scanners?

Old scanner = the NFLD2 images kept in metadata_onesource.csv (smaller than 550 px), modern = the rest.
Writes results/scanner_confound.json: images per grade and scanner, and the benchmark model's
patient-level accuracy on each scanner's patients (CV out-of-fold and external test).
Usage: python src/scanner_confound.py
"""
import json

import pandas as pd

allm = pd.read_csv("data/combined/metadata.csv")
old = set(pd.read_csv("data/combined/metadata_onesource.csv").image_file)
n2 = allm[allm.dataset == "nfld2"].assign(scanner=lambda d: d.image_file.isin(old).map({True: "old", False: "modern"}))
res = {"images": {s: n2[n2.scanner == s].us_grade.value_counts().sort_index().to_dict() for s in ("old", "modern")}}
pid_scanner = n2.groupby("patient_id").scanner.first()
assert n2.groupby("patient_id").scanner.nunique().max() == 1, "a patient spans both scanners"
for split in ("cv", "final"):
    p = pd.read_csv(f"results/combined_resnet50/{split}/predictions.csv").groupby("patient_id").mean(numeric_only=True)
    p = p[p.index.isin(pid_scanner.index)]
    p["pred"], p["scanner"] = p[[f"p{k}" for k in range(4)]].values.argmax(1), pid_scanner[p.index]
    res[split] = {s: {"patients": int((g := p[p.scanner == s]).shape[0]),
                      "accuracy": round(float((g.pred == g.label).mean()), 3),
                      "predicted_moderate": int((g.pred == 2).sum())} for s in ("old", "modern")}
json.dump(res, open("results/scanner_confound.json", "w"), indent=1, default=int)
print(json.dumps(res, indent=1, default=int))
