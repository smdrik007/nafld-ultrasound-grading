"""Join the graded rows of several cleaned datasets into one training table.

    .venv/Scripts/python.exe src/combine_datasets.py data/combined data/byra/clean data/nfld1/clean data/dkmg/clean

Writes <out>/metadata.csv with image_file relative to <out> (so img_root: <out> in the config), a `dataset`
column naming the source, and only rows that have a us_grade. Patient ids must not collide across sources.
"""
import os
import sys
from pathlib import Path

import pandas as pd


def main(out, *roots):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for root in map(Path, roots):
        df = pd.read_csv(root / "metadata.csv")
        df = df[pd.to_numeric(df["us_grade"], errors="coerce").notna()].copy()
        df["us_grade"] = df["us_grade"].astype(int)
        df["image_file"] = [os.path.relpath(root / f, out) for f in df["image_file"]]
        df["dataset"] = root.parent.name if root.name == "clean" else root.name
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    per = df.groupby("patient_id")["dataset"].nunique()
    assert (per == 1).all(), f"patient ids in more than one dataset: {list(per[per > 1].index)}"
    df.to_csv(out / "metadata.csv", index=False)
    print(df.groupby("dataset").agg(patients=("patient_id", "nunique"), images=("image_file", "size")).to_string())
    print("grades (patients):", df.groupby("patient_id")["us_grade"].first().value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:])
