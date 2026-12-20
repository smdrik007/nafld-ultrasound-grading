"""Liver-only crops + liver-vs-dark-structure brightness ratio, from the marked regions.

Usage: python src/build_liver_crops.py DATA_DIR REGIONS_CSV OUT_DIR
Gain is removed on the whole scan first (dataset.flatten_gain), then the liver box is cut out, so a crop
keeps its liver brightness relative to the rest of its scan. Images without a liver box are left out.
OUT_DIR/metadata.csv: the DATA_DIR columns plus dark_ratio = liver mean / mean lumen level of all marked
dark structures (vessels and gallbladder pooled, so images without a gallbladder still count).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import dataset as D


def dark_ratio(flat, liver, darks):
    if darks.empty:
        return np.nan
    lum = [np.percentile(flat[b.y0:b.y1, b.x0:b.x1], 10) for b in darks.itertuples()]  # lumen, not the bright wall
    return flat[liver.y0:liver.y1, liver.x0:liver.x1].mean() / max(np.mean(lum), 1)


def main(data_dir, regions_csv, out_dir):
    src, out = Path(data_dir), Path(out_dir)
    meta = pd.read_csv(src / "metadata.csv")
    reg = pd.read_csv(regions_csv)
    rows = []
    for r in meta.itertuples(index=False):
        b = reg[reg.image_file == r.image_file]
        liver = b[b.region == "liver"]
        if liver.empty:
            continue
        lv = liver.iloc[0]
        flat_img = D.flatten_gain(Image.open(src / r.image_file))
        flat = np.asarray(flat_img.convert("L"), np.float32)
        (out / Path(r.image_file).parent).mkdir(parents=True, exist_ok=True)
        flat_img.convert("L").crop((lv.x0, lv.y0, lv.x1, lv.y1)).save(out / r.image_file)
        rows.append({**r._asdict(), "dark_ratio": dark_ratio(flat, lv, b[b.region.isin(["vessel", "gallbladder"])])})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metadata.csv", index=False)
    print(f"{len(df)} of {len(meta)} images cropped -> {out}; dark_ratio missing on {df.dark_ratio.isna().sum()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
