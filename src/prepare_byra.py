"""Byra et al. 2018 public dataset (.mat) -> <out>/img/<patient>/<frame>.png + <out>/metadata.csv.

    .venv/Scripts/python.exe src/prepare_byra.py data/byra/raw/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat data/byra
    .venv/Scripts/python.exe src/clean_images.py data/byra      # sector crop -> data/byra/clean

Source: zenodo.org/record/1009146 (CC BY 4.0), 55 patients x 10 frames, GE Vivid E9 (bariatric surgery patients).
Reference standard is liver biopsy (% hepatocytes with fat); grades use the usual histology cut-offs
S0 <5%, S1 5-33%, S2 34-66%, S3 >66%, so us_grade here is a biopsy grade, not a radiologist's ultrasound grade.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image


def grade(fat):
    return 0 if fat < 5 else 1 if fat <= 33 else 2 if fat <= 66 else 3


def main(mat, out):
    out = Path(out)
    data = sio.loadmat(mat)["data"][0]
    rows = []
    for r in data:
        pid, fat = f"B{int(r['id'].squeeze()):03d}", float(r["fat"].squeeze())
        (out / "img" / pid).mkdir(parents=True, exist_ok=True)
        for j, im in enumerate(r["images"], 1):
            f = f"img/{pid}/{j}.png"
            Image.fromarray(np.asarray(im, np.uint8)).save(out / f)
            rows.append({"patient_id": pid, "view": j, "image_file": f, "us_grade": grade(fat),
                         "reference_standard": "biopsy", "fat_percent": fat, "byra_class": int(r["class"].squeeze()),
                         "scanner": "GE Vivid E9 (Byra 2018)", "source": f"byra_{pid}_{j}", "side": "full"})
    with (out / "metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(data)} patients, {len(rows)} images -> {out}; grades {np.bincount([grade(float(r['fat'].squeeze())) for r in data])}")


if __name__ == "__main__":
    assert [grade(x) for x in (0, 4.9, 5, 33, 34, 66, 67)] == [0, 0, 1, 1, 2, 2, 3]
    main(*sys.argv[1:3])
