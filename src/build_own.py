"""Build the training table for our own graded patients (Gazi G, dk mg M, A-series A).

Usage: python src/build_own.py GRADES_CSV OUT_DIR IMG_DIR [IMG_DIR ...]
GRADES_CSV has patient_id,us_grade[,group] (one row per patient folder; group = real patient). Each IMG_DIR holds <pid>/<image>.png.
Every image is cleaned as in suggest_grades.py and written to OUT_DIR/img/<pid>/; OUT_DIR/metadata.csv
gets one row per image (patient_id, image_file relative to OUT_DIR, us_grade, source).
"""
import sys
from pathlib import Path

import cv2
import pandas as pd

from caliper_dots import remove_dots, remove_glyphs, sector_mask
from suggest_grades import scan_of

KEEP_TOP = 0.75  # removed overlay boxes left blurry inpainted bars from 76% depth down; cut the same band from every scan


def finish(scan, pid):
    if pid.startswith("M"):  # dk mg greyscale calipers and text
        scan = remove_glyphs(remove_dots(scan))
    scan = scan * sector_mask(scan)
    return scan[:int(scan.shape[0] * KEEP_TOP)]


def main(grades_csv, out_dir, *img_dirs):
    table = pd.read_csv(grades_csv, dtype={"patient_id": str}).set_index("patient_id")
    grades = table.us_grade
    groups = table.group.to_dict() if "group" in table else {}  # folders that are images of one liver
    assert grades.index.is_unique and grades.isin(range(4)).all()
    out = Path(out_dir)
    pdirs = {p.name: p for d in img_dirs for p in Path(d).iterdir() if p.is_dir()}
    missing = sorted(set(grades.index) - set(pdirs))
    assert not missing, f"no images for {missing}"
    rows = []
    for pid, g in grades.items():
        files = sorted(pdirs[pid].glob("*.png"))
        assert files, f"{pid}: empty folder"
        (out / "img" / pid).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel = Path("img") / pid / f.name
            cv2.imwrite(str(out / rel), finish(scan_of(f), pid))
            rows.append({"patient_id": pid, "image_file": str(rel), "us_grade": int(g), "source": pid[0],
                         "group": groups.get(pid, pid)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "metadata.csv", index=False)
    print(df.groupby("patient_id").first().groupby(["source", "us_grade"]).size().unstack(fill_value=0))
    print(f"{df.patient_id.nunique()} patients, {len(df)} images -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
