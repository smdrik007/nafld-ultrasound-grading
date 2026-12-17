"""NFLD_Dataset_1 (one B-mode image per patient + Clinical_data.xlsx) -> <out>/img/<patient>/1.png + <out>/metadata.csv.

    .venv/Scripts/python.exe src/prepare_nfld1.py data/nfld1/raw data/nfld1
    .venv/Scripts/python.exe src/clean_images.py data/nfld1        # sector crop -> data/nfld1/clean

Grades come from the sheet's grade column (Normal=0, Benign=1, Malignant=2), used here as steatosis grades
0 / 1 / 2; the folder names disagree with the sheet for id40 and id60 (printed, sheet wins).
malignant/id84.jpg duplicates the id84 number (normal/id84.jpg is a different image) and id86 (Malignant) has no
image, so it is taken to be id86. Clinical values (age, sex, BMI, ALT, AST, lipids...) are kept per patient.
"""
import csv
import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

GRADE = {"normal": 0, "benign": 1, "malignant": 2}
RENAMED = {("malignant", "id84.jpg"): 86}  # misnumbered file, see docstring
CLIN = {"Age": "age", "Gender(Female=1,Male=2)": "sex", "BMI": "bmi", "Waist_cm": "waist_cm", "ALT": "alt", "AST": "ast",
        "Glucose": "glucose", "Cholesterol": "cholesterol", "LDL": "ldl", "HDL": "hdl", "Triglycerides": "triglycerides"}


def main(raw, out):
    raw, out = Path(raw), Path(out)
    sheet = pd.read_excel(raw / "Clinical_data.xlsx")
    gcol = [c for c in sheet.columns if c.startswith("Liver Grade")][0]
    sheet = sheet.set_index(sheet["ID"].astype(str).str.extract(r"(\d+)")[0].astype(int))
    rows, mismatch = [], []
    for f in sorted(raw.glob("*/*.jpg"), key=lambda f: int(re.search(r"\d+", f.stem)[0])):
        n = RENAMED.get((f.parent.name, f.name)) or int(re.search(r"\d+", f.stem)[0])
        s = sheet.loc[n]
        grade = int(s[gcol])
        if grade != GRADE[f.parent.name]:
            mismatch.append((f"{f.parent.name}/{f.name}", grade))
        pid = f"N{n:03d}"
        (out / "img" / pid).mkdir(parents=True, exist_ok=True)
        Image.open(f).convert("L").save(out / "img" / pid / "1.png")
        rows.append({"patient_id": pid, "view": 1, "image_file": f"img/{pid}/1.png", "us_grade": grade,
                     "label_source": "NFLD_Dataset_1 Clinical_data.xlsx", "folder": f.parent.name, "scanner": "NFLD_Dataset_1",
                     "source": f"nfld1_{f.parent.name}_{f.name}", "side": "full",
                     **{v: s[k] for k, v in CLIN.items()}})
    print("folder differs from sheet (sheet grade used):", mismatch)
    ids = [r["patient_id"] for r in rows]
    assert len(ids) == len(set(ids)) == len(sheet), f"{len(ids)} images, {len(set(ids))} ids, {len(sheet)} sheet rows"
    with (out / "metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} patients -> {out}; grades {pd.Series([r['us_grade'] for r in rows]).value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
