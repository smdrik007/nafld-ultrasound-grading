"""python src/check_data.py data/new/metadata.csv  -> validate the metadata sheet and print patients per class."""
import sys
from pathlib import Path
import pandas as pd
from dataset import CLASSES

REQUIRED = ["patient_id", "view", "image_file", "us_grade"]


def check(csv, views=(1, 12)):  # Gazi exams have up to 11 liver views
    df = pd.read_csv(csv)
    miss = [c for c in REQUIRED if c not in df]
    assert not miss, f"missing columns: {miss}"
    root, problems = Path(csv).parent, []
    problems += [f"missing file: {f}" for f in df.image_file if not (root / f).exists()]
    problems += [f"duplicate image_file: {f}" for f in df.image_file[df.image_file.duplicated()]]
    per = df.groupby("patient_id")
    problems += [f"{p}: {n} images (expected {views[0]}-{views[1]})" for p, n in per.size().items() if not views[0] <= n <= views[1]]
    problems += [f"{p}: more than one us_grade" for p, n in per.us_grade.nunique(dropna=False).items() if n != 1]
    problems += [f"{p}: us_grade not in 0-3" for p, v in per.us_grade.first().items() if v not in range(len(CLASSES))]
    counts = per.us_grade.first().value_counts().reindex(range(len(CLASSES)), fill_value=0)
    return problems, {CLASSES[i]: int(n) for i, n in counts.items()}, per.ngroups


if __name__ == "__main__":
    problems, counts, n = check(sys.argv[1])
    print(f"{n} patients; per class: {counts}")
    print("\n".join(problems) or "no problems found")
    sys.exit(bool(problems))
