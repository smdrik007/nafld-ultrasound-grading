"""NFLD_Dataset_2 (Normal / Benign / Malignant folders of B-mode images) -> <out>/img/<group>/<n>.png + <out>/metadata.csv.

    .venv/Scripts/python.exe src/prepare_nfld2.py data/nfld2/raw data/nfld2
    .venv/Scripts/python.exe src/clean_images.py data/nfld2        # overlay removal + sector crop -> data/nfld2/clean

Folders are the team's fat grades (gallbladder-visibility grading): Normal=0, Benign=1, Malignant=2.
The set has no patient ids, and one exam often gives several near-identical frames. Frames of the same grade whose
32x32 thumbnails differ by < GROUP_DIFF grey levels (mean abs) are joined into one pseudo-patient, so CV and the
external split never put frames of one exam on both sides. At 7: 625 groups, largest 10 frames; at 8 one chain
reaches 52, at 6 pairs that are visibly the same exam stay apart.
NFLD_Dataset_1's 87 images are all inside this set (same classes), so use this one instead of nfld1.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

GRADE = {"Normal": 0, "Benign": 1, "Malignant": 2}
GROUP_DIFF = 7


def groups(thumbs, labels, thr=GROUP_DIFF):
    """Union-find over same-label pairs closer than thr. Returns a group index per item."""
    par = list(range(len(thumbs)))

    def root(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a in range(len(thumbs)):
        d = np.abs(thumbs - thumbs[a]).mean(1)
        for b in np.where((d < thr) & (labels == labels[a]))[0]:
            par[root(a)] = root(int(b))
    roots = [root(i) for i in range(len(thumbs))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [ids[r] for r in roots]


def main(raw, out):
    raw, out = Path(raw), Path(out)
    files = sorted((f for c in GRADE for f in (raw / c / "image").glob("*.jpg")),
                   key=lambda f: (GRADE[f.parts[-3]], int(f.stem)))
    thumbs = np.stack([cv2.resize(cv2.imread(str(f), 0), (32, 32), interpolation=cv2.INTER_AREA).flatten()
                       .astype(np.float32) for f in files])
    labels = np.array([GRADE[f.parts[-3]] for f in files])
    g = groups(thumbs, labels)
    rows, view = [], {}
    for f, k, y in zip(files, g, labels):
        pid = f"D{k + 1:04d}"
        view[pid] = view.get(pid, 0) + 1
        (out / "img" / pid).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "img" / pid / f"{view[pid]}.png"), cv2.imread(str(f), 0))
        rows.append({"patient_id": pid, "view": view[pid], "image_file": f"img/{pid}/{view[pid]}.png",
                     "us_grade": int(y), "label_source": "team grading (NFLD_Dataset_2 folder)",
                     "scanner": "NFLD_Dataset_2", "source": f"nfld2_{f.parts[-3]}_{f.name}", "side": "full"})
    with (out / "metadata.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images, {len(view)} groups (max {max(view.values())} frames) -> {out}; "
          f"groups per grade {np.bincount([r['us_grade'] for r in rows if r['view'] == 1]).tolist()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        t = np.array([[0.0] * 4, [3.0] * 4, [6.0] * 4, [50.0] * 4, [1.0] * 4])
        assert groups(t, np.array([0, 0, 0, 0, 1]), thr=4) == [0, 0, 0, 1, 2]  # chain joins, far and other-grade stay apart
        print("selftest ok")
    else:
        main(*sys.argv[1:3])
