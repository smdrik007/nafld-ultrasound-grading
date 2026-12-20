"""Automatic first pass of the regions mark_regions.py collects by hand: dark structures (vessels,
gallbladder) and one plain liver patch per cleaned scan. Not expert marks; check overlays by eye.

Usage: python src/auto_regions.py DATA_DIR [OVERLAY_DIR]
Writes DATA_DIR/regions_auto.csv in the regions.csv format (image_file, region, x0, y0, x1, y1).
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from caliper_dots import sector_mask
from mark_regions import FIELDS

COLORS = {"liver": (60, 200, 60), "gallbladder": (0, 200, 255), "vessel": (255, 200, 60)}


def regions(img):
    sec = cv2.erode(sector_mask(img), np.ones((15, 15), np.uint8))
    ys, xs = np.where(sec)
    if len(ys) < 1000:
        return []
    y0, y1 = ys.min(), ys.max()
    H = y1 - y0
    sm = cv2.GaussianBlur(img, (0, 0), 3).astype(np.float32)
    body = sec.copy()
    body[:y0 + int(.12 * H)] = 0  # skin and abdominal wall at the top are not liver
    med = float(np.median(sm[body > 0]))
    bg = cv2.GaussianBlur(img, (0, 0), 25).astype(np.float32)  # local background: broad shadows are dark here too, so they drop out
    dark = ((sm < 0.55 * bg) & (sm < 0.8 * med) & (body > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 40 or max(w, h) > 0.3 * (xs.max() - xs.min()):  # speckle, shadow columns
            continue
        bx = (slice(max(y - 5, 0), y + h + 5), slice(max(x - 5, 0), x + w + 5))
        if (cv2.dilate((lab[bx] == i).astype(np.uint8), np.ones((9, 9), np.uint8)) & (1 - sec[bx])).any():
            continue  # touches the sector edge: edge shadow, not a structure
        comp = lab == i
        hull = cv2.convexHull(cv2.findNonZero(comp.astype(np.uint8)))
        solid = a / max(cv2.contourArea(hull), 1)
        gb = a > 1200 and solid > 0.85 and max(w, h) < 3 * min(w, h) and sm[comp].mean() < 0.4 * bg[comp].mean()
        out.append({"region": "gallbladder" if gb else "vessel", "x0": int(x), "y0": int(y), "x1": int(x + w), "y1": int(y + h)})
    gbs = [b for b in out if b["region"] == "gallbladder"]
    if len(gbs) > 1:  # at most one gallbladder: keep the largest
        keep = max(gbs, key=lambda b: (b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
        for b in gbs:
            b["region"] = "gallbladder" if b is keep else "vessel"
    # liver patch: the most uniform square in 20-70% depth with no dark structure or bright line inside
    s = max(16, int(0.18 * (xs.max() - xs.min())))
    bad = (dark | (sm > 1.7 * med) | (sec == 0)).astype(np.float32)
    bad[:y0 + int(.2 * H)] = 1
    bad[y0 + int(.7 * H):] = 1
    bad[:, :xs.min() + int(.15 * (xs.max() - xs.min()))] = 1  # keep the patch off the sector's sides
    bad[:, xs.max() - int(.15 * (xs.max() - xs.min())):] = 1
    k = (s, s)
    badsum = cv2.boxFilter(bad, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    mu = cv2.boxFilter(sm, -1, k)
    var = cv2.boxFilter(sm * sm, -1, k) - mu * mu
    cand = np.where(badsum < 0.5, var, np.inf)
    if np.isfinite(cand).any():
        cy, cx = np.unravel_index(np.argmin(cand), cand.shape)
        out.append({"region": "liver", "x0": int(cx - s // 2), "y0": int(cy - s // 2), "x1": int(cx + s // 2), "y1": int(cy + s // 2)})
    return out


def main(data_dir, overlay_dir=None):
    root = Path(data_dir)
    files = [r["image_file"] for r in csv.DictReader(open(root / "metadata.csv", newline=""))]
    rows = []
    for f in files:
        img = cv2.imread(str(root / f), cv2.IMREAD_GRAYSCALE)
        boxes = regions(img) or [{"region": "none", "x0": 0, "y0": 0, "x1": 0, "y1": 0}]
        rows += [{"image_file": f, **b} for b in boxes]
        if overlay_dir:
            c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for b in boxes:
                if b["region"] in COLORS:
                    cv2.rectangle(c, (b["x0"], b["y0"]), (b["x1"], b["y1"]), COLORS[b["region"]], 2)
            o = Path(overlay_dir) / f
            o.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(o), c)
    with open(root / "regions_auto.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    got = {r["region"] for r in rows}
    print(f"{len(files)} images -> {root / 'regions_auto.csv'}; regions: {sorted(got)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
