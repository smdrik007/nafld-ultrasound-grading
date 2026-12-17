"""Remove on-screen annotations from prepared images and write an experiment-ready copy.

    .venv/Scripts/python.exe src/clean_images.py data/new      # -> data/new/clean/{img/, metadata.csv, measurements.csv}

Input is the output of prepare_images.py: <root>/metadata.csv and <root>/img/<patient>/<image>.png.
Per image (grey, sector-cropped):
  - blank screenshot windows that were captured with the scan (large flat near-white regions),
  - inpaint caliper crosses, dotted lines and their number labels, inactive caliper cursors,
    measurement boxes, and depth-ruler digits that overlap the sector,
  - crop to the scan sector again so the logo and ruler fall outside.
Images listed in configs/exclude.csv (by source file + side, which survives re-running prepare_images.py)
are left out. Measurements shown on screen (e.g. "1 D 13.25 cm") are kept in clean/measurements.csv:
from <root>/measurements_verified.csv when present (lines checked by eye), otherwise read with the
tesseract CLI if it is installed. Pixels per cm come from the depth ruler where the image still has one.
The overlay gray levels below were measured on the Samsung V5 (Gazi) screens; on other scanners
the coloured marks are already removed by prepare_images.py.
"""
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

EXCLUDE = Path(__file__).parent.parent / "configs" / "exclude.csv"
CAL = 213            # caliper marks and ruler ticks
CURSOR = 135         # inactive caliper cursor
BOX = (74, 132)      # measurement-box borders (two box styles)
K3, K5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
LINE = re.compile(r"^(\d)?\s*(D\d?|Volume)\s+(\d+\.\d+)\s*(cm|ml)$")


def box_rects(im):
    """Measurement boxes: rectangles outlined in a BOX gray. Returns [(x, y, w, h)]."""
    b = np.zeros_like(im)
    for level in BOX:
        b |= (np.abs(im.astype(int) - level) <= 1).astype(np.uint8)  # border drifts ±1 after blending
    lines = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((1, 40), np.uint8)) | \
        cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((15, 1), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(lines, np.ones((9, 9), np.uint8)), connectivity=8)
    # smooth tissue can hold one gray level for a short stretch; only a full rectangle is a box
    return [tuple(int(v) for v in st[i, :4]) for i in range(1, n) if st[i, 2] >= 80 and st[i, 3] >= 30]


def _shadowed(im, lab, i, x, y, w, h):
    """Component i and whether ~2 sides of it carry the dark 1px drop-shadow that drawn marks have."""
    x0, y0 = max(x - 2, 0), max(y - 2, 0)
    comp = (lab[y0:y + h + 2, x0:x + w + 2] == i).astype(np.uint8)
    ring = cv2.dilate(comp, K3) & (1 - comp)
    return comp, x0, y0, (im[y0:y + h + 2, x0:x + w + 2][ring > 0] < 25).mean() >= 0.35


def overlay_mask(im):
    m = np.zeros_like(im)
    cand = im >= 200
    edge = np.zeros_like(cand)
    edge[:, :40] = edge[:, -40:] = True  # depth-ruler digits are dimmer (~150) and sit at the side edges
    cand |= (im >= 140) & edge
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a <= 2000:
            comp, x0, y0, dark = _shadowed(im, lab, i, x, y, w, h)
            if dark:  # bright tissue is surrounded by bright tissue, drawn marks by their shadow
                m[y0:y0 + comp.shape[0], x0:x0 + comp.shape[1]] |= comp
    # tissue at the cursor gray is common, so the cursor must also be made of straight 3px arms
    n, lab, st, _ = cv2.connectedComponentsWithStats((np.abs(im.astype(int) - CURSOR) <= 1).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 15 <= a <= 2000:
            comp, x0, y0, dark = _shadowed(im, lab, i, x, y, w, h)
            straight = cv2.morphologyEx(comp, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8)) | \
                cv2.morphologyEx(comp, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
            if dark and straight.sum() >= 0.8 * a:
                m[y0:y0 + comp.shape[0], x0:x0 + comp.shape[1]] |= comp
    for x, y, w, h in box_rects(im):
        m[y:y + h, x:x + w] = 1
    return cv2.dilate(m, K5)


def clean(im):
    """-> (cleaned image cropped to the scan sector, number of overlay pixels removed)."""
    im = im.copy()
    n, lab, st, _ = cv2.connectedComponentsWithStats((im >= 235).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        # e.g. a printer dialog captured with the screenshot: its outline is a rectangle (hull fills the box,
        # measured 0.97-0.99), while saturated tissue is rounded (0.46-0.78)
        if st[i, 4] > 2000 and cv2.contourArea(cv2.convexHull(cv2.findNonZero((lab == i).astype(np.uint8)))) \
                >= 0.95 * st[i, 2] * st[i, 3]:
            x, y, w, h, _ = st[i]
            im[y:y + h, x:x + w] = 0
    m = overlay_mask(im)
    if m.any():
        im = cv2.inpaint(im, m * 255, 5, cv2.INPAINT_TELEA)
    fg = (cv2.GaussianBlur(im, (5, 5), 0) > 10).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # drops thin ruler ticks and digits
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n < 2:
        print("WARNING clean: no scan sector found, image kept uncropped")
        return im, int(m.sum())
    big = 1 + int(np.argmax(st[1:, 4]))
    hull = cv2.convexHull(cv2.findNonZero((lab == big).astype(np.uint8)))
    sector = cv2.fillConvexPoly(np.zeros_like(im), hull, 1)
    im[sector == 0] = 0
    x, y, w, h = cv2.boundingRect(hull)
    return im[y:y + h, x:x + w], int(m.sum())


def px_per_cm(im):
    """From the depth ruler at the left or right edge: 1 cm ticks, evenly spaced. None if no ruler."""
    for band in (im[:, :16], im[:, -16:][:, ::-1]):
        t = np.abs(band.astype(int) - CAL) <= 2
        run = np.argmin(np.c_[t, np.zeros(len(t), bool)], axis=1)  # length of the tick from the edge
        rows = np.flatnonzero(run >= 4)
        if len(rows) < 2:
            continue
        centers = np.array([g.mean() for g in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)])
        if len(centers) >= 6:
            step = np.median(np.diff(centers))
            if np.all(np.abs(np.diff(centers) - step) < 2):
                return round(float(step), 2)
    return None


def _text_level(crop):
    """Box text gray differs by export (~200 or ~130): 75% of the brightest non-caliper pixel."""
    v = crop[crop < 205]
    return 0.75 * v.max() if v.size else 255


def _text_rows(crop):
    txt = (crop >= _text_level(crop)) & (crop < 205)
    on, rows, start = txt.sum(1) >= 2, [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= 10:  # glyphs are ~20px tall; shorter bands are border or caliper leftovers
                rows.append((max(start - 3, 0), i + 3))
            start = None
    return rows


def _ocr(crop):
    thr, crop = _text_level(crop), crop.copy()
    crop[cv2.dilate((crop >= 205).astype(np.uint8), K3) > 0] = 0  # caliper dots crossing the text
    g = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    g = 255 - ((g >= thr) * 255).astype(np.uint8)
    _, buf = cv2.imencode(".png", cv2.copyMakeBorder(g, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255))
    r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-c",
                        "tessedit_char_whitelist=0123456789.DVolumecml "],
                       input=buf.tobytes(), capture_output=True, check=True)
    return " ".join(r.stdout.decode().split())


def read_measurements(im):
    """OCR every text line of every measurement box. Misreads digits now and then: check by eye."""
    out = []
    for x, y, w, h in sorted(box_rects(im), key=lambda r: r[1]):
        box = im[y + 2:y + h - 2, x + 3:x + w - 3]
        out += [_ocr(box[a:b]) for a, b in _text_rows(box)]
    return out


def main(root):
    root = Path(root)
    out = root / "clean"
    excluded = {(r["source"], r["side"]): r["reason"] for r in csv.DictReader(EXCLUDE.open())}
    verified = {}
    if (root / "measurements_verified.csv").exists():
        for r in csv.DictReader((root / "measurements_verified.csv").open()):
            verified.setdefault(r["image_file"], []).append(r["text"])
    can_ocr = shutil.which("tesseract") is not None
    if not can_ocr:
        print("tesseract not found: measurements only from measurements_verified.csv")

    rows = [r for r in csv.DictReader((root / "metadata.csv").open(encoding="utf-8-sig")) if r.get("image_file")]
    if out.exists():
        shutil.rmtree(out)  # derived data: always rebuilt from <root>
    keep, meas, dropped = [], [], []
    for r in rows:
        if (r.get("source"), r.get("side")) in excluded:
            dropped.append((r["image_file"], excluded[(r["source"], r["side"])]))
            continue
        im = cv2.imread(str(root / r["image_file"]), cv2.IMREAD_GRAYSCALE)
        assert im is not None, f"cannot read {root / r['image_file']}"
        img, n_px = clean(im)
        dst = out / r["image_file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img)
        lines = verified.get(r["image_file"]) or (read_measurements(im) if can_ocr else [])
        for i, text in enumerate(lines):
            m = LINE.match(text)
            meas.append({"patient_id": r["patient_id"], "image_file": r["image_file"], "row": i,
                         "index": m and m[1] or "", "name": m and m[2] or "", "value": m and m[3] or "",
                         "unit": m and m[4] or "", "text": text,
                         "checked": "by eye" if r["image_file"] in verified else "ocr"})
        keep.append({**r, "px_per_cm": px_per_cm(im) or "", "overlay_px": n_px, "n_measurements": len(lines)})

    write(out / "metadata.csv", keep)
    write(out / "measurements.csv", meas, ["patient_id", "image_file", "row", "index", "name", "value", "unit",
                                           "text", "checked"])
    print(f"{len({r['patient_id'] for r in keep})} patients, {len(keep)} images -> {out}; "
          f"overlays removed on {sum(r['overlay_px'] > 0 for r in keep)}; {len(meas)} measurement lines "
          f"({sum(not LINE.match(m['text']) for m in meas)} unparsed); excluded {len(dropped)}")
    for f, why in dropped:
        print(f"  excluded {f}: {why}")


def write(path, rows, cols=None):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, cols or list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _selftest():
    im = np.full((200, 200), 60, np.uint8)
    im[100:103, 80:120] = CAL; im[103, 80:120] = 5  # a drawn bar with its dark shadow
    im[60:63, 40:70] = 230; im[57:60, 40:70] = 225; im[63:66, 40:70] = 225  # bright tissue, no shadow
    m = overlay_mask(im)
    assert m[101, 100] and not m[61, 55], "mark found, bright tissue left alone"
    assert LINE.match("1 D 13.25 cm")[3] == "13.25" and LINE.match("Volume 3.98 ml")[2] == "Volume"
    print("selftest ok")


if __name__ == "__main__":
    _selftest() if sys.argv[1:] == ["--selftest"] else main(sys.argv[1])
