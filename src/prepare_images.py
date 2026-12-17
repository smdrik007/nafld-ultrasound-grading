"""Turn auto-sorted liver pictures into training-ready images + metadata, one folder per patient.

    .venv/Scripts/python.exe src/prepare_images.py --source gazi   # data/new/sorted/liver -> data/new
    .venv/Scripts/python.exe src/prepare_images.py --source mahi
    .venv/Scripts/python.exe src/prepare_images.py --make-templates # rebuild Gazi digit templates (one-off)

Per picture: read scan date/time from the header, blank the header and side text
(de-identification), inpaint coloured calipers, dotted lines and labels (found by colour,
before it is lost), convert to greyscale (drops the scanner's orange colour map),
split two-view screens and keep only panels BiomedCLIP calls liver, crop to the
scan sector, drop near-black frames, flag measurement marks.
Patients: Gazi files carry no patient ID, so pictures are grouped into exams by
scan time (G001, ...). Mahi files are named <patient>_<image>.jpg, so they are
grouped by name (M001, ...); the source file name is kept in the `source` column.
Only this source's rows in metadata.csv are replaced; other sources' rows are kept.
us_grade is left empty for the radiologist to fill in.
Layouts: Gazi = Samsung 1280x960, Mahi = GE Voluson E8 800x600.
"""
import argparse
import csv
import hashlib
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sort_liver import liver_scorer

TEMPLATES = Path(__file__).parent.parent / "configs" / "gazi_digits.npz"
HDR_X = (1020, 1280)
DATE_Y, TIME_Y = (5, 35), (36, 66)
GLYPH = (12, 18)
EXAM_GAP_MIN = 10  # shortcut: same exam if <10 min since previous liver picture; confirm against the scan register
HALF_LIVER_MIN = 0.5
INCLUDE = Path(__file__).parent.parent / "configs" / "include.csv"  # panels checked by eye, kept whatever their score
DARK_MEAN = 12
MARK_PX = 30
# known headers used once to build the digit templates
KNOWN = {1315: "24-09-2026 08:11:49 PM", 1587: "23-09-2026 05:40:26 PM", 1181: "26-09-2026 11:37:16 AM",
         158: "30-09-2026 01:39:02 PM", 1232: "26-09-2026 10:11:17 AM"}


def glyphs(g, y):
    band = g[y[0]:y[1], HDR_X[0]:HDR_X[1]] > 100
    cols = band.any(0)
    edges = np.flatnonzero(np.diff(np.r_[0, cols.astype(int), 0]))
    out = []
    for s, e in zip(edges[::2], edges[1::2]):
        c = band[:, s:e]
        rows = np.flatnonzero(c.any(1))
        c = c[rows[0]:rows[-1] + 1]
        out.append(np.asarray(Image.fromarray(c.astype(np.uint8) * 255).resize(GLYPH)) / 255.0)
    return out


def make_templates(src_dir):
    tpl = {}
    for n, text in KNOWN.items():
        g = np.asarray(Image.open(next(src_dir.glob(f"*_{n}.JPG"))).convert("L"))
        date, time = text.split(" ", 1)
        for y, s in ((DATE_Y, date), (TIME_Y, time.replace(" ", ""))):
            gl = glyphs(g, y)
            assert len(gl) == len(s), f"picture {n}: {len(gl)} glyphs for {s!r}"
            for ch, im in zip(s, gl):
                tpl.setdefault(ch, []).append(im)
    np.savez(TEMPLATES, **{f"c{ord(k)}": np.mean(v, 0) for k, v in tpl.items()})
    print("templates for:", "".join(sorted(tpl)))


def read_time(g, tpl):
    def read(y):
        return "".join(min(tpl, key=lambda k: np.abs(tpl[k] - im).sum()) for im in glyphs(g, y))
    try:
        return datetime.strptime(f"{read(DATE_Y)} {read(TIME_Y)}", "%d-%m-%Y %I:%M:%S%p")
    except ValueError:
        return None


def deid_gazi(rgb):
    a = rgb.copy()
    a[:105] = 0            # hospital, date/time, preset banner
    a[:260, :110] = 0      # [2D] Gen/Gn/DR parameter box
    a[:, 1200:] = 0        # depth scale and colour bar
    return a


def deid_mahi(rgb):
    a = rgb.copy()
    a[:48] = 0             # two header bars (probe preset, GA)
    a[:160, 740:] = 0      # settings text, top right
    a[:, 785:] = 0         # depth scale ticks
    a[:, :12] = 0          # grey/colour bar
    return a


def dual_gazi(grey):
    return grey[250:400, 630:650].mean() < 8  # dark gap between two sectors' tops


def dual_mahi(grey):
    def top(x):  # first row with scan signal in this column, None if none
        c = grey[48:, x - 3:x + 4].mean(1)
        return int(np.argmax(c > 25)) if (c > 25).any() else None
    mid, sides = top(400), [top(200), top(600)]
    if None in sides:
        return False
    return mid is None or mid > max(sides) + 60  # two sectors meet low in the middle


LAYOUTS = {
    "gazi": dict(glob="gazi medical_*.JPG", scanner="Samsung (Gazi)", prefix="G",
                 deid=deid_gazi, dual=dual_gazi, split=640, body=(105, 1200)),
    "mahi": dict(glob="mahi_*.jpg", scanner="GE Voluson E8 (Mahi)", prefix="M",
                 deid=deid_mahi, dual=dual_mahi, split=400, body=(110, 740)),  # 110: skip yellow Voluson logo
}


def sector(g):
    """Crop greyscale panel to the bounding box of the scan sector."""
    m = g > 10
    rows, cols = np.flatnonzero(m.mean(1) > 0.05), np.flatnonzero(m.mean(0) > 0.05)
    if not len(rows) or not len(cols):
        return g
    return g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def unmark(grey, rgb):
    """Inpaint the scanner's coloured annotations. Green: Samsung marks (green >= red); yellow: Voluson marks
    (red ~ green). Orange/sepia colour maps have red clearly above green, so tissue is never caught."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    m = ((g >= r) & (g > 100) & (g - b > 60)) | ((np.abs(r - g) < 40) & (np.minimum(r, g) - b > 90) & (g > 140))
    if not m.any():
        return grey
    return cv2.inpaint(grey, cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) * 255, 5, cv2.INPAINT_TELEA)


def has_marks(rgb, body):
    r, g, b = (rgb[body[0]:, :body[1], i].astype(int) for i in range(3))
    return int(((g >= r) & (g > 100) & (g - b > 60)).sum() > MARK_PX)  # green/yellow calipers and labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/new/sorted/liver"))
    ap.add_argument("--out", type=Path, default=Path("data/new"))
    ap.add_argument("--source", choices=LAYOUTS)
    ap.add_argument("--make-templates", action="store_true")
    a = ap.parse_args()
    if a.make_templates:
        return make_templates(a.src)
    if not a.source:
        ap.error("--source is required")
    L = LAYOUTS[a.source]

    tpl = {chr(int(k[1:])): v for k, v in np.load(TEMPLATES).items()} if a.source == "gazi" else None
    probs = liver_scorer()
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    rows, dropped = [], {"dark": 0, "no_liver_panel": 0, "duplicate": 0}
    # exact duplicate files would count one patient twice (train/test leakage); keep the
    # <patient>_<n>_<image> name over loose copies like "GRD 1.jpg"
    # mahi: <patient>_<image>.jpg -> patient key = name without the trailing _<image>
    stem_key = lambda name: re.sub(r"_\d+$", "", Path(name).stem.removeprefix("mahi_"))
    srcs = sorted(a.src.glob(L["glob"]), key=lambda f: (not re.search(r"_\d+_\d+$", f.stem), f.name))
    seen, alias = {}, {}
    include = {(r["source"], r["side"]) for r in csv.DictReader(INCLUDE.open())} if INCLUDE.exists() else set()
    for src in srcs:
        digest = hashlib.md5(src.read_bytes()).hexdigest()
        if digest in seen:
            dropped["duplicate"] += 1
            # a loose-named copy ("FATTY_1") tells us which patient its whole group belongs to
            alias.setdefault(stem_key(src.name), stem_key(seen[digest]))
            continue
        seen[digest] = src.name
        rgb = np.asarray(Image.open(src).convert("RGB"))
        t = read_time(rgb.mean(2), tpl) if tpl else None
        grey = unmark(np.asarray(Image.fromarray(L["deid"](rgb)).convert("L")), rgb)
        x = L["split"]
        # a panel checked by eye on one side means the screen is a dual view even if the detector missed it
        dual = L["dual"](grey) or any((src.name, k) in include for k in ("left", "right"))
        panels = {"left": grey[:, :x], "right": grey[:, x:]} if dual else {"full": grey}
        # re-score each panel on its own: whole-screen scores can be carried by the other half
        p = dict(zip(panels, probs([Image.fromarray(sector(v)) for v in panels.values()])))
        keep = {k: v for k, v in panels.items() if p[k] >= HALF_LIVER_MIN or (src.name, k) in include}
        if not keep:
            dropped["no_liver_panel"] += 1
        panels = keep
        for side, g in panels.items():
            g = sector(g)
            if g.mean() < DARK_MEAN:
                dropped["dark"] += 1
                continue
            tmp = f"img/{src.stem}_{side}.png"  # unique until moved into the patient folder
            Image.fromarray(g).save(a.out / tmp)
            rows.append({"time": t, "image_file": tmp, "source": src.name, "side": side,
                         "name": f"{src.stem.split('_')[-1]}_{side}.png",
                         "marks": has_marks(rgb, L["body"]), "liver_prob": f"{p[side]:.3f}"})

    if a.source == "gazi":
        # group into exams by scan time; unreadable times become their own "unknown" exam
        rows.sort(key=lambda r: (r["time"] is None, r["time"] or datetime.min))
        exam, prev = 0, None
        for r in rows:
            if r["time"] is None:
                r["patient_id"] = "UNKNOWN_TIME"
                continue
            if prev is None or (r["time"] - prev).total_seconds() > EXAM_GAP_MIN * 60:
                exam += 1
            prev, r["patient_id"] = r["time"], f"G{exam:03d}"
    else:
        key = lambda r: alias.get(stem_key(r["source"]), stem_key(r["source"]))
        ids = {k: f"M{i:03d}" for i, k in enumerate(sorted({key(r) for r in rows}), 1)}
        for r in rows:
            r["patient_id"] = ids[key(r)]
        rows.sort(key=lambda r: (r["patient_id"], r["source"], r["side"]))
    exam = len({r["patient_id"] for r in rows})
    views = {}
    for r in rows:
        r["view"] = views[r["patient_id"]] = views.get(r["patient_id"], 0) + 1
        dst = a.out / "img" / r["patient_id"] / r["name"]  # one folder per patient
        dst.parent.mkdir(exist_ok=True)
        (a.out / r["image_file"]).replace(dst)
        r["image_file"] = dst.relative_to(a.out).as_posix()

    cols = ["patient_id", "view", "image_file", "us_grade", "radiologist", "us_date", "scanner",
            "age", "sex", "bmi", "scan_time", "source", "side", "marks", "liver_prob"]
    meta = a.out / "metadata.csv"
    keep, old = [], {}
    if meta.exists():  # keep other sources' rows; carry typed-in grades over for this source
        with meta.open(newline="") as f:
            for r in csv.DictReader(f):
                if r.get("scanner") != L["scanner"]:
                    keep.append(r)
                else:
                    old[(r["source"], r["side"])] = r
    typed = ["us_grade", "radiologist", "age", "sex", "bmi"]
    for r in rows:
        r.update({c: old.get((r["source"], r["side"]), {}).get(c, "") for c in typed})
    with meta.open("w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
        for r in rows:
            t = r["time"]
            w.writerow({**r, "us_date": t.date() if t else "", "scan_time": t.time() if t else "",
                        "scanner": L["scanner"]})
    unreadable = f"time unreadable on {sum(r['time'] is None for r in rows)}; " if tpl else ""
    print(f"{a.source}: {len(rows)} images from {exam} patients; marks on {sum(r['marks'] for r in rows)}; "
          f"{unreadable}dropped {dropped}")


if __name__ == "__main__":
    main()
