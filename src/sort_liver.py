"""Sort incoming abdominal ultrasound pictures into liver / not-liver (model first, then by hand).

Usage:
    .venv/Scripts/python.exe src/sort_liver.py "data/Khulna Medical" --auto   # model sorts the clear cases
    .venv/Scripts/python.exe src/sort_liver.py "data/Khulna Medical"          # you sort what is left
    .venv/Scripts/python.exe src/sort_liver.py <input_dir> --out data/new/sorted

Keys:  L = liver (usable)   N = not liver   B = liver but bad quality
       S = skip for now     Esc = quit
Copies each picture to <out>/liver, <out>/not_liver or <out>/bad and logs it in
<out>/sorted.csv, so re-running only shows pictures not yet sorted.

--auto: BiomedCLIP (zero-shot, MIT license) scores each picture against organ
descriptions. liver_prob >= 0.8 -> liver, <= 0.2 -> not_liver; the rest stay
unsorted for the manual pass. Side-by-side pictures are also scored per half and
the higher liver score counts.
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
KEYS = {"l": "liver", "n": "not_liver", "b": "bad"}
MODEL = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
# first entry must be liver; the rest are what else an abdominal scan can show
PROMPTS = ["liver", "kidney", "gallbladder", "spleen", "urinary bladder", "uterus",
           "pancreas", "thyroid", "fetus"]
LIVER_MIN, NOT_LIVER_MAX = 0.8, 0.2  # shortcut: picked from ~90 pictures, re-tune once you have hand-sorted negatives


def pending(in_dir: Path, log: Path) -> list[Path]:
    done = set()
    if log.exists():
        with log.open(newline="") as f:
            done = {row["source"] for row in csv.DictReader(f)}
    files = sorted(p for p in in_dir.rglob("*") if p.suffix.lower() in EXTS)
    return [p for p in files if str(p.resolve()) not in done]


def open_log(out: Path):
    for d in KEYS.values():
        (out / d).mkdir(parents=True, exist_ok=True)
    log = out / "sorted.csv"
    new_log = not log.exists()
    logf = log.open("a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["source", "decision", "copied_to", "liver_prob"])
    return logf, writer


def copy_to(src: Path, out: Path, decision: str, writer, prob=""):
    # parent folder name keeps copies unique (camera reuses file names across exams)
    dst = out / decision / f"{src.parent.name}_{src.name}"
    shutil.copy2(src, dst)
    writer.writerow([str(src.resolve()), decision, str(dst), prob])


def liver_scorer():
    import open_clip
    import torch
    model, pre = open_clip.create_model_from_pretrained(MODEL)
    model.eval()
    texts = [f"an ultrasound image of the {p}" for p in PROMPTS]
    with torch.no_grad():
        t = model.encode_text(open_clip.get_tokenizer(MODEL)(texts))
        t /= t.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def probs(images) -> list[float]:
        f = model.encode_image(torch.stack([pre(im.convert("RGB")) for im in images]))
        f /= f.norm(dim=-1, keepdim=True)
        return (100 * f @ t.T).softmax(-1)[:, 0].tolist()
    return probs


def views(im):
    w, h = im.size
    if w > 1.3 * h:  # dual-view screen: liver may be in only one half
        return [im, im.crop((0, 0, w // 2, h)), im.crop((w // 2, 0, w, h))]
    return [im]


def auto(files, out):
    probs = liver_scorer()
    logf, writer = open_log(out)
    counts = {"liver": 0, "not_liver": 0, "unsure": 0}
    for n, src in enumerate(files, 1):
        try:
            p = max(probs(views(Image.open(src))))
        except OSError as e:  # corrupt/unreadable file: leave it for the manual pass
            print(f"skip {src}: {e}")
            counts["unsure"] += 1
            continue
        d = "liver" if p >= LIVER_MIN else "not_liver" if p <= NOT_LIVER_MAX else "unsure"
        counts[d] += 1
        if d != "unsure":
            copy_to(src, out, d, writer, f"{p:.3f}")
            logf.flush()
        print(f"[{n}/{len(files)}] {d:9s} {p:.2f}  {src}")
    logf.close()
    print(counts, "- run again without --auto to sort the unsure ones by hand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/new/sorted"))
    ap.add_argument("--auto", action="store_true", help="let BiomedCLIP sort the clear cases")
    a = ap.parse_args()

    log = a.out / "sorted.csv"
    files = pending(a.input_dir, log)
    if not files:
        sys.exit(f"Nothing new to sort in {a.input_dir}")
    if a.auto:
        return auto(files, a.out)
    logf, writer = open_log(a.out)

    import tkinter as tk  # only the manual pass needs a display; --auto runs headless
    from PIL import ImageTk
    root = tk.Tk()
    label = tk.Label(root, bg="black")
    label.pack()
    status = tk.Label(root, font=("Segoe UI", 11))
    status.pack(fill="x")
    i = 0

    def show():
        img = Image.open(files[i])
        img.thumbnail((root.winfo_screenwidth() - 100, root.winfo_screenheight() - 160))
        label.img = ImageTk.PhotoImage(img)  # keep a reference or Tk drops it
        label.config(image=label.img)
        root.title(f"{i + 1}/{len(files)}  {files[i].name}")
        status.config(text="L = liver   N = not liver   B = bad quality   S = skip   Esc = quit")

    def on_key(e):
        nonlocal i
        k = e.keysym.lower()
        if k == "escape":
            root.destroy()
            return
        if k in KEYS:
            copy_to(files[i], a.out, KEYS[k], writer)
            logf.flush()
        elif k != "s":
            return
        i += 1
        if i == len(files):
            root.destroy()
        else:
            show()

    root.bind("<Key>", on_key)
    show()
    root.mainloop()
    logf.close()
    print(f"Sorted {i} picture(s). Log: {log}")


def _selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "a").mkdir()
        for n in ("x.JPG", "y.png", "z.txt"):
            (t / "a" / n).touch()
        log = t / "sorted.csv"
        assert [p.name for p in pending(t / "a", log)] == ["x.JPG", "y.png"]
        log.write_text(f"source,decision,copied_to\n{(t / 'a' / 'x.JPG').resolve()},liver,-\n")
        assert [p.name for p in pending(t / "a", log)] == ["y.png"]
    print("selftest ok")


if __name__ == "__main__":
    _selftest() if sys.argv[1:] == ["--selftest"] else main()
