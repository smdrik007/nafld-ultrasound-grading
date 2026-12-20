"""Metadata CSV -> labelled dataframe, patient-level splits, torch Dataset."""
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms as T

CLASSES = ["Normal", "Mild", "Moderate", "Severe"]
def load_table(csv):
    """Needs columns patient_id, image_file, us_grade (radiologist steatosis grade 0-3, one row per image)."""
    df = pd.read_csv(csv)
    assert df["us_grade"].isin(range(len(CLASSES))).all(), "us_grade must be 0-3"
    df["label"] = df["us_grade"].astype(int)
    return df


def _patients(df):
    return df.groupby("patient_id")["label"].first()


def split_patients(df, n_splits, seed):
    """Yield (train_df, test_df) with no patient in both; stratified on patient class."""
    pt = _patients(df)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    # optional group column: folders that are images of one liver must share a fold
    grp = df["group"] if "group" in df else df["patient_id"]
    for tr, te in sgkf.split(df, df["label"], grp):
        a, b = df.iloc[tr], df.iloc[te]
        assert not set(grp.iloc[tr]) & set(grp.iloc[te]), "patient leakage"
        yield a, b


def external_split(df, frac=0.2, seed=0):
    """Hold out ~frac of patients as the external test set -> (dev_df, ext_df)."""
    dev, ext = next(split_patients(df, round(1 / frac), seed))
    return dev, ext


def flatten_gain(img):
    """Stretch the scan sector's 2nd-98th grey percentiles to a fixed range: removes the overall
    gain level of each machine/operator while keeping contrast inside the scan (liver vs
    gallbladder and vessels, fading with depth), since the map is one monotone line per image."""
    g = np.asarray(img.convert("L"), np.float32)
    sector = g > 8
    if sector.sum() < 100:
        return img.convert("RGB")
    lo, hi = np.percentile(g[sector], [2, 98])
    out = np.where(sector, np.clip((g - lo) / max(hi - lo, 1) * 220 + 10, 1, 255), 0)
    return Image.fromarray(out.astype(np.uint8)).convert("RGB")


def scanner_jitter(img, rng=np.random):
    """Imitate a different machine: resample (speckle grain/resolution) and gamma (gain curve).
    Both keep the liver brighter or darker than the gallbladder and vessels, so the fat signal survives."""
    w, h = img.size
    f = rng.uniform(0.35, 1.0)
    img = img.resize((max(16, int(w * f)), max(16, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    g = np.asarray(img, np.float32) / 255
    return Image.fromarray((g ** rng.uniform(0.75, 1.33) * 255).astype(np.uint8))


def grain_and_speckle(img, rng=np.random):
    """Robust augmentation for liver crops: another machine's speckle grain (resample) and fresh
    multiplicative speckle. No gamma: a crop has no gallbladder or vessel to compare against, so its
    brightness level, already gain-normalised on the whole scan, has to stay put."""
    w, h = img.size
    f = rng.uniform(0.5, 1.0)
    img = img.resize((max(16, int(w * f)), max(16, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if rng.rand() < 0.5:
        L = rng.uniform(8, 30)  # looks: lower = coarser speckle
        g = np.asarray(img, np.float32) * rng.gamma(L, 1 / L, (h, w, 1) if img.mode == "RGB" else (h, w))
        img = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    return img


def transforms(train, size, gain_norm=False, scanner_aug=False, common_res=0, robust=False):
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet stats (pretrained backbones)
    if robust:  # liver-crop augmentation; gain was removed on the whole scan before cropping
        if not train:
            return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
        return T.Compose([T.Lambda(grain_and_speckle), T.Resize((size, size)), T.RandomHorizontalFlip(),
                          T.RandomRotation(15), T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                          T.ColorJitter(0.05, 0.1), T.RandomApply([T.GaussianBlur(3)], p=0.3), T.ToTensor(), norm])
    pre = ([T.Lambda(scanner_jitter)] if train and scanner_aug else []) + ([T.Lambda(flatten_gain)] if gain_norm else [])
    if common_res:  # every scan (train and test) is first brought down to one coarse resolution, so sharpness cannot identify the machine
        pre.append(T.Resize((common_res, common_res)))
    if train:  # proposal 4.3: flip, small rotation, brightness/contrast, slight zoom
        # brightness/contrast kept to ±5%: liver echogenicity is what separates the grades;
        # no vertical flip, depth always runs top to bottom; light blur stands in for focus/gain differences
        return T.Compose(pre + [T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomRotation(10),
                          T.RandomResizedCrop(size, scale=(0.85, 1.0)), T.ColorJitter(0.05, 0.05),
                          T.RandomApply([T.GaussianBlur(3)], p=0.2), T.ToTensor(), norm])
    return T.Compose(pre + [T.Resize((size, size)), T.ToTensor(), norm])


class USDataset(Dataset):
    def __init__(self, df, root, train, size=224, gain_norm=False, scanner_aug=False, common_res=0, robust=False):
        self.df, self.root, self.tf = df.reset_index(drop=True), root, transforms(train, size, gain_norm, scanner_aug, common_res, robust)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(f"{self.root}/{r.image_file}").convert("RGB")
        return self.tf(img), int(r.label)


if __name__ == "__main__":  # self-check
    rng = np.random.default_rng(0)
    grade = rng.integers(0, 4, 60)
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(60), 10), "image_file": "x.png",
                       "us_grade": np.repeat(grade, 10)})
    df["label"] = df.us_grade
    for a, b in split_patients(df, 5, 0):
        pass
    dev, ext = external_split(df)
    assert not set(dev.patient_id) & set(ext.patient_id)
    dark = Image.fromarray(np.where(np.arange(100)[None] > 10, np.linspace(20, 60, 100)[None], 0).repeat(100, 0).astype(np.uint8))
    bright = Image.fromarray((np.asarray(dark, np.float32) * 3).clip(0, 255).astype(np.uint8))
    a, b = (np.asarray(flatten_gain(x))[..., 0].astype(int) for x in (dark, bright))
    assert np.abs(a - b).max() <= 2 and (a[:, :11] == 0).all(), "gain not removed"
    j = np.asarray(scanner_jitter(bright.convert("RGB"), np.random.default_rng(1)))
    assert j.shape == np.asarray(bright.convert("RGB")).shape and (j[:, :4] <= 2).all(), "jitter broke the frame"
    print("dataset self-check ok; external patients:", ext.patient_id.nunique())
