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
    for tr, te in sgkf.split(df, df["label"], df["patient_id"]):
        a, b = df.iloc[tr], df.iloc[te]
        assert not set(a.patient_id) & set(b.patient_id), "patient leakage"
        yield a, b


def external_split(df, frac=0.2, seed=0):
    """Hold out ~frac of patients as the external test set -> (dev_df, ext_df)."""
    dev, ext = next(split_patients(df, round(1 / frac), seed))
    return dev, ext


def transforms(train, size):
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # ImageNet stats (pretrained backbones)
    if train:  # proposal 4.3: flip, small rotation, brightness/contrast, slight zoom
        # brightness/contrast kept to ±5%: liver echogenicity is what separates the grades;
        # no vertical flip, depth always runs top to bottom; light blur stands in for focus/gain differences
        return T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.RandomRotation(10),
                          T.RandomResizedCrop(size, scale=(0.85, 1.0)), T.ColorJitter(0.05, 0.05),
                          T.RandomApply([T.GaussianBlur(3)], p=0.2), T.ToTensor(), norm])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


class USDataset(Dataset):
    def __init__(self, df, root, train, size=224):
        self.df, self.root, self.tf = df.reset_index(drop=True), root, transforms(train, size)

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
    print("dataset self-check ok; external patients:", ext.patient_id.nunique())
