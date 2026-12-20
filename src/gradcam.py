"""python src/gradcam.py configs/smoke.yaml   (needs results/<name>/final/model.pt from train.py --final)"""
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import dataset as D, models as M


def target_layer(model):
    for attr in ("layer4", "blocks", "features"):  # resnet / efficientnet / densenet in timm
        if hasattr(model, attr):
            return getattr(model, attr)[-1]
    raise ValueError("add the last conv block for this backbone")


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path("results") / cfg["name"] / "final"
    model = M.build(cfg["model"], False, len(D.CLASSES), cfg["drop"])
    model.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    _, ext = D.external_split(D.load_table(cfg["csv"]), cfg["external_frac"], cfg["seed"])
    sample = ext.groupby("label").head(cfg["gradcam_n"]).reset_index(drop=True)  # a few per class
    ds = D.USDataset(sample, cfg["img_root"], False, cfg["size"], cfg.get("gain_norm", False), False, cfg.get("common_res", 0))
    (out / "gradcam").mkdir(exist_ok=True)
    with GradCAM(model=model, target_layers=[target_layer(model)]) as cam:
        for i, r in sample.iterrows():
            x, _ = ds[i]
            with torch.no_grad():
                pred = int(model(x[None]).argmax(1))
            rgb = np.asarray(Image.open(f"{cfg['img_root']}/{r.image_file}").convert("RGB").resize((cfg["size"],) * 2)) / 255
            vis = show_cam_on_image(rgb.astype(np.float32), cam(x[None], targets=None)[0], use_rgb=True)
            Image.fromarray(vis).save(out / "gradcam" / f"true{r.label}_pred{pred}_{r.patient_id}_{i}.png")


if __name__ == "__main__":
    main(sys.argv[1])
