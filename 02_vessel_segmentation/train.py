"""Train the SegFormer vessel segmentation model with mmsegmentation.

data_root/img/<name>.png: H&E patch; data_root/ann/<name>.png: vessel mask (255 = vessel, 0 = background);
data_root/rois.csv: name, wsi. Patches are split 8:2 by WSI.

python train.py --base_config segformer_mit-b5.py --data_root data --work_dir work
python train.py ... --work_dir work_ft --load_from work/best_mIoU.pth --finetune
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from mmengine.config import Config
from mmengine.runner import Runner

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import SEG  # noqa: E402

CLASSES = ("background", "vessel")


def train_pipeline(crop):
    return [dict(type="LoadImageFromFile"), dict(type="LoadAnnotations"),
            dict(type="RandomResize", scale=crop, ratio_range=(0.5, 2.0), keep_ratio=True),
            dict(type="RandomCrop", crop_size=crop), dict(type="RandomFlip", prob=0.5),
            dict(type="PhotoMetricDistortion"), dict(type="PackSegInputs")]


VAL_PIPELINE = [dict(type="LoadImageFromFile"), dict(type="LoadAnnotations"), dict(type="PackSegInputs")]


def binarize_masks(data_root):
    out = Path(data_root) / "ann_bin"
    out.mkdir(exist_ok=True)
    for p in (Path(data_root) / "ann").glob("*.png"):
        cv2.imwrite(str(out / p.name), (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8))


def split_by_wsi(rois, data_root, seed=0):
    wsis = rois.wsi.unique()
    rng = np.random.default_rng(seed)
    val = set(rng.choice(wsis, round(len(wsis) * SEG["val_fraction"]), replace=False))
    for name, part in (("train", rois[~rois.wsi.isin(val)]), ("val", rois[rois.wsi.isin(val)])):
        (Path(data_root) / f"{name}.txt").write_text("\n".join(part.name) + "\n")


def build_config(base_config, data_root, work_dir, load_from=None, finetune=False):
    cfg = Config.fromfile(base_config)
    cfg.work_dir, cfg.load_from = work_dir, load_from
    cfg.model.decode_head.num_classes = len(CLASSES)
    cfg.model.decode_head.loss_decode = [dict(type="CrossEntropyLoss", loss_weight=1.0),
                                         dict(type="BoundaryLoss", loss_weight=1.0)]
    for split, loader, pipeline, sampler in (("train", cfg.train_dataloader, train_pipeline(cfg.crop_size), "InfiniteSampler"),
                                             ("val", cfg.val_dataloader, VAL_PIPELINE, "DefaultSampler")):
        loader.sampler = dict(type=sampler, shuffle=split == "train")
        loader.dataset = dict(type="BaseSegDataset", data_root=data_root, ann_file=f"{split}.txt",
                              data_prefix=dict(img_path="img", seg_map_path="ann_bin"), img_suffix=".png",
                              seg_map_suffix=".png", metainfo=dict(classes=CLASSES), pipeline=pipeline)
    cfg.test_dataloader = cfg.val_dataloader
    cfg.train_dataloader.batch_size = SEG["batch_size"]
    cfg.optim_wrapper.optimizer.update(type="AdamW", lr=SEG["lr_finetune"] if finetune else SEG["lr"],
                                       weight_decay=SEG["weight_decay"])
    cfg.train_cfg.max_iters = SEG["iterations"]
    cfg.val_evaluator = cfg.test_evaluator = dict(type="IoUMetric", iou_metrics=["mIoU", "mDice"])
    cfg.default_hooks.checkpoint.update(save_best="mIoU", rule="greater")
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_config", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--load_from")
    ap.add_argument("--finetune", action="store_true")
    a = ap.parse_args()
    binarize_masks(a.data_root)
    split_by_wsi(pd.read_csv(Path(a.data_root) / "rois.csv"), a.data_root)
    Runner.from_cfg(build_config(a.base_config, a.data_root, a.work_dir, a.load_from, a.finetune)).train()
