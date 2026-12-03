"""Tumor region model: frozen UNI encoder + MLP head, tumor probability per 512 px tile.

python tumor_model.py train --uni pytorch_model.bin --tiles tiles.csv --out head.pt      (tiles.csv: path,label)
python tumor_model.py predict --uni pytorch_model.bin --head head.pt --slide S.svs --out S.npy
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "01_preprocessing")]
from params import TILE_PX, TUMOR  # noqa: E402
from slide import Slide  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREP = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                  T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def uni_encoder(weights):
    enc = timm.create_model("vit_large_patch16_224", init_values=1e-5, num_classes=0)
    enc.load_state_dict(torch.load(weights, map_location="cpu"))
    return enc.eval().requires_grad_(False).to(DEVICE)


def mlp_head(dim=1024):
    return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))


@torch.no_grad()
def embed(encoder, images, batch=64):
    out = [encoder(torch.stack([PREP(im) for im in images[i:i + batch]]).to(DEVICE)).cpu()
           for i in range(0, len(images), batch)]
    return torch.cat(out)


def train_head(emb, y):
    head = mlp_head(emb.shape[1]).to(DEVICE)
    emb, y = emb.to(DEVICE), y.float().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=TUMOR["lr"], weight_decay=TUMOR["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum().clamp(min=1))   # class balance
    for _ in range(TUMOR["epochs"]):
        head.train()
        for idx in torch.randperm(len(y), device=DEVICE).split(TUMOR["batch_size"]):
            opt.zero_grad()
            loss_fn(head(emb[idx]).squeeze(1), y[idx]).backward()
            opt.step()
    return head.eval()


@torch.no_grad()
def tumor_map(encoder, head, slide):
    nx, ny = slide.size[0] // TILE_PX, slide.size[1] // TILE_PX
    prob = np.zeros((ny, nx), np.float32)
    for iy in range(ny):
        row = [Image.fromarray(slide.read(ix * TILE_PX, iy * TILE_PX, TILE_PX, TILE_PX)) for ix in range(nx)]
        prob[iy] = torch.sigmoid(head(embed(encoder, row).to(DEVICE))).squeeze(1).cpu().numpy()
    return prob


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--uni", required=True)
    ap.add_argument("--tiles")
    ap.add_argument("--head")
    ap.add_argument("--slide")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    enc = uni_encoder(a.uni)
    if a.mode == "train":
        t = pd.read_csv(a.tiles)
        emb = embed(enc, [Image.open(p).convert("RGB") for p in t.path])
        torch.save(train_head(emb, torch.tensor(t.label.values)).state_dict(), a.out)
    else:
        head = mlp_head().to(DEVICE)
        head.load_state_dict(torch.load(a.head, map_location=DEVICE))
        np.save(a.out, tumor_map(enc, head.eval(), Slide(a.slide)))
