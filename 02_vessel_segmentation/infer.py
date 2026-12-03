"""Segment vessels on a whole slide and save the vessel outlines (GeoJSON, pixels at 0.5 um).

python infer.py --slide S.svs --config cfg.py --checkpoint best_mIoU.pth --out S.geojson [--prob S_prob.npy]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from mmseg.apis import inference_model, init_model

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "01_preprocessing")]
from slide import Slide  # noqa: E402


def vessel_maps(model, slide):
    """Tiles of the model input size; vessel probability (softmax, class 1) and vessel mask (predicted class 1)."""
    w, h = slide.size
    ph, pw = model.cfg.crop_size
    prob, mask = np.zeros((h, w), np.float16), np.zeros((h, w), np.uint8)
    for y in range(0, h, ph):
        for x in range(0, w, pw):
            img = cv2.cvtColor(slide.read(x, y, pw, ph), cv2.COLOR_RGB2BGR)
            r = inference_model(model, img)
            prob[y:y + ph, x:x + pw] = r.seg_logits.data.softmax(0)[1].cpu().numpy()[:h - y, :w - x]
            mask[y:y + ph, x:x + pw] = r.pred_sem_seg.data[0].cpu().numpy().astype(np.uint8)[:h - y, :w - x]
    return prob, mask


def outlines(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :] for c in contours if cv2.contourArea(c) > 0]


def to_geojson(contours):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [c.tolist() + [c[0].tolist()]]}} for c in contours]}


def dice(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    return 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prob", help="optional .npy for the vessel probability map")
    a = ap.parse_args()
    model = init_model(a.config, a.checkpoint)
    prob, mask = vessel_maps(model, Slide(a.slide))
    if a.prob:
        np.save(a.prob, prob)
    Path(a.out).write_text(json.dumps(to_geojson(outlines(mask))))
