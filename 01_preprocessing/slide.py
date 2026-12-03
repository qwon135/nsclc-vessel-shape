"""Whole-slide image access at 0.5 um per pixel."""
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import MPP  # noqa: E402


class Slide:
    def __init__(self, path, mpp=MPP):
        self.osr = openslide.OpenSlide(str(path))
        self.native = float(self.osr.properties[openslide.PROPERTY_NAME_MPP_X])
        self.factor = mpp / self.native                              # level-0 pixels per output pixel
        self.level = self.osr.get_best_level_for_downsample(self.factor)
        self.level_ds = self.osr.level_downsamples[self.level]
        w0, h0 = self.osr.dimensions
        self.size = (int(w0 / self.factor), int(h0 / self.factor))   # (width, height) at mpp

    def read(self, x, y, w, h):
        """RGB region of w x h pixels whose top-left corner is (x, y), in output pixels."""
        s = self.factor / self.level_ds
        region = self.osr.read_region((int(x * self.factor), int(y * self.factor)), self.level,
                                      (max(1, round(w * s)), max(1, round(h * s))))
        return cv2.resize(np.asarray(region.convert("RGB")), (w, h), interpolation=cv2.INTER_AREA)
