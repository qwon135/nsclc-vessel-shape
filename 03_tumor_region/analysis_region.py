"""Analysis region: tumor tiles at or above the within-slide median distance to the tumor boundary."""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from params import INNER_QUANTILE, MPP, TILE_PX, TUMOR  # noqa: E402


def tumor_tiles(prob):
    return np.nan_to_num(prob) >= TUMOR["threshold"]


def analysis_region(tumor):
    if not tumor.any():
        return tumor
    dist = ndi.distance_transform_edt(tumor)
    return tumor & (dist >= np.quantile(dist[tumor], INNER_QUANTILE))


def region_area_mm2(region):
    return float(region.sum() * (TILE_PX * MPP / 1000) ** 2)


def in_region(region, x, y):
    iy, ix = int(y // TILE_PX), int(x // TILE_PX)
    return 0 <= iy < region.shape[0] and 0 <= ix < region.shape[1] and bool(region[iy, ix])
