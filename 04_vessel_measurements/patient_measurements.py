"""Patient-level vessel measurements in the analysis region.

python patient_measurements.py --vessels geojson_dir --tumor tumor_npy_dir --out measurements.csv
(<slide>.geojson from infer.py and <slide>.npy from tumor_model.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "03_tumor_region")]
from analysis_region import analysis_region, in_region, region_area_mm2, tumor_tiles  # noqa: E402
from vessel_shape import vessel_shape  # noqa: E402


def load_outlines(path):
    return [np.asarray(f["geometry"]["coordinates"][0][:-1], float) for f in json.loads(Path(path).read_text())["features"]]


def vessels_in_region(outlines, region):
    rows = [r for r in map(vessel_shape, outlines) if r is not None]
    return pd.DataFrame([r for r in rows if in_region(region, *r["centroid"])])


def patient_measurements(outlines, tumor_prob):
    region = analysis_region(tumor_tiles(tumor_prob))
    v = vessels_in_region(outlines, region)
    if v.empty:
        return None                                   # no tumor region or no vessel in the analysis region
    return dict(elongation=v.elongation.mean(), irregularity=v.irregularity.mean(), concavity=v.concavity.mean(),
                log_diameter=np.log(v.diameter_um.mean()), vessel_density=len(v) / region_area_mm2(region),
                n_vessels=len(v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vessels", required=True)
    ap.add_argument("--tumor", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {p.stem: patient_measurements(load_outlines(p), np.load(Path(a.tumor) / f"{p.stem}.npy"))
            for p in sorted(Path(a.vessels).glob("*.geojson"))}
    rows = {k: v for k, v in rows.items() if v is not None}
    pd.DataFrame.from_dict(rows, orient="index").rename_axis("slide").to_csv(a.out)
