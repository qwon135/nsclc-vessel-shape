# Tumor vessel shape on routine H&E histology and recurrence in NSCLC

Code for vessel segmentation on H&E whole-slide images, vessel shape measurement in the tumor region, and survival analysis.

| Folder | |
|---|---|
| `01_preprocessing` | slide reading at 0.5 µm per pixel |
| `02_vessel_segmentation` | SegFormer training and whole-slide inference; `data/` example patches from TCGA (H&E and vessel mask) |
| `03_tumor_region` | UNI-based tumor region model and analysis region |
| `04_vessel_measurements` | elongation, irregularity, concavity, diameter, vessel density; agreement with pathologist outlines |
| `05_molecular_assessment` | comparison with Xenium and Orion data |
| `06_survival_analysis` | Cox, Kaplan–Meier, TCGA |

Settings are in `params.py`.

## Usage

```bash
pip install -r requirements.txt

# The included TCGA patches are provided for demonstration only and were not used for model development.
python 02_vessel_segmentation/train.py --base_config segformer_mit-b5.py --data_root 02_vessel_segmentation/data --work_dir work

python 02_vessel_segmentation/infer.py --slide S.svs --config segformer.py --checkpoint vessel.pth --out vessels/S.geojson
python 03_tumor_region/tumor_model.py predict --uni pytorch_model.bin --head head.pt --slide S.svs --out tumor/S.npy
python 04_vessel_measurements/patient_measurements.py --vessels vessels --tumor tumor --out measurements.csv

python 06_survival_analysis/cox_models.py --table patients.csv --out results
python 06_survival_analysis/supporting_analyses.py --table patients.csv --out results
python 06_survival_analysis/km_and_tcga.py --table patients.csv --tcga tcga.csv --out results
```

UNI weights: https://huggingface.co/MahmoodLab/UNI
