"""Analysis settings."""

MPP = 0.5                      # um per pixel (20x-equivalent)

# vessel segmentation
SEG = dict(lr=6e-5, lr_finetune=6e-6, weight_decay=0.01, batch_size=6, iterations=30_000, val_fraction=0.2)

# tumor region
TILE_PX = 512
TUMOR = dict(lr=1e-3, weight_decay=1e-4, batch_size=512, epochs=300, threshold=0.5)
INNER_QUANTILE = 0.5           # within-slide median distance to the tumor boundary

# measurement agreement
MATCH_IOU = 0.5
SHIFT_UM = 1.0

# molecular assessment
TOP_MARKER_FRACTION = 0.05
LYMPH_ZONE_UM = 4
LYMPH_MIN_TRANSCRIPTS = 2
PERIVASCULAR_UM = (15, 30, 50)
WALL_UM = 10
RING_UM = (10, 30)
PSEUDOCOUNT = 0.5

# survival analysis
HORIZON_MONTHS = 60
FOLLOW_UP_INTERVALS = [(0, 12), (12, 24), (24, 60)]
CLINICAL = ["age", "sex", "histology", "stage", "egfr", "adjuvant", "smoking", "resection_extent"]
REFERENCE = dict(sex="female", histology="adenocarcinoma", stage="I", egfr="wild type", adjuvant="no",
                 smoking="never", resection_extent="lobectomy or more extensive")
TCGA_COVARIATES = ["age", "sex", "stage", "histology"]
TCGA_MIN_SITE_SLIDES = 10
N_BOOT = 1000
