"""Marker gene sets by Xenium section and panel, and Orion markers."""

SECTIONS = ("section3_v1", "section2_v1", "section1_prime5k")

VESSEL_IDENTIFICATION = {
    "blood_endothelial": {
        "section3_v1": ["PECAM1", "VWF", "CD34", "EGFL7", "RAMP2", "CLEC14A", "SOX17", "SOX18", "ERG", "ACKR1"],
        "section2_v1": ["VWF", "CD34", "RAMP2", "ACKR1", "KDR", "CLDN5", "PLVAP"],
        "section1_prime5k": ["PECAM1", "CD34", "EGFL7", "CLEC14A", "SOX17", "SOX18", "ERG", "CDH5", "KDR", "CLDN5", "PLVAP"]},
    "mural": {
        "section3_v1": ["ACTA2", "MYH11", "PDGFRB", "DES", "CNN1"],
        "section2_v1": ["MYH11", "PDGFRB", "DES", "CNN1", "RGS5"],
        "section1_prime5k": ["PDGFRB", "RGS5", "NOTCH3"]},
    "epithelial": {
        "section3_v1": ["EPCAM", "KRT7"], "section2_v1": ["EPCAM", "KRT7"], "section1_prime5k": ["EPCAM"]},
}

VESSEL_WALL = {
    "pan_endothelial": {
        "section3_v1": ["PECAM1", "VWF", "CD34", "EGFL7", "RAMP2", "CLEC14A", "SOX17", "SOX18", "ERG"],
        "section2_v1": ["VWF", "CD34", "RAMP2", "KDR", "CLDN5", "PLVAP"],
        "section1_prime5k": ["PECAM1", "CD34", "EGFL7", "CLEC14A", "SOX17", "SOX18", "ERG", "CDH5", "KDR", "CLDN5", "PLVAP"]},
    "alveolar_capillary": {
        "section3_v1": ["CA4", "EDNRB", "IL7R"], "section2_v1": ["CA4", "FCN3", "IL7R"],
        "section1_prime5k": ["CA4", "EDNRB", "HPGD", "SOSTDC1", "TBX2", "APLNR"]},
    "venous": {
        "section3_v1": ["ACKR1", "SELE"], "section2_v1": ["ACKR1", "SELE", "SELP"], "section1_prime5k": ["SELE", "SELP", "VCAM1"]},
    "arterial": {
        "section3_v1": ["BMX"], "section2_v1": ["GJA5", "BMX"], "section1_prime5k": ["GJA5", "HEY1"]},
    "lymphatic": {
        "section3_v1": ["PROX1", "LYVE1", "PDPN", "MMRN1"], "section2_v1": ["PROX1", "LYVE1", "PDPN", "MMRN1"],
        "section1_prime5k": ["PROX1", "PDPN", "FLT4"]},
    "tip_like": {
        "section3_v1": ["ANGPT2"], "section2_v1": [],
        "section1_prime5k": ["ESM1", "ANGPT2", "APLN", "PGF", "INSR", "COL4A1", "COL4A2"]},
    "mural": {
        "section3_v1": ["PDGFRB", "ACTA2", "MYH11", "DES", "CNN1"],
        "section2_v1": ["PDGFRB", "RGS5", "MYH11", "DES", "CNN1", "CSPG4"],
        "section1_prime5k": ["PDGFRB", "RGS5", "NOTCH3", "CSPG4", "MCAM", "KCNJ8"]},
}

AROUND_VESSELS = {
    "tumor_epithelium": {
        "section3_v1": ["EPCAM", "KRT7"], "section2_v1": ["EPCAM", "KRT7", "MUC1"], "section1_prime5k": ["EPCAM", "MUC1"]},
    "immune": {
        "section3_v1": ["PTPRC", "CD3E", "CD8A", "CD68", "MS4A1"], "section2_v1": ["CD3E", "CD8A", "CD68", "MS4A1"],
        "section1_prime5k": ["CD3E", "CD8A", "CD68", "MS4A1"]},
    "alveolar_epithelium": {
        "section3_v1": ["AGER", "LAMP3"], "section2_v1": ["AGER"], "section1_prime5k": ["AGER", "LAMP3"]},
    "fibroblast_matrix": {"section3_v1": [], "section2_v1": [], "section1_prime5k": ["FAP", "POSTN"]},
    "hypoxia": {
        "section3_v1": [], "section2_v1": ["SLC2A1"],
        "section1_prime5k": ["CA9", "SLC2A1", "ADM", "NDRG1", "BNIP3", "PGK1", "LDHA", "P4HA1"]},
    "angiogenesis_vegf": {
        "section3_v1": ["ANGPT2"], "section2_v1": [],
        "section1_prime5k": ["VEGFA", "ESM1", "ANGPT2", "PGF", "APLN", "INSR", "COL4A1", "COL4A2"]},
}

ORION = {"tumor_epithelium": ["Pan-CK", "E-cadherin"], "immune": ["CD45"],
         "subsets": ["CD3e", "CD8a", "CD4", "FOXP3", "CD20", "CD68", "CD163", "CD45RO", "PD-1"],
         "endothelial": ["CD31"]}


def genes(table, name, section):
    return table[name][section]
