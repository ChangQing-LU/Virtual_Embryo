"""Numerical functions extracted unchanged; provenance is recorded in SOURCES.json."""


OFFICIAL_BROAD = {
    **{x: "myocardium" for x in ("LV-CM", "RV-CM", "V-CM", "AVC-CM", "OFT/RV-CM", "IFT-CM", "SV-CM")},
    "aSHF": "cardiac_progenitor", "pSHF": "cardiac_progenitor", "JCF": "cardiac_progenitor",
    "Endothelium": "vascular", "Endocardium": "vascular", "BEC": "vascular",
    "Blood": "blood", "Foregut": "endoderm", "Hepatocyte": "hepatic",
    "Surface Ectoderm": "ectoderm", "Neural Tube": "neural_tube",
    "NCC": "neural_crest", "NCC-derived": "neural_crest",
    "Paraxial Mesoderm": "paraxial", "Pericardium": "serosal", "Proepicardium": "serosal",
}
