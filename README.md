# From Econometrics to Machine Learning: Predicting Urban Service Delivery Across Ghana's 260 Districts

> **Companion code** for the Towards Data Science article:  
> *"From Econometrics to Machine Learning: Predicting Urban Service Delivery Across Ghana's 260 Districts"*  
> by Mark Zingbagba · Ghana Urban Observatory, Expertise France / AFD Group · December 2026

---

## Overview

This repository contains the full Python pipeline for predicting composite service delivery across Ghana's 260 Metropolitan, Municipal, and District Assemblies (MMDAs) using the 2021 Population and Housing Census. The analysis spans nine ML models, SHAP-based interpretation, spatial cross-validation, and Double/Debiased Machine Learning (DML) for causal inference.

**Key results:**
- XGBoost achieves R² = 0.83 on standard CV, versus R² = 0.75 for OLS baseline
- Spatial CV reveals OLS generalises at R² = 0.31 versus Random Forest at R² = 0.65
- DML confirms spatial segregation causally reduces service delivery by 3.6–7.1 percentage points per standard deviation

---

## Repository Structure

```
├── urban_service_ml_v2_medium_tds.ipynb   # Main analysis notebook
├── requirements.txt                        # Python dependencies
├── results/
│   ├── figures/                            # All 9 output figures (PNG)
│   ├── model_comparison_results.csv        # Standard CV results
│   ├── spatial_cv_results.csv              # Spatial CV results
│   ├── progressive_specifications.csv      # M1–M5 progressive specs
│   ├── shap_importance.csv                 # SHAP feature importance
│   └── dml_causal_results.csv              # DML causal estimates
└── data/                                   # (not included — see Data section below)
    ├── part_1_data_final.csv               # 108 urban districts
    └── part_2_data.csv                     # 260 all districts
```

---

## Data

### Source

All data derive from the **2021 Ghana Population and Housing Census (PHC 2021)**, conducted by the Ghana Statistical Service (GSS).

> Ghana Statistical Service (2021). *2021 Population and Housing Census: General Report.* Accra: GSS.  
> Available at: [https://statsghana.gov.gh](https://statsghana.gov.gh)

### How to Obtain the Data

**Step 1 — Request access to the microdata:**  
The 2021 PHC 10% anonymised sample microdata is available from GSS through their microdata portal. Navigate to:  
`https://statsghana.gov.gh → Data → Microdata Library → Population and Housing Census 2021`

Registration is required. Access is typically granted for research purposes within a few days.

**Step 2 — Download district boundary shapefiles:**  
Ghana's 2020 district demarcation shapefiles (261 MMDAs) are available from:  
- GSS: [https://statsghana.gov.gh](https://statsghana.gov.gh) → Geospatial Data  
- GADM: [https://gadm.org/download_country.html](https://gadm.org/download_country.html) — select Ghana, Level 2

**Step 3 — Construct the analysis datasets:**  
The two CSV files used in this notebook (`part_1_data_final.csv` and `part_2_data.csv`) are district-level aggregates constructed from the PHC microdata. They are not raw census files — they have already been processed, feature-engineered, and aggregated to the MMDA level.

The key variables constructed include:
- **CSDI** (Composite Service Delivery Index): weighted PCA composite of seven domain scores (water, sanitation, electricity, education, healthcare, finance, security)
- **CSSI** (Composite Spatial Segregation Index): constructed from enumeration-area-level data using dissimilarity, entropy, and isolation measures
- **CSPI** (Composite Spatial Polarisation Index): companion polarisation measure
- **76 district-level predictors** spanning demographics, education, housing, economy, and geography

The data construction pipeline (PHC microdata → district aggregates) is part of a separate repository for the companion academic paper. If you need the pre-processed district-level CSVs directly for reproducibility purposes, please contact the author (see below).

### Variable Dictionary

| Variable | Description | Source |
|---|---|---|
| `csdi_weighted` | Composite Service Delivery Index (PCA-weighted) | PHC 2021 |
| `cssi` | Composite Spatial Segregation Index (standardised) | PHC 2021, EA-level |
| `cspi_pca_core` | Composite Spatial Polarisation Index (PCA) | PHC 2021, EA-level |
| `mean_educ_years` | Mean years of schooling, adults 15+ | PHC 2021 |
| `educ_gini` | Gini coefficient of education distribution | PHC 2021 |
| `pct_under_15` | Share of population under 15 | PHC 2021 |
| `pct_urban` | Urban population share (GSS definition) | PHC 2021 |
| `elev_mean` | Mean district elevation (metres) | SRTM 30m via GEE |
| `elev_min` | Minimum elevation | SRTM 30m via GEE |
| `region_*` | Region fixed effects (16 regions) | GSS admin boundaries |

For the full variable dictionary (76 features), see Section 3 of the notebook.

---

## Installation

### Requirements

Python 3.10+ is recommended. The analysis was developed on Python 3.12.

```bash
git clone https://github.com/<your-username>/urban-service-ml
cd urban-service-ml
pip install -r requirements.txt
```

### Key dependencies

| Package | Version | Purpose |
|---|---|---|
| scikit-learn | 1.6.1 | ML pipeline, CV, preprocessing |
| xgboost | 3.2.0 | Gradient boosted trees |
| lightgbm | 4.6.0 | LightGBM |
| shap | 0.51.0 | SHAP interpretation |
| econml | 0.16.0 | Double/Debiased ML |
| statsmodels | 0.14.6 | OLS, HC1 standard errors |
| geopandas | — | Spatial operations (optional) |

> **Note on `econml`:** Microsoft's `econml` library is used for the DML implementation in Section 8. It requires a compatible version of `scikit-learn`. If you encounter dependency conflicts, create a fresh virtual environment before installing from `requirements.txt`.

---

## Running the Notebook

### Before you run

1. Place your two data files in the same directory as the notebook (or update the paths in **Cell 0.3**):
   ```python
   PATH_PART1 = Path("part_1_data_final.csv")   # 108 urban districts
   PATH_PART2 = Path("part_2_data.csv")          # 260 all districts
   ```

2. Run **Cell 0.1** first to verify your environment (Python version, GPU availability).

3. Run **Cell 0.2** to check all package imports resolve correctly.

4. Then run sequentially, or use **Kernel → Restart & Run All**.

### Runtime

On a standard laptop (no GPU): approximately 10–15 minutes end-to-end.  
The bottleneck is Section 4 (repeated cross-validation across 9 models × 50 folds).

GPU acceleration is used automatically by XGBoost and LightGBM if CUDA is available, reducing runtime to under 5 minutes.

---

## Notebook Sections

| Section | Content |
|---|---|
| **0** | Environment setup, GPU check, imports, data paths |
| **1** | Data loading and audit |
| **2** | Exploratory data analysis — distributions, correlations, domain profiles |
| **3** | Feature engineering with leakage prevention |
| **4** | Nine-model horse race — standard CV + spatial CV + SHAP |
| **5** | Progressive specifications M1→M5 (mirrors the companion academic paper) |
| **6** | Results summary tables |
| **7** | Key findings and interpretation |
| **8** | Causal inference via Double/Debiased Machine Learning |
| **9** | Output inventory |

---

## Reproducing the Article Figures

All nine figures are saved automatically to `results/figures/` when you run the notebook. They correspond to the article figures as follows:

| File | Article Figure |
|---|---|
| `01_target_distributions.png` | Figure 1 — CSDI and CSSI distributions |
| `02_cssi_csdi_relationship.png` | Figure 1 — Segregation vs. service delivery scatter |
| `03_correlation_heatmap.png` | Figure 3 — Key variable correlations |
| `04_service_domain_profiles.png` | Figure 2 — Service delivery domain profiles |
| `05_model_comparison.png` | Figure 4 — Standard CV and spatial CV comparison |
| `06_shap_summary.png` | Figure 6 — SHAP feature importance |
| `07_shap_cssi_dependence.png` | Figure 7 — SHAP dependence plot (CSSI) |
| `08_progressive_specifications.png` | Figure 5 — Progressive specifications OLS vs ML |
| `09_dml_comparison.png` | Figure 8 — DML causal estimates |

---

## Citation

If you use this code or methodology in your own work, please cite:

**Article:**
> Zingbagba, M. (2026). *From Econometrics to Machine Learning: Predicting Urban Service Delivery Across Ghana's 260 Districts.* Towards Data Science, Medium.

**Companion academic paper (spatial segregation and service delivery):**
> Zingbagba, M. & Ayitio, J. (forthcoming). *Spatial Segregation and Urban Service Delivery in Ghana: Evidence from Double/Debiased Machine Learning.* World Development. *(under review)*

**Data:**
> Ghana Statistical Service (2021). *2021 Population and Housing Census.* Accra: GSS. [https://statsghana.gov.gh](https://statsghana.gov.gh)

---

## Contact

**Mark Zingbagba**  
Data Scientist & Lead Quantitative Researcher  
Ghana Urban Observatory · Expertise France / AFD Group  
Accra, Ghana

For data access requests, methodology questions, or collaboration enquiries, please open a GitHub issue or reach out via the contact details on the article page.

---

## Licence

Code: MIT Licence  
Data: Subject to Ghana Statistical Service data access terms — see [https://statsghana.gov.gh](https://statsghana.gov.gh) for the GSS Microdata Policy.

---

*Ghana Urban Observatory · Urban Service Access Predictor · December 2026*
