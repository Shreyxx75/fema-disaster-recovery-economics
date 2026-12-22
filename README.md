# Disaster Recovery Economics, Infrastructure Resilience, and Federal Aid Allocation

**Author:** Shrey Dahiya  
**Institution:** Touro College  
**Course:** MDAN-622 (Python for Data Analytics)

## Overview

This repository contains an end-to-end Python data engineering, statistical analysis, natural language processing (NLP), and visualization pipeline built on the Federal Emergency Management Agency's (FEMA) OpenFEMA Public Assistance datasets. The project investigates how disaster type, infrastructure damage category, regional geography, and project scope influence federal disaster recovery funding and administrative obligation timelines across the United States and its territories from 1998 to the present.

The project uses a hybrid workflow: a modular Python script (`src/fema_disaster_analytics.py`) ingests over 850,000 project-level grant records, reconciles them against multi-table relational disaster summaries, executes non-parametric hypothesis tests and heteroskedasticity-robust regression models, applies TF-IDF feature extraction to unstructured project titles, and caches plot-ready CSV tables. A companion Jupyter notebook (`notebooks/fema_visual_walkthrough-v2.ipynb`) then loads those cached outputs to render and export all 7 Plotly illustrations inline (interactive locally, or static PNG snapshots via `kaleido` for GitHub).

## Data Sources and Relational Architecture

All data is retrieved programmatically from the official OpenFEMA API (v1/v2) and cached locally in Apache Parquet format for reproducible execution:

1. **Public Assistance Funded Projects Details (v2):** 852,658 raw project-level grant records containing financial obligations, damage category codes, geographic FIPS codes, obligation timestamps, and unstructured project titles.

2. **Disaster Declarations Summaries (v2):** 70,702 county-level disaster declaration records linked via `disasterNumber` to enrich project records with incident types and declaration dates.

3. **FEMA Web Disaster Summaries (v1):** Disaster-level financial totals used as an independent external benchmark to audit aggregated project-level obligations.

### Data Quality and Financial Audit

To ensure analytical rigor, the ingestion pipeline enforces strict relational and financial safeguards:

- **Many-to-One Join Validation:** `DisasterDeclarationsSummaries` is deduplicated to the unique `disasterNumber` grain prior to merging, with `validate="many_to_one"` enforced in Pandas to prevent row multiplication.

- **Cross-Table Financial Reconciliation:** Aggregated project-level federal obligations were reconciled against `FemaWebDisasterSummaries` across 1,811 matched disasters, yielding a Pearson correlation of $r = 0.999997$.

- **De-Obligation Isolation:** 31,073 records (3.64% of the raw dataset) represent negative or zero federal obligations resulting from FEMA version adjustments and de-obligations. These rows are audited for net financial totals ($285.98B net obligated) and isolated from the positive-obligation analytical frame (821,135 clean project records totaling $286.45B in gross federal obligations).

- **Geospatial Standardization:** Two-digit state FIPS and three-digit county FIPS codes are zero-padded and validated into 5-digit county identifiers for U.S. choropleth mapping, and states/territories are mapped to official FEMA Regions 1 through 10.

## Research Questions and Key Findings

### 1. Funding Distribution by Damage Category (RQ1)

- **Question:** How does federal obligated funding vary across FEMA infrastructure damage categories (Categories A through G and Z), and how have these proportions shifted over the last two decades?

- **Key Result:** **Category B (Emergency Protective Measures)** accounts for the largest share of federal Public Assistance funding at **45.84%** of total obligated dollars, reflecting major spikes during large-scale emergency responses and disaster declarations.

### 2. Disaster Type and Regional Cost-Share Disparities (RQ2)

- **Question:** Which disaster types generate the highest per-project recovery costs, and are there statistically significant differences in federal cost-share percentages across FEMA regions?

- **Methodology:** Because project funding exhibits extreme right-skewness, non-parametric Kruskal-Wallis H-tests and pairwise Mann-Whitney U tests with Holm-Bonferroni correction were used instead of parametric ANOVA.

- **Key Results:**
  - **Per-Project Cost by Incident Type:** Significant differences exist across disaster types ($H = 18,598.92$, $p < 0.001$), with **Hurricanes** generating the highest median per-project federal obligation at **$14,832.90**.
  - **Regional Cost-Share Disparities:** Federal cost-share percentages vary significantly across FEMA Regions 1 through 10 ($H = 38,552.92$, $p < 0.001$), driven by statutory cost-share escalations (above the standard 75% federal match) during catastrophic regional events.

### 3. Unstructured Project Scope and Funding Outliers (RQ3)

- **Question:** Using NLP on unstructured project titles, which specific keywords are most strongly associated with high-cost recovery projects and top-5% funding outliers?

- **Methodology:** A TF-IDF vectorizer (unigrams and bigrams, domain-specific stopword filtering) was fit on a 250,000-project sample and paired with Ridge regression on `log(1 + federalShareObligated)` and balanced Logistic Regression predicting top-5% mega-project outliers (threshold: **$489,030.77**).

- **Key Results:** Project title text alone explains **22.77%** of the variance in log-transformed project costs ($R^2 = 0.2277$). The top five keywords associated with high-cost projects are `faast`, `ssm`, `expedited`, `sca`, and `rapid`, highlighting that accelerated funding tracks and specialized administrative programs strongly signal high-dollar obligations.

### 4. Declaration-to-Obligation Lag and Cost-Tier Classification (RQ4)

- **Question:** How much time elapses between a disaster declaration and project fund obligation, what factors drive administrative bottlenecks, and can project cost tiers be predicted from disaster metadata?

- **Methodology:** Ordinary Least Squares (OLS) regression with heteroskedasticity-robust (`HC3`) standard errors on `log(1 + obligation_lag_days)`, alongside a `HistGradientBoostingClassifier` predicting four project cost tiers (Small, Medium, Large, Mega).

- **Key Results:**
  - **Obligation Timelines:** The overall median declaration-to-obligation lag is **167.0 days**, with the 90th percentile reaching **629.0 days**.
  - **Bottleneck Drivers:** The HC3-robust OLS model explains **43.89%** of the variance in log-transformed obligation lag ($R^2 = 0.4389$). Project size is a primary driver (`log_amount` coefficient = `0.1441`), confirming that larger, more complex infrastructure projects experience longer administrative review cycles.
  - **Cost-Tier Classification:** The gradient boosting classifier achieved a **Macro ROC-AUC of 0.7880** and a **Macro-F1 of 0.3694** across the four cost tiers using only disaster metadata and lag features.

## Repository Structure

```text
fema-disaster-recovery-economics/
├── README.md
├── requirements.txt
├── data/                                        # Cached OpenFEMA Parquet files & US GeoJSON (gitignored)
├── notebooks/
│   └── fema_visual_walkthrough-v2.ipynb         # Inline visual walkthrough & PNG chart exporter
├── outputs/
│   ├── summary_metrics.json                     # Reproducible statistical & audit outputs
│   ├── figures/                                 # Static PNG charts exported from the notebook
│   │   ├── fig1_rq1_category_trends.png         # Two-decade funding share stacked area chart
│   │   ├── fig2_funding_treemap.png             # Incident -> Damage Category drill-down treemap
│   │   ├── fig3_county_funding_choropleth.png   # U.S. county-level federal aid density map
│   │   ├── fig4_rq2_cost_by_disaster_type.png   # Log-scale per-project cost box plots
│   │   ├── fig5_rq2_regional_cost_share.png     # FEMA Region >75% cost-share bar chart
│   │   ├── fig6_rq3_nlp_cost_keywords.png       # Top 20 TF-IDF high-cost keywords
│   │   └── fig7_rq4_obligation_lag.png          # Median obligation lag by incident & size
│   └── tables/                                  # Exported CSV summaries, plot data & classification report
└── src/
    └── fema_disaster_analytics.py               # Modular analytics pipeline & reusable Plotly figure builders
```

## Installation and Usage

### Prerequisites

- Python 3.10+
- Recommended: 8GB+ RAM for full 850k-row Parquet processing
- `kaleido` and `jupyterlab` (included in `requirements.txt`) for running the notebook and exporting static PNG charts

### Setup

```bash
git clone [https://github.com/Shreyxx75/fema-disaster-recovery-economics.git](https://github.com/Shreyxx75/fema-disaster-recovery-economics.git)
cd fema-disaster-recovery-economics
pip install -r requirements.txt
```

### Step 1: Run the Analytics Pipeline

To run a fast verification test on a 50,000-record sample:

```bash
python src/fema_disaster_analytics.py --sample 50000
```

To stream the full 850,000+ record OpenFEMA archive and regenerate all statistical summaries, models, and plot-ready CSV tables:

```bash
python src/fema_disaster_analytics.py
```

To force a fresh download from OpenFEMA instead of using the local Parquet cache:

```bash
python src/fema_disaster_analytics.py --refresh
```

### Step 2: Render and Export Illustrations in Jupyter

Open `notebooks/fema_visual_walkthrough-v2.ipynb` in **VS Code** (with the Jupyter extension) or launch JupyterLab from the project root:

```bash
jupyter lab
```

Run all cells to inspect every table and generate all 7 figures directly from the cached outputs in `outputs/`. In the top setup cell, you can toggle:

- `RENDER_MODE = "png"` for GitHub-safe static previews (recommended before committing), or `"interactive"` for local hover/zoom exploration.
- `SAVE_PNG_SNAPSHOTS = True` to export high-resolution PNG snapshots into `outputs/figures/`.

## AI-Assisted Development Workflow

In accordance with MDAN-622 project guidelines, **Gemini**, **GitHub Copilot**, and **VS Code Copilot Agent Mode** were used iteratively across the development lifecycle alongside human-in-the-loop verification:

- **AI Chat & Coding Agent Roles:** **Gemini** supported architecture planning, statistical method selection, documentation, and structuring the hybrid `.py` + interactive Jupyter notebook (`notebooks/fema_visual_walkthrough-v2.ipynb`) workflow. **GitHub Copilot** and **VS Code Copilot Agent Mode** handled inline Python scaffolding, multi-file refactoring, and environment/terminal debugging inside VS Code.
- **Expanded Python Library Stack:** Accelerated integration of libraries beyond core course basics, including `requests` (streaming with retry logic), `pyarrow` (Parquet caching), `tqdm`, interactive `plotly` GeoJSON choropleths with `kaleido` static PNG export, `statsmodels` (`HC3` robust standard errors, Holm-Bonferroni `multipletests`), and `scikit-learn` (`TfidfVectorizer`, `ColumnTransformer`, `HistGradientBoostingClassifier`).
- **Human Domain Verification:** Diagnosed OpenFEMA API gateway timeouts (`WinError 10054`) and pivoted to static bulk Parquet endpoints with atomic `.tmp` writes; enforced `validate="many_to_one"` to prevent join fan-out; isolated and audited 31,073 negative de-obligations rather than dropping them; reconciled totals against `FemaWebDisasterSummaries` ($r = 0.999997$); corrected alphabetical FEMA region sorting (`Region 10` next to `Region 1`) in AI-drafted chart code; and selected non-parametric (`Kruskal-Wallis`, `Mann-Whitney U`) and `HC3`-robust methods for skewed distributions.

## Data Attribution

This product uses the Federal Emergency Management Agency's OpenFEMA API, but is not endorsed by FEMA. The Federal Government or FEMA cannot vouch for the data or analyses derived from these data after retrieval from the Agency's website(s).
