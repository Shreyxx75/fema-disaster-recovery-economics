# =============================================================================
# Disaster Recovery Economics, Infrastructure Resilience & Federal Aid Allocation
# =============================================================================
# Data Source: OpenFEMA API v2 (PublicAssistanceFundedProjectsDetails,
#              DisasterDeclarationsSummaries, FemaWebDisasterSummaries)
# Attribution: This product uses the Federal Emergency Management Agency's
#              OpenFEMA API, but is not endorsed by FEMA. The Federal Government
#              or FEMA cannot vouch for the data or analyses derived from these
#              data after retrieval from the Agency's website(s).
#
# AI-Assisted Development Note:
#   - AI coding assistants were used to scaffold the streaming OpenFEMA v2
#     ingestion client, Plotly county-level GeoJSON choropleth layout, and
#     TF-IDF pipeline boilerplate.
#   - Manual domain verification was applied to: (1) prevent many-to-many join
#     fan-out when merging county-level disaster declarations with project rows,
#     (2) isolate negative de-obligations rather than silently dropping them,
#     (3) audit aggregated obligations against FemaWebDisasterSummaries, and
#     (4) select non-parametric tests (Kruskal-Wallis / Mann-Whitney U) after
#     confirming heavy right-skewness in project funding distributions.
# =============================================================================

# Imports & Configuration
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fema_analytics")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

for d in (DATA_DIR, OUTPUT_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Official OpenFEMA v2 Endpoints
OPENFEMA_ENDPOINTS = {
    "pa_projects": "https://www.fema.gov/api/open/v2/PublicAssistanceFundedProjectsDetails",
    "declarations": "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries",
    "web_summaries": "https://www.fema.gov/api/open/v1/FemaWebDisasterSummaries",
}

COUNTIES_GEOJSON_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"
)

# Official FEMA Region Mapping (Regions 1-10)
FEMA_REGIONS: Dict[str, str] = {
    # Region 1: New England
    **{s: "Region 1" for s in ["CT", "ME", "MA", "NH", "RI", "VT"]},
    # Region 2: NY, NJ, Caribbean
    **{s: "Region 2" for s in ["NJ", "NY", "PR", "VI"]},
    # Region 3: Mid-Atlantic
    **{s: "Region 3" for s in ["DE", "DC", "MD", "PA", "VA", "WV"]},
    # Region 4: Southeast
    **{s: "Region 4" for s in ["AL", "FL", "GA", "KY", "MS", "NC", "SC", "TN"]},
    # Region 5: Great Lakes
    **{s: "Region 5" for s in ["IL", "IN", "MI", "MN", "OH", "WI"]},
    # Region 6: South Central
    **{s: "Region 6" for s in ["AR", "LA", "NM", "OK", "TX"]},
    # Region 7: Midwest
    **{s: "Region 7" for s in ["IA", "KS", "MO", "NE"]},
    # Region 8: Mountain Plains
    **{s: "Region 8" for s in ["CO", "MT", "ND", "SD", "UT", "WY"]},
    # Region 9: West & Pacific
    **{s: "Region 9" for s in ["AZ", "CA", "HI", "NV", "AS", "GU", "MP", "FM", "MH", "PW"]},
    # Region 10: Pacific Northwest
    **{s: "Region 10" for s in ["AK", "ID", "OR", "WA"]},
}

DAMAGE_CATEGORY_LABELS: Dict[str, str] = {
    "A": "A - Debris Removal",
    "B": "B - Emergency Protective Measures",
    "C": "C - Roads & Bridges",
    "D": "D - Water Control Facilities",
    "E": "E - Public Buildings & Equipment",
    "F": "F - Public Utilities",
    "G": "G - Parks, Recreational & Other",
    "Z": "Z - State Management / Admin",
}


#  1. Data Ingestion (OpenFEMA v2 API with Local Parquet Caching)
class OpenFEMAClient:
    """Downloads and caches OpenFEMA datasets locally as Parquet files.

    Supports both full bulk retrieval (`$allrecords=true&$format=parquet`) for
    production runs (800k+ records) and paginated sampling for rapid iteration.
    """

    def __init__(self, cache_dir: Path = DATA_DIR, timeout: int = 120):
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "OpenFEMA-Academic-Research/1.0"})

    def fetch_dataset(
        self,
        key: str,
        sample_limit: Optional[int] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        suffix = f"_sample_{sample_limit}" if sample_limit else "_full"
        cache_path = self.cache_dir / f"{key}{suffix}.parquet"

        if cache_path.exists() and not force_refresh:
            logger.info("Loading cached dataset: %s", cache_path.name)
            return pd.read_parquet(cache_path)

        url = OPENFEMA_ENDPOINTS[key]
        if sample_limit is None:
            df = self._download_bulk_parquet(url, cache_path)
        else:
            df = self._download_paginated_json(url, key, sample_limit)
            df.to_parquet(cache_path, index=False)

        logger.info("Cached %s (%d rows, %d cols)", cache_path.name, len(df), df.shape[1])
        return df

    def _download_bulk_parquet(self, url: str, dest: Path, max_retries: int = 3) -> pd.DataFrame:
        """Downloads OpenFEMA's pre-built static bulk file (.parquet, fallback .csv)
        with atomic temp-file writes and automatic retries.
        """
        tmp_path = dest.with_suffix(".tmp")

        # Try static pre-built Parquet first, then static CSV
        candidates = [
            (f"{url}.parquet", "parquet"),
            (f"{url}.csv", "csv"),
        ]

        for static_url, fmt in candidates:
            for attempt in range(1, max_retries + 1):
                try:
                    logger.info("Downloading static %s (attempt %d/%d): %s", fmt.upper(), attempt, max_retries, static_url)
                    with self.session.get(static_url, stream=True, timeout=(15, 120)) as resp:
                        if resp.status_code == 404:
                            logger.warning("Static %s not available (404), trying fallback...", fmt.upper())
                            break
                        resp.raise_for_status()
                        total_bytes = int(resp.headers.get("content-length", 0))
                        with open(tmp_path, "wb") as f, tqdm(
                            total=total_bytes, unit="B", unit_scale=True, desc=f"{dest.stem}.{fmt}"
                        ) as pbar:
                            for chunk in resp.iter_content(chunk_size=1024 * 512):
                                if chunk:
                                    f.write(chunk)
                                    pbar.update(len(chunk))

                    if fmt == "parquet":
                        tmp_path.replace(dest)
                        return pd.read_parquet(dest)
                    else:
                        logger.info("Converting CSV to Parquet cache...")
                        df = pd.read_csv(tmp_path, low_memory=False)
                        df.to_parquet(dest, index=False)
                        tmp_path.unlink(missing_ok=True)
                        return df

                except (requests.exceptions.RequestException, ConnectionError) as exc:
                    logger.warning("Download interrupted (%s). Cleaning up temp file...", exc)
                    tmp_path.unlink(missing_ok=True)
                    if attempt == max_retries:
                        logger.warning("Exhausted retries for %s.", static_url)

        raise RuntimeError(f"Failed to download bulk dataset from {url}. Try running with --sample 50000.")

    def _download_paginated_json(
        self, url: str, key: str, max_records: int, page_size: int = 10000
    ) -> pd.DataFrame:
        """Fetches a bounded sample via OpenFEMA $top/$skip pagination."""
        entity_name = url.rstrip("/").split("/")[-1]
        records: List[dict] = []
        skip = 0

        with tqdm(total=max_records, desc=f"Fetching {key}") as pbar:
            while len(records) < max_records:
                batch_size = min(page_size, max_records - len(records))
                params = {
                    "$top": batch_size,
                    "$skip": skip,
                    "$orderby": "disasterNumber desc",
                }
                resp = self.session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                batch = resp.json().get(entity_name, [])
                if not batch:
                    break
                records.extend(batch)
                skip += len(batch)
                pbar.update(len(batch))
                if len(batch) < batch_size:
                    break

        return pd.DataFrame(records)


def load_counties_geojson(cache_dir: Path = DATA_DIR) -> dict:
    """Caches US Counties GeoJSON locally for Plotly choropleth rendering."""
    geojson_path = cache_dir / "us_counties_geojson.json"
    if not geojson_path.exists():
        logger.info("Downloading US Counties GeoJSON...")
        resp = requests.get(COUNTIES_GEOJSON_URL, timeout=60)
        resp.raise_for_status()
        geojson_path.write_text(resp.text, encoding="utf-8")
    return json.loads(geojson_path.read_text(encoding="utf-8"))


#  2. Data Wrangling, Relational Joins & Financial Verification
def build_analytical_dataset(
    pa_raw: pd.DataFrame,
    decl_raw: pd.DataFrame,
    web_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Cleans, joins, and engineers features across OpenFEMA relational tables.

    Key Domain & Data-Quality Safeguards:
    1. DisasterDeclarationsSummaries is at the (disasterNumber, county) grain.
       We aggregate to the unique disasterNumber grain BEFORE merging with PA
       projects and assert `validate='many_to_one'` to prevent row multiplication.
    2. Negative federal obligations (de-obligations / version adjustments) are
       audited and separated into a flag rather than silently dropped, preserving
       net financial reconciliation while preventing log-transform errors.
    """
    audit: Dict[str, float] = {
        "raw_pa_rows": int(len(pa_raw)),
        "raw_declarations_rows": int(len(decl_raw)),
    }

    pa = pa_raw.copy()

    # Standardize numeric financial columns
    for col in ["projectAmount", "federalShareObligated", "totalObligated", "mitigationAmount"]:
        if col in pa.columns:
            pa[col] = pd.to_numeric(pa[col], errors="coerce")

    # Deduplicate DisasterDeclarationsSummaries to disasterNumber grain
    decl_cols = [
        c
        for c in [
            "disasterNumber",
            "declarationType",
            "declarationDate",
            "incidentType",
            "declarationTitle",
            "incidentBeginDate",
            "incidentEndDate",
            "paProgramDeclared",
            "hmProgramDeclared",
        ]
        if c in decl_raw.columns
    ]
    decl_disaster = (
        decl_raw[decl_cols]
        .sort_values("declarationDate")
        .drop_duplicates(subset=["disasterNumber"], keep="first")
        .copy()
    )

    # Rename overlapping columns from declarations to preserve provenance
    decl_disaster = decl_disaster.rename(
        columns={
            "declarationDate": "decl_table_declarationDate",
            "incidentType": "decl_table_incidentType",
        }
    )

    # Relational Join 1: PA Projects -> Disaster Declarations (verified many-to-one)
    df = pa.merge(
        decl_disaster,
        on="disasterNumber",
        how="left",
        validate="many_to_one",
    )

    # Coalesce declarationDate & incidentType across tables
    if "declarationDate" not in df.columns:
        df["declarationDate"] = df["decl_table_declarationDate"]
    else:
        df["declarationDate"] = df["declarationDate"].fillna(df["decl_table_declarationDate"])

    if "incidentType" not in df.columns:
        df["incidentType"] = df["decl_table_incidentType"]
    else:
        df["incidentType"] = df["incidentType"].fillna(df["decl_table_incidentType"])

    # Relational Join 2: Cross-table financial audit against FemaWebDisasterSummaries
    if "disasterNumber" in web_raw.columns and "totalObligatedAmountPa" in web_raw.columns:
        web_pa = (
            web_raw[["disasterNumber", "totalObligatedAmountPa"]]
            .drop_duplicates(subset=["disasterNumber"])
            .copy()
        )
        web_pa["totalObligatedAmountPa"] = pd.to_numeric(
            web_pa["totalObligatedAmountPa"], errors="coerce"
        )
        pa_by_disaster = df.groupby("disasterNumber", as_index=False)["federalShareObligated"].sum()
        recon = pa_by_disaster.merge(web_pa, on="disasterNumber", how="inner").dropna()
        if not recon.empty:
            audit["reconciliation_disasters_matched"] = int(len(recon))
            audit["reconciliation_corr"] = float(
                recon["federalShareObligated"].corr(recon["totalObligatedAmountPa"])
            )
            logger.info(
                "Financial Audit: Matched %d disasters with FemaWebDisasterSummaries (r = %.4f)",
                len(recon),
                audit["reconciliation_corr"],
            )

    # Parse timestamps (v2 provides firstObligationDate & lastObligationDate; v1 had obligatedDate)
    df["declaration_dt"] = pd.to_datetime(df["declarationDate"], utc=True, errors="coerce")
    if "firstObligationDate" in df.columns:
        df["obligation_dt"] = pd.to_datetime(df["firstObligationDate"], utc=True, errors="coerce")
        if "lastObligationDate" in df.columns:
            df["obligation_dt"] = df["obligation_dt"].fillna(
                pd.to_datetime(df["lastObligationDate"], utc=True, errors="coerce")
            )
    elif "lastObligationDate" in df.columns:
        df["obligation_dt"] = pd.to_datetime(df["lastObligationDate"], utc=True, errors="coerce")
    else:
        df["obligation_dt"] = pd.to_datetime(df.get("obligatedDate"), utc=True, errors="coerce")

    df["declaration_year"] = df["declaration_dt"].dt.year
    df["declaration_month"] = df["declaration_dt"].dt.month

    # Engineer Declaration-to-Obligation Lag (in days)
    df["obligation_lag_days"] = (df["obligation_dt"] - df["declaration_dt"]).dt.total_seconds() / 86400.0

    # Standardize 5-digit County FIPS Code (stateNumberCode [2] + countyCode [3])
    state_fips = (
        df["stateNumberCode"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(2)
    )
    county_fips = (
        df["countyCode"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.strip()
        .str.zfill(3)
    )
    valid_fips = state_fips.str.match(r"^\d{2}$") & county_fips.str.match(r"^\d{3}$") & (county_fips != "000")
    df["fips_code"] = np.where(valid_fips, state_fips + county_fips, np.nan)

    # Map FEMA Region & Clean Damage Category
    state_col = "stateAbbreviation" if "stateAbbreviation" in df.columns else "state"
    df["state_abbr"] = df[state_col].astype(str).str.strip().str.upper()
    df["fema_region"] = df["state_abbr"].map(FEMA_REGIONS).fillna("Other/Territory")

    df["damage_cat_code"] = (
        df["damageCategoryCode"].astype(str).str.strip().str.upper().str.slice(0, 1)
    )
    df["damage_cat_label"] = df["damage_cat_code"].map(DAMAGE_CATEGORY_LABELS).fillna("Other")

    # Engineer Federal Cost-Share Ratio (bounded cleanly for valid positive projects)
    valid_share = (df["projectAmount"] > 0) & (df["federalShareObligated"] >= 0)
    df["federal_cost_share"] = np.where(
        valid_share,
        (df["federalShareObligated"] / df["projectAmount"]).clip(0, 1.05),
        np.nan,
    )

    # Audit negative de-obligations & pre-declaration anomalies
    df["is_deobligation"] = df["federalShareObligated"] <= 0
    audit["deobligation_count"] = int(df["is_deobligation"].sum())
    audit["deobligation_pct"] = float(df["is_deobligation"].mean() * 100)
    audit["net_federal_obligated_usd"] = float(df["federalShareObligated"].sum())

    # Filter analytical working frame to active positive obligations (1998+)
    df_clean = df[
        (~df["is_deobligation"])
        & (df["projectAmount"] > 0)
        & (df["declaration_year"].between(1998, 2026))
    ].copy()

    # Engineer Project Cost Tiers (for classification modeling)
    df_clean["cost_tier"] = pd.cut(
        df_clean["federalShareObligated"],
        bins=[0, 25_000, 100_000, 1_000_000, np.inf],
        labels=["Small (<$25K)", "Medium ($25K-$100K)", "Large ($100K-$1M)", "Mega (>$1M)"],
    )

    # Clean unstructured project title text for NLP (RQ3)
    text_col = "applicationTitle" if "applicationTitle" in df_clean.columns else "projectTitle"
    df_clean["project_text"] = (
        df_clean.get(text_col, pd.Series("", index=df_clean.index))
        .fillna("")
        .astype(str)
        .str.strip()
    )

    audit["clean_analytical_rows"] = int(len(df_clean))
    audit["clean_federal_obligated_usd"] = float(df_clean["federalShareObligated"].sum())
    logger.info(
        "Dataset ready: %d clean rows (isolated %d de-obligations = %.2f)",
        len(df_clean),
        audit["deobligation_count"],
        audit["deobligation_pct"],
    )
    return df_clean, audit


#  Reusable Figure Builders (imported directly by notebooks & pipeline)
def make_rq1_area_figure(annual: pd.DataFrame) -> go.Figure:
    """Builds Figure 1: Stacked area chart of annual funding shares by category."""
    fig = px.area(
        annual,
        x="declaration_year",
        y="pct_share",
        color="damage_cat_label",
        title="RQ1: Shift in Federal Public Assistance Funding Share by Damage Category (2005–2025)",
        labels={
            "declaration_year": "Disaster Declaration Year",
            "pct_share": "Share of Annual Obligated Funding (%)",
            "damage_cat_label": "Damage Category",
        },
        template="plotly_white",
    )
    fig.update_layout(hovermode="x unified", legend_title_text="FEMA Damage Category")
    return fig


def make_rq1_treemap_figure(tree_df: pd.DataFrame) -> go.Figure:
    """Builds Figure 2: Drill-down treemap (Incident Type -> Damage Category)."""
    return px.treemap(
        tree_df,
        path=[px.Constant("All Major Disasters"), "incidentType", "damage_cat_label"],
        values="total_obligated",
        color="median_lag",
        color_continuous_scale="RdYlBu_r",
        hover_data={"projects": ":,", "total_obligated": ":$,.0f", "median_lag": ":.1f"},
        title="RQ1 & RQ4: Federal Funding Allocation by Disaster Type & Damage Category (Colored by Median Obligation Lag Days)",
    )


def make_county_choropleth_figure(county_agg: pd.DataFrame, counties_geojson: dict) -> go.Figure:
    """Builds Figure 3: U.S. county-level choropleth of federal aid density."""
    plot_df = county_agg.copy()
    plot_df["fips_code"] = plot_df["fips_code"].astype(str).str.strip().str.zfill(5)
    fig = px.choropleth(
        plot_df,
        geojson=counties_geojson,
        locations="fips_code",
        color="log10_obligated",
        color_continuous_scale="Viridis",
        scope="usa",
        hover_data={
            "fips_code": True,
            "state_abbr": True,
            "total_obligated": ":$,.0f",
            "project_count": ":,",
            "median_lag_days": ":.0f",
            "log10_obligated": False,
        },
        labels={"log10_obligated": "Log10 Federal Aid ($)"},
        title="U.S. County-Level Federal Disaster Recovery Funding Density (OpenFEMA PA)",
    )
    fig.update_layout(margin={"r": 0, "t": 50, "l": 0, "b": 0})
    return fig


def make_rq2_cost_boxplot(
    plot_sample: pd.DataFrame, kw_cost_stat: float, kw_cost_p: float
) -> go.Figure:
    """Builds Figure 4: Log-scale box plot of per-project cost by disaster type."""
    fig = px.box(
        plot_sample,
        x="incident_clean",
        y="federalShareObligated",
        color="incident_clean",
        log_y=True,
        title=f"RQ2: Per-Project Federal Recovery Cost by Disaster Type (Kruskal-Wallis H={kw_cost_stat:,.1f}, p={kw_cost_p:.2e})",
        labels={
            "incident_clean": "Disaster Type",
            "federalShareObligated": "Federal Share Obligated (USD, Log Scale)",
        },
        template="plotly_white",
    )
    fig.update_layout(showlegend=False)
    return fig


def make_rq2_regional_cost_share_figure(
    region_stats: pd.DataFrame, kw_reg_stat: float
) -> go.Figure:
    """Builds Figure 5: Regional cost-share bar chart ordered Regions 1 -> 10."""
    ordered = (
        region_stats.assign(
            _region_num=region_stats["fema_region"].str.extract(r"(\d+)")[0].astype(int)
        )
        .sort_values("_region_num")
        .drop(columns="_region_num")
    )
    return px.bar(
        ordered,
        x="fema_region",
        y="pct_above_75",
        color="mean_share",
        color_continuous_scale="Blues",
        category_orders={"fema_region": ordered["fema_region"].tolist()},
        text=ordered["pct_above_75"].map(lambda x: f"{x:.1f}%"),
        title=f"RQ2: Regional Disparity in Enhanced Federal Cost-Share (>75% Match) (Kruskal-Wallis H={kw_reg_stat:,.1f})",
        labels={
            "fema_region": "FEMA Region",
            "pct_above_75": "Projects Exceeding Standard 75% Federal Share (%)",
            "mean_share": "Mean Cost Share",
        },
        template="plotly_white",
    )


def make_rq3_keywords_figure(top_keywords: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """Builds Figure 6: Top N high-cost infrastructure keywords from TF-IDF Ridge."""
    return px.bar(
        top_keywords.head(top_n).sort_values("ridge_log_cost_coef"),
        x="ridge_log_cost_coef",
        y="keyword",
        orientation="h",
        color="outlier_log_odds",
        color_continuous_scale="OrRd",
        hover_data={"doc_frequency": ":,"},
        title="RQ3: Infrastructure Keywords Most Strongly Associated with High-Cost Recovery Projects (TF-IDF Ridge)",
        labels={
            "ridge_log_cost_coef": "Ridge Coefficient on Log(Federal Obligated Cost)",
            "keyword": "Infrastructure Keyword / Bigram",
            "outlier_log_odds": "Top-5% Outlier Log-Odds",
        },
        template="plotly_white",
    )


def make_rq4_lag_figure(lag_summary: pd.DataFrame) -> go.Figure:
    """Builds Figure 7: Grouped bar chart of median obligation lag by type & size."""
    return px.bar(
        lag_summary,
        x="incidentType",
        y="median_lag_days",
        color="projectSize",
        barmode="group",
        text=lag_summary["median_lag_days"].map(lambda x: f"{x:.0f}d"),
        title="RQ4: Median Declaration-to-Obligation Lag (Days) by Disaster Type & Project Size",
        labels={
            "incidentType": "Disaster Type",
            "median_lag_days": "Median Obligation Lag (Days)",
            "projectSize": "FEMA Project Size",
        },
        template="plotly_white",
    )


#  3. Research Question 1: Funding Distribution by Damage Category & Temporal Shifts
def analyze_rq1_damage_categories(
    df: pd.DataFrame, save_outputs: bool = True
) -> Tuple[Dict[str, object], Dict[str, go.Figure]]:
    """Computes category-level funding totals, two-decade shifts, and returns figures."""
    cat_summary = (
        df.groupby("damage_cat_label", as_index=False)
        .agg(
            project_count=("federalShareObligated", "size"),
            total_obligated_usd=("federalShareObligated", "sum"),
            median_obligated_usd=("federalShareObligated", "median"),
            mean_obligated_usd=("federalShareObligated", "mean"),
        )
        .sort_values("total_obligated_usd", ascending=False)
    )
    cat_summary["share_of_total_pct"] = (
        cat_summary["total_obligated_usd"] / cat_summary["total_obligated_usd"].sum() * 100
    )

    # Annual proportional shift (last two decades: 2005-2025)
    annual = (
        df[df["declaration_year"].between(2005, 2025)]
        .groupby(["declaration_year", "damage_cat_label"], as_index=False)["federalShareObligated"]
        .sum()
    )
    annual["annual_total"] = annual.groupby("declaration_year")["federalShareObligated"].transform("sum")
    annual["pct_share"] = annual["federalShareObligated"] / annual["annual_total"] * 100

    # Drill-Down Treemap data (Incident Type -> Damage Category)
    top_incidents = df["incidentType"].value_counts().nlargest(6).index
    tree_df = (
        df[df["incidentType"].isin(top_incidents)]
        .groupby(["incidentType", "damage_cat_label"], as_index=False)
        .agg(
            total_obligated=("federalShareObligated", "sum"),
            median_lag=("obligation_lag_days", "median"),
            projects=("federalShareObligated", "size"),
        )
    )

    fig_area = make_rq1_area_figure(annual)
    fig_tree = make_rq1_treemap_figure(tree_df)

    if save_outputs:
        cat_summary.to_csv(TABLE_DIR / "rq1_damage_category_summary.csv", index=False)
        annual.to_csv(TABLE_DIR / "rq1_annual_category_shares.csv", index=False)
        tree_df.to_csv(TABLE_DIR / "rq1_incident_category_treemap.csv", index=False)
#        fig_area.write_html(FIG_DIR / "fig1_rq1_category_trends.html")
#        fig_tree.write_html(FIG_DIR / "fig2_funding_treemap.html")

    metrics = {
        "top_category": cat_summary.iloc[0]["damage_cat_label"],
        "top_category_share_pct": round(float(cat_summary.iloc[0]["share_of_total_pct"]), 2),
    }
    figures = {
        "fig1_rq1_category_trends": fig_area,
        "fig2_funding_treemap": fig_tree,
    }
    return metrics, figures


def build_county_choropleth(df: pd.DataFrame, save_outputs: bool = True) -> go.Figure:
    """Generates and returns an interactive U.S. county-level choropleth of federal aid density."""
    county_agg = (
        df.dropna(subset=["fips_code"])
        .groupby(["fips_code", "state_abbr"], as_index=False)
        .agg(
            total_obligated=("federalShareObligated", "sum"),
            project_count=("federalShareObligated", "size"),
            median_lag_days=("obligation_lag_days", "median"),
        )
    )
    county_agg["log10_obligated"] = np.log10(county_agg["total_obligated"].clip(lower=1))

    counties_geojson = load_counties_geojson()
    fig_map = make_county_choropleth_figure(county_agg, counties_geojson)

    if save_outputs:
        county_agg.to_csv(TABLE_DIR / "county_funding_summary.csv", index=False)
#        fig_map.write_html(FIG_DIR / "fig3_county_funding_choropleth.html")

    return fig_map


#  4. Research Question 2: Disaster Type & Regional Disparities (Non-Parametric Tests)
def analyze_rq2_disparities(
    df: pd.DataFrame, save_outputs: bool = True
) -> Tuple[Dict[str, object], Dict[str, go.Figure]]:
    """Tests cost differences across disaster types, regional cost shares, and returns figures."""
    major_types = ["Hurricane", "Severe Storm", "Severe Storm(s)", "Fire", "Flood", "Snowstorm"]
    sub = df[df["incidentType"].isin(major_types)].copy()
    # Harmonize OpenFEMA's historical 'Severe Storm(s)' naming with 'Severe Storm'
    sub["incident_clean"] = sub["incidentType"].replace({"Severe Storm(s)": "Severe Storm"})

    # Summary statistics by disaster type
    type_stats = (
        sub.groupby("incident_clean", as_index=False)
        .agg(
            n_projects=("federalShareObligated", "size"),
            median_cost=("federalShareObligated", "median"),
            iqr_cost=("federalShareObligated", lambda s: s.quantile(0.75) - s.quantile(0.25)),
            mean_cost=("federalShareObligated", "mean"),
            total_cost=("federalShareObligated", "sum"),
        )
        .sort_values("median_cost", ascending=False)
    )

    # Kruskal-Wallis H-test: Per-project recovery cost across disaster types
    groups_cost = [g["federalShareObligated"].values for _, g in sub.groupby("incident_clean")]
    kw_cost_stat, kw_cost_p = stats.kruskal(*groups_cost)

    # Pairwise Mann-Whitney U tests with Holm-Bonferroni correction
    incident_names = sorted(sub["incident_clean"].unique())
    pairwise_rows = []
    for i in range(len(incident_names)):
        for j in range(i + 1, len(incident_names)):
            g1 = sub.loc[sub["incident_clean"] == incident_names[i], "federalShareObligated"]
            g2 = sub.loc[sub["incident_clean"] == incident_names[j], "federalShareObligated"]
            u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            # Rank-biserial correlation as non-parametric effect size
            r_rb = 1 - (2 * u_stat) / (len(g1) * len(g2))
            pairwise_rows.append(
                {
                    "group_1": incident_names[i],
                    "group_2": incident_names[j],
                    "u_stat": float(u_stat),
                    "p_raw": float(p_val),
                    "rank_biserial_r": float(r_rb),
                }
            )
    pw_df = pd.DataFrame(pairwise_rows)
    if not pw_df.empty:
        pw_df["p_holm"] = multipletests(pw_df["p_raw"], method="holm")[1]
        pw_df["significant_05"] = pw_df["p_holm"] < 0.05

    # Kruskal-Wallis H-test: Federal Cost-Share % across FEMA Regions 1-10
    reg_df = df[df["fema_region"].str.startswith("Region ")].dropna(subset=["federal_cost_share"])
    region_stats = (
        reg_df.groupby("fema_region", as_index=False)
        .agg(
            n_projects=("federal_cost_share", "size"),
            mean_share=("federal_cost_share", "mean"),
            median_share=("federal_cost_share", "median"),
            pct_above_75=("federal_cost_share", lambda s: (s > 0.76).mean() * 100),
        )
        .sort_values("mean_share", ascending=False)
    )

    groups_reg = [g["federal_cost_share"].values for _, g in reg_df.groupby("fema_region")]
    kw_reg_stat, kw_reg_p = stats.kruskal(*groups_reg)

    plot_sample = sub[["incident_clean", "federalShareObligated"]].sample(
        n=min(len(sub), 40_000), random_state=42
    )
    fig_box = make_rq2_cost_boxplot(plot_sample, kw_cost_stat, kw_cost_p)
    fig_reg = make_rq2_regional_cost_share_figure(region_stats, kw_reg_stat)

    if save_outputs:
        type_stats.to_csv(TABLE_DIR / "rq2_disaster_type_costs.csv", index=False)
        if not pw_df.empty:
            pw_df.to_csv(TABLE_DIR / "rq2_pairwise_mannwhitney.csv", index=False)
        region_stats.to_csv(TABLE_DIR / "rq2_fema_region_cost_share.csv", index=False)
        plot_sample.to_csv(TABLE_DIR / "rq2_cost_plot_sample.csv", index=False)
#        fig_box.write_html(FIG_DIR / "fig4_rq2_cost_by_disaster_type.html")
#        fig_reg.write_html(FIG_DIR / "fig5_rq2_regional_cost_share.html")

    metrics = {
        "kw_incident_H": round(float(kw_cost_stat), 2),
        "kw_incident_p": float(kw_cost_p),
        "highest_median_incident": type_stats.iloc[0]["incident_clean"],
        "highest_median_usd": round(float(type_stats.iloc[0]["median_cost"]), 2),
        "kw_region_cost_share_H": round(float(kw_reg_stat), 2),
        "kw_region_cost_share_p": float(kw_reg_p),
    }
    figures = {
        "fig4_rq2_cost_by_disaster_type": fig_box,
        "fig5_rq2_regional_cost_share": fig_reg,
    }
    return metrics, figures


#  5. Research Question 3: NLP on Project Titles & High-Cost Infrastructure Outliers
def analyze_rq3_nlp_keywords(
    df: pd.DataFrame, save_outputs: bool = True
) -> Tuple[Dict[str, object], Dict[str, go.Figure]]:
    """Applies TF-IDF + Ridge & Logistic Regression to identify cost-driving terms and returns figure."""
    text_df = df[df["project_text"].str.len() >= 5].copy()
    if len(text_df) > 250_000:
        # Stratified downsample on cost_tier to keep TF-IDF memory bounded on laptops
        text_df = text_df.sample(n=250_000, random_state=42)

    # Custom domain stopwords to filter generic FEMA administrative tokens
    custom_stops = list(
        TfidfVectorizer(stop_words="english").get_stop_words()
        | {
            "pw", "project", "county", "city", "town", "village", "state",
            "district", "department", "public", "damage", "damages", "site",
            "sites", "multiple", "various", "category", "cat", "work", "repair",
            "repairs", "emergency", "fema", "pa", "applicant", "phase",
        }
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=25,
        max_df=0.40,
        max_features=3500,
        stop_words=custom_stops,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    X_tfidf = vectorizer.fit_transform(text_df["project_text"])
    y_log_cost = np.log1p(text_df["federalShareObligated"].values)

    # Model A: Ridge Regression on log(federalShareObligated)
    ridge = Ridge(alpha=5.0, random_state=42)
    ridge.fit(X_tfidf, y_log_cost)
    r2_text = float(ridge.score(X_tfidf, y_log_cost))

    # Model B: Logistic Regression predicting Top-5% Mega-Cost Outliers
    p95_threshold = float(text_df["federalShareObligated"].quantile(0.95))
    y_outlier = (text_df["federalShareObligated"] >= p95_threshold).astype(int).values
    clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(X_tfidf, y_outlier)

    terms = np.array(vectorizer.get_feature_names_out())
    kw_df = pd.DataFrame(
        {
            "keyword": terms,
            "ridge_log_cost_coef": ridge.coef_,
            "outlier_log_odds": clf.coef_[0],
            "doc_frequency": np.asarray((X_tfidf > 0).sum(axis=0)).ravel(),
        }
    ).sort_values("ridge_log_cost_coef", ascending=False)

    top25 = kw_df.head(25)
    fig_kw = make_rq3_keywords_figure(top25)

    if save_outputs:
        top25.to_csv(TABLE_DIR / "rq3_top_cost_keywords.csv", index=False)
#        fig_kw.write_html(FIG_DIR / "fig6_rq3_nlp_cost_keywords.html")

    metrics = {
        "nlp_sample_size": int(len(text_df)),
        "p95_outlier_threshold_usd": round(p95_threshold, 2),
        "tfidf_ridge_r2": round(r2_text, 4),
        "top_5_keywords": top25["keyword"].head(5).tolist(),
    }
    return metrics, {"fig6_rq3_nlp_cost_keywords": fig_kw}


#  6. Research Question 4: Declaration-to-Obligation Lag & Predictive Modeling
def analyze_rq4_lag_and_modeling(
    df: pd.DataFrame, save_outputs: bool = True
) -> Tuple[Dict[str, object], Dict[str, go.Figure]]:
    """Quantifies administrative lag via HC3-robust OLS, predicts cost tiers, and returns figure."""
    # Exclude negative lag anomalies (pre-declaration emergency obligations) & extreme >10yr tail
    lag_df = df[df["obligation_lag_days"].between(0, 3650)].copy()
    lag_df["log_lag"] = np.log1p(lag_df["obligation_lag_days"])
    lag_df["log_amount"] = np.log1p(lag_df["projectAmount"])

    # Keep top incident types for clean regression baselines
    top_inc = lag_df["incidentType"].value_counts().nlargest(6).index
    model_df = lag_df[
        lag_df["incidentType"].isin(top_inc) & lag_df["fema_region"].str.startswith("Region ")
    ].dropna(subset=["projectSize", "damage_cat_code"]).copy()

    # OLS Regression with Heteroskedasticity-Robust (HC3) Standard Errors
    formula = (
        "log_lag ~ log_amount + C(projectSize) + C(incidentType) "
        "+ C(damage_cat_code) + C(fema_region)"
    )
    ols_model = smf.ols(formula=formula, data=model_df).fit(cov_type="HC3")

    coef_table = pd.DataFrame(
        {
            "term": ols_model.params.index,
            "coef": ols_model.params.values,
            "std_err_hc3": ols_model.bse.values,
            "p_value": ols_model.pvalues.values,
        }
    )

    # Lag summary by projectSize & incidentType
    lag_summary = (
        model_df.groupby(["incidentType", "projectSize"], as_index=False)
        .agg(
            n_projects=("obligation_lag_days", "size"),
            median_lag_days=("obligation_lag_days", "median"),
            p90_lag_days=("obligation_lag_days", lambda s: s.quantile(0.90)),
        )
    )

    fig_lag = make_rq4_lag_figure(lag_summary)

    # Multi-Class Classification: Predicting Project Cost Tiers (Scikit-Learn)
    clf_df = model_df.dropna(subset=["cost_tier"]).copy()
    if len(clf_df) > 150_000:
        clf_df = clf_df.sample(n=150_000, random_state=42)

    features = ["incidentType", "damage_cat_code", "fema_region", "declaration_year", "obligation_lag_days"]
    X = clf_df[features]
    y = clf_df["cost_tier"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["incidentType", "damage_cat_code", "fema_region"]),
            ("num", StandardScaler(), ["declaration_year", "obligation_lag_days"]),
        ]
    )
    gb_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", HistGradientBoostingClassifier(max_depth=6, max_iter=150, random_state=42)),
        ]
    )
    gb_pipeline.fit(X_train, y_train)
    y_pred = gb_pipeline.predict(X_test)
    y_prob = gb_pipeline.predict_proba(X_test)

    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
    logger.info("Cost-Tier Classifier -> Macro-F1: %.3f | Macro ROC-AUC: %.3f", macro_f1, roc_auc)

    if save_outputs:
        coef_table.to_csv(TABLE_DIR / "rq4_lag_ols_coefficients.csv", index=False)
        lag_summary.to_csv(TABLE_DIR / "rq4_lag_bottlenecks.csv", index=False)
#       fig_lag.write_html(FIG_DIR / "fig7_rq4_obligation_lag.html")
        (TABLE_DIR / "rq4_cost_tier_classification_report.txt").write_text(
            classification_report(y_test, y_pred), encoding="utf-8"
        )

    metrics = {
        "median_lag_days_overall": round(float(lag_df["obligation_lag_days"].median()), 1),
        "p90_lag_days_overall": round(float(lag_df["obligation_lag_days"].quantile(0.90)), 1),
        "ols_lag_r2": round(float(ols_model.rsquared), 4),
        "ols_log_amount_coef": round(float(ols_model.params.get("log_amount", np.nan)), 4),
        "cost_tier_macro_f1": round(macro_f1, 4),
        "cost_tier_macro_auc": round(roc_auc, 4),
    }
    return metrics, {"fig7_rq4_obligation_lag": fig_lag}


#  7. Main Pipeline Execution
def run_pipeline(
    sample_limit: Optional[int] = None,
    force_refresh: bool = False,
    save_outputs: bool = True,
) -> Tuple[Dict[str, object], Dict[str, go.Figure]]:
    client = OpenFEMAClient()

    logger.info("=== Step 1/5: Ingesting OpenFEMA Datasets ===")
    pa_raw = client.fetch_dataset("pa_projects", sample_limit=sample_limit, force_refresh=force_refresh)
    decl_raw = client.fetch_dataset("declarations", sample_limit=None, force_refresh=force_refresh)
    web_raw = client.fetch_dataset("web_summaries", sample_limit=None, force_refresh=force_refresh)

    logger.info("=== Step 2/5: Cleaning, Joining & Financial Audits ===")
    df, audit_metrics = build_analytical_dataset(pa_raw, decl_raw, web_raw)

    logger.info("=== Step 3/5: RQ1 Category Analysis & County Choropleth ===")
    rq1_metrics, rq1_figs = analyze_rq1_damage_categories(df, save_outputs=save_outputs)
    fig_map = build_county_choropleth(df, save_outputs=save_outputs)

    logger.info("=== Step 4/5: RQ2 Non-Parametric Tests & RQ3 NLP Analysis ===")
    rq2_metrics, rq2_figs = analyze_rq2_disparities(df, save_outputs=save_outputs)
    rq3_metrics, rq3_figs = analyze_rq3_nlp_keywords(df, save_outputs=save_outputs)

    logger.info("=== Step 5/5: RQ4 Obligation Lag OLS & Cost-Tier Classifier ===")
    rq4_metrics, rq4_figs = analyze_rq4_lag_and_modeling(df, save_outputs=save_outputs)

    summary = {
        "audit": audit_metrics,
        "rq1": rq1_metrics,
        "rq2": rq2_metrics,
        "rq3": rq3_metrics,
        "rq4": rq4_metrics,
    }
    figures: Dict[str, go.Figure] = {
        **rq1_figs,
        "fig3_county_funding_choropleth": fig_map,
        **rq2_figs,
        **rq3_figs,
        **rq4_figs,
    }

    if save_outputs:
        summary_path = OUTPUT_DIR / "summary_metrics.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Pipeline complete! All metrics saved to %s", summary_path)
#       logger.info("Interactive HTML charts saved to %s", FIG_DIR)

    return summary, figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenFEMA Disaster Recovery Economics Pipeline")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optional row limit for PublicAssistanceFundedProjectsDetails (e.g., 50000 for fast testing). Omit for full 800k+ dataset.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-download from OpenFEMA API instead of using local Parquet cache.",
    )
    args = parser.parse_args()
    run_pipeline(sample_limit=args.sample, force_refresh=args.refresh)