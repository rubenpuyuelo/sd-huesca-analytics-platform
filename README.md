# SD Huesca — End-to-End Football Data Engineering & Statistical Analytics Platform

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-Analytical_SQL-FFF000?logo=duckdb&logoColor=black)
![Parquet](https://img.shields.io/badge/Apache_Parquet-Star_Schema-50ABF1?logo=apache&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-10_Interactive_Views-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly_%26_mplsoccer-Visual_Analytics-3F4F75?logo=plotly&logoColor=white)

An end-to-end **data engineering, time-series analysis, probabilistic modeling, and interactive BI platform** built to analyze **SD Huesca** and benchmark every team and player across **Primera Federación Grupo 2 (2026/27)** (extensible to LaLiga).

Beyond domain insights, this repository is engineered as a production-style analytical pipeline covering **incremental ingestion, raw data lake checkpointing, multi-feed data reconciliation, Monte Carlo simulation, confounder-controlled time-series analysis, multivariate similarity modeling, and multi-channel reporting** (Streamlit, Power BI, automated PowerPoint decks, and a zero-dependency offline HTML/SVG application).

---

## Architecture Overview

```mermaid
flowchart LR
    A["Incremental Ingestion<br/>(Playwright Session Fetch)"] --> B["Raw JSON Data Lake<br/>data/raw/"]
    B --> C["Idempotent ETL & Audit<br/>load_raw_to_db.py"]
    C --> D[("DuckDB Analytical DB<br/>10 Normalized Tables")]
    D --> E["Statistical & Time-Series Engine<br/>Monte Carlo · PAdj · Stints · Playstyles"]
    E --> F["Parquet / CSV Star Schema<br/>Power BI Ready"]
    E --> G["Streamlit App<br/>10 Interactive Views"]
    E --> H["Static & Broadcast Outputs<br/>mplsoccer · 14-Slide PPTX · Offline HTML/SVG"]
```

---

## Key Engineering & Data Science Highlights

### 1. Idempotent ETL, Schema Validation & Data Quality Reconciliation
- **8-stage CLI orchestrator** (`run_pipeline.py`) with `--skip-scrape`, `--skip-viz`, and `--limit N` flags, full idempotency (verified zero row-count drift on repeated runs), and an automatic post-load integrity audit.
- **Real-world data quality resolution:** detected and resolved a multi-feed duplication anomaly in raw event shotmaps (where legacy live feeds merged with Opta event feeds), achieving **160/160 (100%) exact match reconciliation** against official match totals and **0 unmapped schema keys**.
- **Analytical Star Schema:** normalized DuckDB database exported automatically to **Apache Parquet** and CSV (`dim_teams_g2`, `dim_players`, `matches`, `shots`, and analytical views) with a companion Power BI modeling & DAX guide ([docs/powerbi_setup.md](docs/powerbi_setup.md)).

### 2. Probabilistic Modeling & Sample-Reliability Controls
- **Monte Carlo Simulation (`match_xpts`):** 10,000-iteration seeded NumPy simulation per match over non-own-goal shot probability distributions (`xG`) to compute reproducible Expected Points (`xPts`) and quantify **observed vs. expected** performance residuals (`Pts − xPts`, `GF − xGOT`, `xGOTA − GA`).
- **Dynamic Statistical Sample Thresholds:** automated sample-size qualification (`is_qualified_sample`, `reliable_sample`) scaling proportionally with matchdays and filter scopes to prevent small-sample noise from distorting percentile distributions.

### 3. Time-Series & Confounder-Controlled Impact Analysis (ON vs. OFF)
- **Exact Minute-by-Minute Stint Reconstruction (`player_match_stints`):** combines lineups, substitution timestamps, and red-card incidents to reconstruct exact `[min_in, min_out]` intervals for every player and CB/DM-CM partnership.
- **Pre-Shot Game-State & Confounder Filtering:** evaluates ON vs. OFF team impact across `11v11` vs. `ALL` manpower and `ALL` / `NEUTRAL_CLOSE (±1 goal)` / `TIED` score states (applying the strict **pre-shot state rule** so a 1–0 goal is attributed to the tied state), alongside automated bias alerts for **home/away skew**, **opponent strength**, and **score-state skew**.
- **Temporal Diagnostics & Regime-Change Analysis:** 5-match rolling averages (`rolling_5`), 15-minute time bands, minute-by-minute momentum curves, and a **Before vs. After Era Comparator** to evaluate tactical shifts after coaching changes while controlling for schedule difficulty.

### 4. Exploratory Data Analysis, Outlier Detection & Similarity Modeling
- **7-Map League EDA Gallery:** interactive Plotly scatter plots with role-median quadrants, automated outlier labeling, and diagonal `y = x` efficiency baselines across finishing (`xG`/`xGOT`), 1v1 ball progression, possession-adjusted (`PAdj`) defensive work rate, chance creation, passing risk, aerial dominance, and goalkeeping.
- **Multivariate Playstyle & Scouting Engine:**
  - **6-Axis Team Playstyle Profiling** (0–100 normalized indices for Possession, High Press, Directness, Transitions, Set-Piece Threat, and Defensive Solidity) with automated tactical archetypes.
  - **Role-Based Scouting Similarity:** infers 6 tactical roles (`GK`, `CB`, `FB`, `DM_CM`, `AM_W`, `ST`) from formation grids + Opta event profiles, standardizes features via **z-score**, and computes **block-weighted cosine similarity** to retrieve the Top-10 closest profiles in the league.

### 5. Multi-Audience Communication & Zero-Dependency Delivery
- **Interactive Streamlit Platform** (`src/app/dashboard.py`): 10 organized analytical modules with contextual tooltips, hover explanations, and collapsible chart-reading guides.
- **100% Offline Interactive TV HTML/SVG Tool** (`src/viz/build_tv_onoff_html.py`): self-contained single-file web app (zero CDN/internet required) designed for non-technical stakeholders, featuring plain-language KPIs and clickable match rows that render pure-SVG minute-by-minute momentum curves with exact `[IN / OUT]` stint bands.
- **Automated Executive Deck** (`src/viz/build_tv_presentation.py`): generates a 14-slide 16:9 PowerPoint presentation with embedded high-DPI charts and speaker notes directly from DuckDB.

---

## Visual Showcase

### Time-Series Evolution & Monte Carlo Expected Points
Rolling 5-match `NPxG` vs. `NPxGA` trend alongside cumulative Actual Points vs. 10,000-iteration Monte Carlo `xPts`:

![Time-Series & Monte Carlo Trends](docs/assets/01_timeseries_monte_carlo.png)

### Spatial Shot Distribution & Goal-Mouth Placement (`xG` / `xGOT`)
Combined vertical pitch shotmap and frontal goal-mouth projection separating shot quality (`xG`) from shot placement quality (`xGOT`):

![Spatial Shotmap and Goal Mouth](docs/assets/02_spatial_shotmap_goalmouth.png)

### League-Wide EDA & Outlier Identification
Exploratory quadrant analysis comparing shot volume/quality against real vs. expected conversion across all 20 teams:

![League EDA Outliers](docs/assets/03_eda_league_outliers.png)

### Confounder-Controlled ON vs. OFF Impact (`11v11` & Neutral Score `±1`)
Minute-by-minute team differential (`Δ NPxGD/90`) isolating true player impact after removing red-card and garbage-time score bias:

![ON vs OFF Confounder Control](docs/assets/04_on_off_confounder_control.png)

### Role-Normalized Percentile Radar & Cosine Similarity Scouting
Head-to-head tactical profile comparison across role-specific percentile blocks (Attacking, Progression/Passing, Defending):

![Cosine Similarity Scouting Comparison](docs/assets/05_cosine_scouting_comparison.png)

### Zero-Dependency Offline Interactive HTML/SVG Explorer
Single-file offline interface with clickable match drill-downs rendering minute-by-minute momentum curves and exact player/duo stint bands:

![Offline Interactive HTML Momentum Explorer](docs/assets/06_offline_interactive_momentum.png)

---

## Project Structure

```text
├── run_pipeline.py                 # 8-stage idempotent CLI orchestrator & data integrity audit
├── requirements.txt                # Python dependencies
├── docs/
│   ├── assets/                     # Curated portfolio visuals for README
│   ├── guia_metricas_y_graficos.md # Full statistical & visualization reference guide (ES)
│   └── powerbi_setup.md            # Star-schema relationships, DAX measures & BI layout
└── src/
    ├── config.py                   # Centralized paths, IDs & pipeline constants
    ├── db/
    │   └── schema.py               # DuckDB normalized DDL (10 core tables)
    ├── scraper/
    │   ├── sofascore_client.py     # Session-authenticated Playwright client with rate-limiting
    │   └── ingest_league.py        # Incremental match & heatmap downloader with checkpointing
    ├── etl/
    │   ├── load_raw_to_db.py       # Idempotent JSON -> DuckDB loader & multi-feed deduplication
    │   ├── build_analytics.py      # Monte Carlo xPts, PAdj metrics, rolling views & Parquet export
    │   ├── scouting_engine.py      # Tactical role classifier & z-score cosine similarity engine
    │   ├── deep_analysis.py        # Minute-by-minute stints, ON/OFF, duos & pre-shot game state
    │   ├── prematch_scouting.py    # 20-team situational & time-band rankings for match prep
    │   └── team_styles.py          # 6-axis multivariate playstyle indices & archetypes
    ├── viz/
    │   ├── theme.py                # Shared dark-mode corporate design system
    │   ├── shotmaps.py             # Vertical pitch + frontal goal-mouth shotmaps (mplsoccer)
    │   ├── heatmaps.py             # KDE + zoned player heatmaps
    │   ├── pizza_plots.py          # Role-specific percentile PyPizza charts & comparators
    │   ├── team_trends.py          # Dual-panel rolling NPxG & cumulative xPts trends
    │   ├── match_center.py         # Match shotmaps & stint-highlighted momentum curves
    │   ├── build_tv_onoff_html.py  # 100% offline interactive HTML/SVG generator
    │   ├── tv_deck_charts.py       # High-DPI analytical figures for executive reporting
    │   ├── build_tv_presentation.py# Automated 14-slide PowerPoint generator (python-pptx)
    │   └── generate_report_pack.py # Batch visual report exporter
    └── app/
        ├── dashboard.py            # Main Streamlit application (4-section navigation, 10 views)
        ├── simple_overview_view.py # Simple-to-advanced metrics bridge (non-technical view)
        ├── team_styles_view.py     # League playstyle radar & archetype explorer
        ├── era_comparator_view.py  # Before/After regime-change & schedule-difficulty comparator
        └── scatter_gallery.py      # 7 interactive role-based EDA scatter maps
```

---

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
playwright install chromium
```

### 2. Run the Full Analytical Pipeline
```bash
# Full incremental run (ingestion -> ETL -> analytics -> scouting -> visualizations)
python run_pipeline.py

# Re-run analytical, statistical, and visualization layers from cached raw data
python run_pipeline.py --skip-scrape

# Rebuild analytics & Parquet exports only (fastest iteration)
python run_pipeline.py --skip-scrape --skip-viz
```

### 3. Launch Interactive Dashboards & Offline Deliverables
```bash
# Launch the 10-view Streamlit dashboard
streamlit run src/app/dashboard.py

# Generate the 100% offline interactive HTML/SVG explorer
python -m src.viz.build_tv_onoff_html

# Generate the automated 14-slide PowerPoint executive deck
python -m src.viz.build_tv_presentation
```

---

## Documentation
- **[Power BI Star Schema & DAX Guide](docs/powerbi_setup.md):** table relationships, ready-to-use DAX measures, and dashboard page blueprints over `data/exports/parquet/`.
- **[Metrics & Statistical Reference Guide](docs/guia_metricas_y_graficos.md):** detailed mathematical definitions and interpretation examples for every metric (`xG`, `NPxG`, `xGOT`, `xPts` Monte Carlo, `PAdj`, `Field Tilt`, `PPDA proxy`, `ON/OFF` confounder controls, and cosine similarity).

---

## Changelog & Methodological Hardening
- **v2.6 — Stoppage-Time & Micro-Cameo ON/OFF Hardening (`src/etl/deep_analysis.py`, `src/app/dashboard.py`):**
  - Computed real match duration (`actual_end_min`) per match from momentum, shot, and non-period incident timestamps (`time + added_time`), eliminating 90' clamping bias for late substitutes.
  - Added configurable **micro-cameo exclusion (`stint_minutes < 10'`)** from individual ON samples without discarding those minutes from global match totals or misattributing them to OFF.
  - Verified all `p90` metrics strictly use global **ratio-of-sums** (`SUM(xG) × 90 / SUM(minutes)`), persisted raw totals (`npxg_on_raw`, `npxga_on_raw`), and added visual low-sample guards in Streamlit prioritizing raw totals over extrapolated `p90` rates.
  - Synchronized default filters (`11v11` + `ALL`) and dynamic matchday counters between Streamlit and the offline HTML/SVG explorer.

---

## Disclaimer
This project was developed strictly for **educational, research, and portfolio purposes** using publicly accessible match statistics. No raw scraped datasets or proprietary databases are distributed in this repository.
