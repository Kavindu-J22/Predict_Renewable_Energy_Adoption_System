# Technical Architecture & System Implementation Document
## Predict Renewable Energy Adoption System (K134)

This document provides a comprehensive technical overview of the **Predict Renewable Energy Adoption System**. It outlines the user flow, system architecture, technical implementation details, and step-by-step instructions for running and maintaining the pipeline.

---

## 1. System Architecture

The system is designed as a modular, dual-track data science pipeline. It ingests historical macroeconomic panel data, cleans and processes it, runs econometric and machine learning models in parallel, and visualizes the results on an interactive dashboard. In addition, it supports a robustness track for sub-sample analysis.

### Architectural Diagram

```mermaid
graph TD
    %% Data Ingestion
    subgraph Data Ingestion [Data Ingestion & Merging]
        A1[Renewable Energy Adoption Excel] --> B[Data Merger]
        A2[Financial Development Excel] --> B
        A3[GDP per Capita Excel] --> B
        A4[Trade Openness Excel] --> B
        A5[FDI Excel] --> B
        A6[Urbanization Excel] --> B
        A7[Inflation Excel] --> B
        A8[Energy Intensity Excel] --> B
        A9[CO2 Emissions CSV] --> B
    end

    %% Preprocessing Pipeline
    subgraph Preprocessing [Preprocessing Pipeline]
        B --> C[Panel Index Builder 2000-2021]
        C --> D[Linear Interpolation by Country]
        D --> E[Winsorization of FDI & Inflation]
        E --> F1[master_dataset_unscaled.csv]
        E --> F2[StandardScaler]
        F2 --> F3[master_dataset_scaled.csv]
    end

    %% Modeling Track
    subgraph Modeling [Dual-Track Modeling Pipeline]
        F1 --> G1[Track A: Panel Econometrics]
        F3 --> G2[Track B: Machine Learning]
        
        G1 --> H1[Pooled OLS]
        G1 --> H2[Fixed Effects FE]
        G1 --> H3[Random Effects RE]
        
        H2 & H3 --> I[Hausman Specification Test]
        I --> J1[Extract RE/FE Test Predictions 2016-2021]
        J1 --> K1[econometric_results.json]
        
        G2 --> H4[Linear Regression]
        G2 --> H5[Ridge Regression]
        G2 --> H6[Random Forest]
        G2 --> H7[XGBoost]
        
        H4 & H5 & H6 & H7 --> J2[Train 2000-2015 / Test 2016-2021 Predictions]
        J2 --> K2[ml_results.json]
        H4 & H5 & H6 & H7 --> K3[models/*.pkl Serialized Models]
    end

    %% Robustness Checks
    subgraph Robustness [Robustness Sub-Sample Track]
        F1 --> R1[World Bank Country Classifications]
        R1 --> R2[advanced_countries List]
        R2 --> R3[Segmented Panel Regressions]
        R3 --> R4[robustness_results.json]
    end

    %% Streamlit UI
    subgraph Visualization [Interactive UI Dashboard]
        K1 & K2 & R4 --> L[Streamlit Engine app.py]
        F1 & F3 --> L
        K3 --> L
        L --> M1[Tab 1: Global Insights Map & Metrics]
        L --> M2[Tab 2: Country-Specific Historical & Forecast Trends]
        L --> M3[Tab 3: Model Performance Benchmarks & Residual Boxplot]
        L --> M4[Tab 4: Robustness Checks & Sub-Sample Coefficients Chart]
    end
```

---

## 2. User & Data Flow

1. **Ingestion & Integration**: The system reads eight Excel files from the World Bank and a CO2 Emissions CSV dataset. It melts them into a uniform long-panel format and merges them by `Country Code` and `Year`.
2. **Missing Data Resolution**: A complete Cartesian product of all unique countries and years (2000–2021) is built. Missing observations are imputed via country-wise linear interpolation.
3. **Outlier Mitigation**: FDI and Inflation series undergo Winsorization at the 2.5% and 97.5% percentiles to restrict extreme macro-shocks (e.g., hyperinflation or anomalous corporate restructurings).
4. **Pipeline Output**: The clean unscaled dataset is exported to `master_dataset_unscaled.csv` (used for panel econometrics), and a standardized version (via Scikit-learn's `StandardScaler`) is exported to `master_dataset_scaled.csv` (used for machine learning).
5. **Dual-Track Modeling**:
   - **Track A (Econometrics)**: Runs Pooled OLS, Fixed Effects, and Random Effects. It computes the **Hausman Test** to statistically identify the optimal specification. Predictions and fit statistics are written to `econometric_results.json`.
   - **Track B (Machine Learning)**: Trains four models (Linear Regression, Ridge, Random Forest, XGBoost) on pre-2016 data and tests them on 2016–2021 data. Metrics and forecast arrays are stored in `ml_results.json` and joblib files.
6. **Robustness Track**:
   - Queries the World Bank API for each of the 165 country codes to classify countries by income level (HIC, UMC, LMC, LIC) and development status (Advanced vs. Developing).
   - Fits OLS, Fixed Effects, and Random Effects regressions on each subset to observe coefficient stability. Results are written to `robustness_results.json`.
7. **Dashboard Interaction**: The user launches the Streamlit UI, exploring global averages, filtering individual country histories, comparing predicted paths, or triggering manual preprocessing/retraining/robustness checks from the sidebar.

---

## 3. Directory Structure

```text
Predict_Renewable_Energy_Adoption_System/
│
├── Datasets/                                 # Raw input data
│   ├── RenewableEnergy_Adoption.xlsx
│   ├── Financial_Development.xlsx
│   ├── GDP_per_capita.xlsx
│   ├── Trade_Openness.xlsx
│   ├── Foreign_Direct_Investment.xlsx
│   ├── Urbanization.xlsx
│   ├── Inflation.xlsx
│   ├── Energy_Intensity.xlsx
│   └── co-emissions-per-capita/
│       └── co-emissions-per-capita.csv
│
├── models/                                   # Serialized ML model binaries
│   ├── Linear_Regression.pkl
│   ├── Ridge_Regression.pkl
│   ├── Random_Forest.pkl
│   └── XGBoost.pkl
│
├── preprocessing.py                          # Data cleaning & engineering pipeline
├── modeling.py                               # Model fitting, evaluation & exports
├── robustness_analysis.py                    # Robustness and sub-sample panel regressions
├── app.py                                    # Streamlit dashboard UI
├── requirements.txt                          # Package dependencies
├── master_dataset_unscaled.csv               # Imputed panel dataset
├── master_dataset_scaled.csv                 # Standardized panel dataset
├── country_metadata.json                     # Cached country income classifications
├── econometric_results.json                  # Track A panel model parameters & test performance
├── robustness_results.json                   # Sub-sample regression coefficients & p-values
└── ml_results.json                           # Track B machine learning predictions & metrics
```

---

## 4. Code Implementation Details

### A. Preprocessing Pipeline: [preprocessing.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/preprocessing.py)
This script is responsible for standardizing column headers, structural melting, missing value handling, outlier winsorization, and scaling.

Key components:
* **`process_wb_data`**: Standardizes year columns, handles missing notation (`..` replaced by `NaN`), melts from wide-panel to long-panel layout.
* **Master Merge**: Merges the 8 World Bank Excel tables with the CO2 emissions dataset.
* **Complete Index Construction**: Constructs a complete multi-index containing all possible country-year pairs between 2000 and 2021.
* **Interpolation**: Grouping by `Country Code`, it applies `interpolate(method='linear', limit_direction='both')` to reconstruct continuous country trajectories.
* **Outlier Winsorization**: Implements `scipy.stats.mstats.winsorize` on Inflation and FDI columns to clamp extreme outliers.
* **Standardization**: Standardizes independent features using `StandardScaler`.

---

### B. Modeling Pipeline: [modeling.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/modeling.py)
This script fits the regressions, evaluates predictive parameters, runs diagnostic checks, and runs machine learning algorithms.

Key components:
* **`hausman_test`**: Computes the Hausman test statistic using the parameter vectors and covariance matrices from FE and RE models.
* **`run_econometric_models`**: Establishes OLS, Fixed Effects, and Random Effects regressions on unscaled data, performs the Hausman test, and exports test results.
* **`run_ml_models`**: Fits Linear Regression, Ridge, Random Forest, and XGBoost on scaled data, saves model pickles, and exports predictions.

---

### C. Robustness Checks: [robustness_analysis.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/robustness_analysis.py)
This script performs sub-sample analysis on country segments.

Key components:
* **`get_country_metadata`**: Queries the World Bank API (`http://api.worldbank.org/v2/country/{code}?format=json`) to fetch income classifications. Caches results to `country_metadata.json`.
* **Sub-sample partitioning**: Splits the dataset into High-Income, Upper-Middle, Lower-Middle, Low-Income, Advanced, and Developing groups.
* **Segmented regressions**: Fits OLS, Fixed Effects, and Random Effects for each sub-sample, writing details to `robustness_results.json` and printing coefficient summary tables.

---

### D. UI Dashboard: [app.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/app.py)
This file renders the graphical user interface.

Key features:
* **Sidebar Controls**:
  * File uploader for data updates.
  * Trigger buttons to programmatically run `preprocessing.py`, `modeling.py`, and `robustness_analysis.py` using Python subprocesses.
* **Tab 1: Global Insights**: Metric cards, average global transition line chart, interactive choropleth map, top/bottom 10 bars, and a Pearson correlation matrix heatmap.
* **Tab 2: Country-Specific Analysis**: Country selector (including a aggregated "World" option), historical data tables, and timeline charts overlaying historical actuals and 2016-2021 model forecasts.
* **Tab 3: Model Performance**: Unified benchmark tables and residual boxplots.
* **Tab 4: Robustness & Sub-Samples**:
  * Interactive coefficient table for OLS, Fixed Effects, or Random Effects across all 7 sub-samples.
  * Grouped bar chart comparing coefficients across segments. Bars corresponding to statistically insignificant coefficients ($p \ge 0.05$) are automatically faded (opacity=0.35) for quick visual scanning.
  * Dynamic economic explanations of sign reversals (e.g., Environmental Kuznets Curve).

---

## 5. Execution & Deployment Guide

### Prerequisites
Make sure python is installed (preferably version 3.10+).

### Step 1: Install Dependencies
Open your shell (e.g., PowerShell) and run:
```powershell
pip install -r requirements.txt
```

### Step 2: Initialize / Re-run Data Preprocessing
Generate the clean unscaled and scaled datasets:
```powershell
python preprocessing.py
```

### Step 3: Run Modeling and Serialization
Train the regressions and machine learning models:
```powershell
python modeling.py
```

### Step 4: Run Robustness Analysis
Fetch World Bank classifications and run sub-sample panel regressions:
```powershell
python robustness_analysis.py
```

### Step 5: Start the Streamlit Dashboard
Launch the web interface locally:
```powershell
streamlit run app.py
```
This command starts a local server (typically at `http://localhost:8501`) and opens the dashboard in your default web browser.

---
*End of Technical Document*
