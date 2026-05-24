# Technical Architecture & System Implementation Document
## Predict Renewable Energy Adoption System (K134)

This document provides a comprehensive technical overview of the **Predict Renewable Energy Adoption System**. It outlines the user flow, system architecture, technical implementation details, and step-by-step instructions for running and maintaining the pipeline.

---

## 1. System Architecture

The system is designed as a modular, dual-track data science pipeline. It ingests historical macroeconomic panel data, cleans and processes it, runs econometric and machine learning models in parallel, and visualizes the results on an interactive dashboard.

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

    %% Streamlit UI
    subgraph Visualization [Interactive UI Dashboard]
        K1 & K2 --> L[Streamlit Engine app.py]
        F1 & F3 --> L
        K3 --> L
        L --> M1[Tab 1: Global Insights Map & Metrics]
        L --> M2[Tab 2: Country-Specific Historical & Forecast Trends]
        L --> M3[Tab 3: Model Performance Benchmarks & Residual Boxplot]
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
6. **Dashboard Interaction**: The user launches the Streamlit UI, exploring global averages, filtering individual country histories, comparing predicted paths, or triggering manual preprocessing/retraining from the sidebar.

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
├── app.py                                    # Streamlit dashboard UI
├── requirements.txt                          # Package dependencies
├── master_dataset_unscaled.csv               # Imputed panel dataset
├── master_dataset_scaled.csv                 # Standardized panel dataset
├── econometric_results.json                  # Track A panel model parameters & test performance
└── ml_results.json                           # Track B machine learning predictions & metrics
```

---

## 4. Code Implementation Details

### A. Preprocessing Pipeline: [preprocessing.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/preprocessing.py)
This script is responsible for standardizing column headers, structural melting, missing value handling, outlier winsorization, and scaling.

Key components:
* **`process_wb_data` (Lines 17–40)**: Standardizes year columns (extracting integers from notations like `2000 [YR2000]`), handles missing notation (`..` replaced by `NaN`), melts from wide-panel to long-panel layout.
* **Master Merge (Lines 42–85)**: Merges the 8 World Bank Excel tables with the CO2 emissions dataset.
* **Complete Index Construction (Lines 87–98)**: Constructs a complete multi-index containing all possible country-year pairs between 2000 and 2021. This ensures that temporal gaps are formally filled with `NaN` before interpolation.
* **Interpolation (Lines 102–109)**: Grouping by `Country Code`, it applies `interpolate(method='linear', limit_direction='both')` to reconstruct continuous country trajectories.
* **Outlier Winsorization (Lines 114–120)**: Implements `scipy.stats.mstats.winsorize` on Inflation and FDI columns to clamp extreme outliers.
* **Standardization (Lines 127–142)**: Standardizes independent features using `StandardScaler` to ensure scale invariance for regularized regression (Ridge), tree models, and gradient boosters.

---

### B. Modeling Pipeline: [modeling.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/modeling.py)
This script fits the regressions, evaluates predictive parameters, runs diagnostic checks, and runs machine learning algorithms.

Key components:
* **`hausman_test` (Lines 20–41)**: Computes the Hausman test statistic using the parameter vectors and covariance matrices from FE and RE models:
  $$\chi^2 = (b_{FE} - b_{RE})' [\text{Cov}(b_{FE}) - \text{Cov}(b_{RE})]^{-1} (b_{FE} - b_{RE})$$
  It handles matrix inversion failure gracefully and outputs the $\chi^2$ statistic and asymptotic p-value.
* **`run_econometric_models` (Lines 50–134)**:
  * Restructures the unscaled dataset into a multi-indexed panel dataframe.
  * Estimates Pooled OLS, Fixed Effects, and Random Effects using the `linearmodels` library.
  * Conducts the Hausman Test to pick the optimal model.
  * Evaluates the chosen specification against the 2016–2021 test actuals, exporting metrics and predictions to `econometric_results.json`.
* **`run_ml_models` (Lines 135–189)**:
  * Partitions the standardized dataset temporally: Train (2000–2015) and Test (2016–2021).
  * Fits four algorithms (Linear Regression, Ridge, Random Forest, XGBoost).
  * Calculates train and test scores (RMSE, MAE, R²) and dumps model binaries to `models/` using `joblib`.
  * Exports all machine learning prediction arrays to `ml_results.json`.

---

### C. UI Dashboard: [app.py](file:///d:/High%20Score%20Projects%20%28Sahan%29/K134/Predict_Renewable_Energy_Adoption_System/app.py)
This file renders the graphical user interface.

Key features:
* **Sidebar Controls (Lines 56–74)**:
  * File uploader for data updates.
  * Trigger buttons to programmatically run `preprocessing.py` and `modeling.py` using Python subprocesses.
* **Tab 1: Global Insights (Lines 82–155)**:
  * KPI cards summarizing global adoption averages, the highest performing country, and the lowest performing country.
  * Plotly line trend showing the average world transition (2000-2021).
  * Interactive Plotly choropleth map showing adoption percentages worldwide.
  * Horizontal bar charts comparing the top 10 and bottom 10 countries.
  * Heatmap representing the Pearson correlation matrix between variables.
* **Tab 2: Country-Specific Analysis (Lines 157–230)**:
  * Interactive selectbox to pick a country code or "World" aggregate.
  * Formatted dataframe showing historical features.
  * Line chart plotting actual adoption and overlaying forecasted paths of all machine learning models. Splines are separated into Training and Testing phases by a vertical boundary.
* **Tab 3: Model Performance (Lines 232–299)**:
  * Formatted comparison table matching Track A and Track B models on RMSE, MAE, and R², with conditional green-color highlights for top scores.
  * Box plot showing the distribution of residuals (errors) for all models to evaluate directional bias.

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
Train the regressions and machine learning models, creating the model pickle files:
```powershell
python modeling.py
```

### Step 4: Start the Streamlit Dashboard
Launch the web interface locally:
```powershell
streamlit run app.py
```
This command starts a local server (typically at `http://localhost:8501`) and opens the dashboard in your default web browser.

---
*End of Technical Document*
