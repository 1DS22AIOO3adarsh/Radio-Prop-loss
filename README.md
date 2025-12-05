# Site Specific Radio Propagation Loss Estimation

A Streamlit app that trains and compares multiple classical and ensemble regression models to predict path loss (dB) using transmitter/receiver coordinates and environment features. This repository contains the Streamlit application, model training pipeline, and utilities to evaluate model performance (RMSE and R²).

---

## Table of Contents

* [Project Overview](#project-overview)
* [Features](#features)
* [Files in this Repository](#files-in-this-repository)
* [Requirements](#requirements)
* [Installation](#installation)
* [Running the App Locally](#running-the-app-locally)
* [Input CSV format / Expected Columns](#input-csv-format--expected-columns)
* [How the App Works](#how-the-app-works)
* [Output & Interpretation](#output--interpretation)
* [Tips & Notes](#tips--notes)
* [Troubleshooting](#troubleshooting)
* [Contributing](#contributing)
* [License](#license)

---

## Project Overview

This app loads a dataset (CSV) with Tx/Rx coordinates and other features, computes a 3D distance and trains a variety of regression models (linear models, tree-based, ensemble, XGBoost, CatBoost). The app displays a comparison table of model RMSE and R², and shows simple bar plots for quick comparison.

## Features

* Accepts user-uploaded CSV (or synthetic data when testing locally)
* Standard scaling of features and train/test split
* Trains multiple models: LinearRegression, Ridge, Lasso, ElasticNet, DecisionTree, RandomForest, GradientBoosting, AdaBoost, XGBoost, CatBoost
* Shows model performance (RMSE and R²) in a sortable table
* Visual comparison plots for RMSE and R²
* Model training result caching (to speed up repeated runs)

## Files in this Repository

* `app.py` (or your main Streamlit file) — Streamlit application and training pipeline
* `requirements.txt` — Python package list (already committed)
* `README.md` — This file

> If your main script filename is different (for example `main.py`), replace `app.py` in the run commands below with your filename.

## Requirements

This project was developed with Python 3.8+. Key dependencies are listed in `requirements.txt`. Typical packages used include:

* streamlit
* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn
* xgboost
* catboost

If you already committed `requirements.txt`, install from it to reproduce the environment.

## Installation

1. Clone the repository (if not already cloned):

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

2. Create and activate a virtual environment (recommended):

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the App Locally

Run using Streamlit:

```bash
streamlit run app.py
```

This will open the app in your browser (usually at `http://localhost:8501`). If your main script has a different name, replace `app.py` accordingly.

## Input CSV format / Expected Columns

The app expects a CSV with columns that match the features used by the app. Minimum recommended columns:

* `Tx_X`, `Tx_Y`, `Tx_Z` — Transmitter coordinates (meters)
* `Rx_X`, `Rx_Y`, `Rx_Z` — Receiver coordinates (meters)
* `LOS` — Line-of-sight indicator (0 or 1)
* `Building_Height_Avg` — Average building height in the link area
* `Azimuth_Deg` — Azimuth angle (degrees)
* `Elevation_Deg` — Elevation angle (degrees)
* `Path_Loss_dB` — Target variable (dB)

The app computes `Distance_3D` internally using Tx/Rx coordinates. If your CSV already contains `Distance_3D`, the app will still work but will recompute it (safe to include or omit).

### Example (first few columns):

| Tx_X | Tx_Y | Tx_Z | Rx_X | Rx_Y | Rx_Z | LOS | Building_Height_Avg | Azimuth_Deg | Elevation_Deg | Path_Loss_dB |
| ---- | ---- | ---- | ---- | ---- | ---- | --- | ------------------- | ----------: | ------------: | -----------: |
| 12.3 | 45.6 | 30.0 | 13.1 | 46.9 | 1.8  | 1   | 12.5                |       120.5 |          -2.3 |         98.4 |

If you don't have a CSV at hand, the app uses a synthetic dataset for quick local tests (see `get_dummy_data()` in the code).

## How the App Works

1. User uploads a CSV via the sidebar.
2. App reads the CSV, defines features and target, and computes `Distance_3D` if not present.
3. Data is split into training and test sets (80/20) with `random_state=42`.
4. Features are scaled with `StandardScaler`.
5. Multiple models are trained and evaluated on the test split.
6. Results (RMSE, R²) are shown in a table and plotted as horizontal bar charts.

The training function uses `@st.cache_resource` to cache the trained models and improve responsiveness across reruns.

## Output & Interpretation

* **RMSE (Root Mean Squared Error):** Lower is better. Indicates average magnitude of prediction errors in the same units as the target (dB).
* **R² (Coefficient of Determination):** Between −∞ and 1. Closer to 1 indicates a better fit.

Use these metrics to compare models. For production, you may want to serialize the best model (using `joblib` or `pickle`) and persist the scaler to apply the same preprocessing to new data.

## Tips & Notes

* If your dataset is large, training `n_estimators=300` RandomForest/XGBoost/CatBoost can be slow. Reduce `n_estimators` or run on a machine with more CPU cores / GPU (CatBoost & XGBoost support GPU acceleration with additional configuration).
* Ensure categorical features (if added later) are handled correctly — CatBoost can accept ordinal categories but scikit-learn models will need encoding.
* If you change the feature set, update the `X = df[[...]]` list in the training function accordingly.

## Troubleshooting

* **App fails to start:** Verify Streamlit is installed and `app.py` exists. Run `streamlit hello` to check your Streamlit installation.
* **Missing columns error:** Ensure the CSV has all columns listed in "Input CSV format". Column name typos cause KeyError.
* **Long training times / Memory errors:** Try smaller data samples or reduce ensemble `n_estimators`. Use `n_jobs=-1` on scikit-learn ensemble methods to use all CPU cores (careful with very large datasets).

## Contributing

Contributions are welcome. Typical contributions:

* Add new features or models
* Improve UI/UX of the Streamlit app
* Add unit tests and CI

Please fork the repository, create a feature branch, and open a pull request describing your changes.

## License

Specify your license here (e.g., MIT, Apache-2.0) or add a `LICENSE` file in the repo.

---

If you'd like, I can also:

* produce a compact `requirements.txt` snippet tuned to this app,
* generate a short `USAGE.md` focused on CSV formatting examples, or
* create a `deploy` checklist for hosting on Streamlit Cloud / Heroku / Docker.
