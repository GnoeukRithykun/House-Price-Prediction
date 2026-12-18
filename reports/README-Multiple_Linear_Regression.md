# House Price Prediction — Multiple Linear Regression

## Project overview

This project predicts residential sale prices (`SalePrice`) using a Multiple Linear Regression pipeline. Ridge Regression is included as an additional comparison; it does not replace the assigned MLR model.

## Dataset and supplied split

The exact four train/validation pickle files supplied for this project are included in `data/raw/`:

| File | Rows | Purpose |
|---|---:|---|
| `X_train.pkl` | 1,168 | Training features |
| `y_train.pkl` | 1,168 | Training target (`SalePrice`) |
| `X_val.pkl` | 292 | Held-out validation features |
| `y_val.pkl` | 292 | Held-out validation target (`SalePrice`) |

The target files were successfully opened and checked: they contain numeric, non-missing `SalePrice` values with the expected row counts. The feature files were provided in a pandas 3.x pickle format. They could not be loaded in the current validation environment (pandas 2.2.3), so the notebook has been configured for pandas 3.x. The feature data has not been changed or substituted.

**Dataset source URL:** Not present in the supplied project materials. Add the verified source link if your course requires it; it has not been guessed.

## Notebook workflow

Open `notebooks/Multiple_Linear_Regression.ipynb`. It contains:

1. A manual simple linear regression calculation and a scikit-learn check.
2. Exploratory analysis and visualizations.
3. Feature engineering (`HouseAgeAtSale`, `YearsSinceRemodel`, `TotalBathrooms`).
4. Numeric imputation and categorical imputation/one-hot encoding in a scikit-learn pipeline.
5. Five-fold cross-validation and model selection for Multiple Linear Regression.
6. Training/validation metrics (MAE, RMSE, R²), coefficient analysis and residual diagnostics.
7. An additional Ridge Regression cross-validation comparison.
8. An example prediction on a held-out validation row.

The notebook checks that the provided train/validation split is aligned and has the expected sizes. It does not create a new split.

## Installation and execution

Use Python 3.11 or newer, then from the project root run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/Multiple_Linear_Regression.ipynb`, then choose **Kernel → Restart & Run All**. The pandas 3.x requirement is important: the supplied feature pickle files use pandas 3.x string-dtype serialization.

## Generated artifacts

After a successful full notebook run, the notebook saves:

- `models/Multiple_Linear_Regression.pkl` — fitted MLR scikit-learn pipeline, serialized with joblib (the `.pkl` extension is retained as requested).
- `models/house_price_ridge.joblib` — fitted Ridge comparison pipeline.
- CSV evaluation results and validation predictions in `results/`.
- Figures in `figures/`.

The trained MLR model is **not yet included** in this archive: the feature pickles could not be deserialized in the available pandas 2.2.3 runtime, and therefore a fresh model fit could not be honestly verified. Run the notebook in the pinned pandas 3.x environment to generate it.

## Existing result files

The `results/` CSV files and figures are retained from the previously supplied project. They are not represented as newly recomputed in this update. Re-run the notebook to refresh them against the four included input files.

## Notes and limitations

- Linear regression models additive linear effects and may not capture nonlinear relationships or interactions.
- Outliers and correlated predictors can affect errors and coefficient stability.
- Validation metrics describe this supplied split and may not generalize to other housing markets or time periods.
- Pickle/joblib files should only be loaded from trusted sources.

## Project structure

```text
House_Price_Prediction_MLR_Project_fixed/
├── README.md
├── README-Multiple_Linear_Regression.md
├── requirements.txt
├── notebooks/
│   └── Multiple_Linear_Regression.ipynb
├── data/raw/
│   ├── X_train.pkl
│   ├── X_val.pkl
│   ├── y_train.pkl
│   └── y_val.pkl
├── models/
├── results/
└── figures/
```

## AI assistance

AI tools assisted with code review, project organization, and documentation. Review the final notebook outputs and verify any required dataset attribution before submission.
