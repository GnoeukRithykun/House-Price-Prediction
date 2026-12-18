# House Price Prediction – SVR

## Business question

Can we predict the sale price of a house in Ames, Iowa from its features (size, quality, location, age, etc.), so that buyers, sellers and agents can estimate a fair price?

> Team members: please make this match the business question in the team README.

## Dataset

- **Name:** Ames Housing dataset (Kaggle "House Prices – Advanced Regression Techniques" version).
- **Kaggle link:** [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- **Original source:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education. [Journal of Statistics Education](http://jse.amstat.org/v19n3/decock.pdf)
- **Target:** `SalePrice`
- **Shared split used by the team:** 1,168 training rows and 292 held-out rows (79 input features). I did not create my own split.
  - Files: `data/X_train.csv`, `data/y_train.csv`, `data/X_val.csv`, `data/y_val.csv`
  - The held-out files are named `X_val` / `y_val`. In the results below this set is called the **test (validation) set**. *To confirm with the team that this is the agreed shared test set.*

## Who responsible on this model

| Name             | Student ID | Model / Role                            |
| ---------------- | ---------- | ------------------------------------    |
| Chean Sovanreach | IDTB110304 | SVR (this repository – individual work) |

## Model: Support Vector Regression (SVR)

- **Algorithm:** SVR with the RBF kernel
- **Preprocessing:** `StandardScaler` (numeric features) + `OneHotEncoder` (categorical features), inside a scikit-learn `Pipeline`. The target is scaled with `TransformedTargetRegressor`.
- **Tuning:** `GridSearchCV`, 5-fold cross-validation, scoring = negative MAE, searching 64 combinations of `C` [1, 10, 100, 1000], `epsilon` [0.01, 0.1, 0.5, 1.0] and `gamma` [scale, auto, 0.01, 0.1].
- **Best parameters:** `C=10`, `epsilon=0.01`, `gamma=auto`

A simple explanation of SVR, the RBF kernel, why it was chosen, and its strengths and weaknesses is inside the notebook.

## Results

| Metric | Training  | Cross-validation (5-fold) | Test (validation) |
| ------ | --------  | ------------------------- | ----------------- |
| MAE    | 4,618.90  | 14,925.29                 | 15,546.91         |
| RMSE   | 14,563.14 | –                         | 26,919.88         |
| R²     | 0.9644    | 0.8549                    | 0.9055            |

- **Training time:** about 0.5 seconds for one fit of the final model (grid search with 320 fits: about 68 seconds). Times depend on the computer.
- **Baseline (untuned SVR):** MAE 59,518.46, R² −0.0241, so tuning improved the result a lot.
- **Overfitting check:** moderate overfitting. Training MAE is about 3.4× lower than validation MAE, but validation R² is still high (0.9055) and cross-validation MAE (14,925.29) is close to the validation MAE.
- **Limitation:** SVR with the RBF kernel has no built-in feature importance, so this project does not report one.

Full results table: `results/svr_evaluation.csv` (model name, best parameters, training score, cross-validation score, test score, other metrics and training time).

## Project structure

```text
house prediction/
├── data/                 shared train / validation files
├── notebooks/
│   └── SVR_House_Price_Prediction.ipynb   main notebook
├── models/
│   └── final_svr_model.pkl                saved final model
├── results/
│   ├── svr_evaluation.csv                 full results table
│   ├── svr_predictions.csv                actual vs predicted prices
│   ├── svr_actual_vs_predicted.png
│   └── svr_train_vs_validation.png
├── requirements.txt
└── README.md
```

## How to run

1. Install Python 3.10 or newer.

2. Open a terminal in the project folder and install the libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Start Jupyter:

   ```bash
   jupyter notebook
   ```

4. Open `notebooks/SVR_House_Price_Prediction.ipynb` and choose **Run All** (run the cells from top to bottom). The grid search takes about 1–2 minutes.

5. The notebook saves the model to `models/` and the results to `results/`.

Keep the `data`, `models`, `notebooks` and `results` folders in their current places so the file paths in the notebook work.

## AI Support

- **Claude (Anthropic):** used to help explain SVR, improve the notebook explanations, add the training / overfitting / training-time checks, and write this README. All results were produced by running the code in the notebook.
