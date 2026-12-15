<<<<<<< HEAD
# House-Price-Prediction
=======
# House Price Prediction — Decision Tree Regressor

## 1. Project Overview

This project aims to predict house prices using Machine Learning.

My individual task is to develop, train, and evaluate a **Decision Tree Regressor** model using the House Prices dataset.

The model learns patterns from different house features and uses them to predict the estimated sale price.

I selected Decision Tree Regressor because it is beginner-friendly, easy to understand, and can be explained using decision rules.

## 2. Dataset Information

- **Dataset:** House Prices — Advanced Regression Techniques
- **Source:** [Kaggle - House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- **Original Dataset:** 1,460 rows
- **Target Variable:** `SalePrice`
- **Input Features:** 79 features

### Shared Dataset

The team provided four cleaned and split CSV files inside `data/processed/`.

| File | Rows | Description |
|---|---:|---|
| `X_train.csv` | 1,168 | Training input features |
| `X_val.csv` | 292 | Validation input features |
| `y_train.csv` | 1,168 | Training target values |
| `y_val.csv` | 292 | Validation target values |

The shared dataset was used without splitting the data again.

## 3. Project Structure

```text
house-price-prediction-final/
│
├── app/
│   └── .gitkeep
├── data/
│   ├── raw/
│   │   └── train.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_val.csv
│       ├── y_train.csv
│       └── y_val.csv
├── models/
│   └── lyhim_decision_tree.pkl
├── notebooks/
│   ├── decision_tree.ipynb
│   └── decision_tree_model_evaluation.ipynb
├── results/
│   └── lyhim_decision_tree_results.csv
├── slides/
│   └── .gitkeep
├── README.md
└── requirements.txt
```

## 4. Machine Learning Algorithm

### Decision Tree Regressor

Decision Tree Regressor is a supervised Machine Learning algorithm used to predict numerical values.

It works by splitting data into smaller groups based on feature values. Each decision helps the model estimate the house price.

For example, the model can learn from features such as:

- `OverallQual`: Overall quality of the house.
- `GrLivArea`: Above-ground living area.
- `TotalBsmtSF`: Total basement area.
- `GarageCars`: Garage capacity.

The model uses these features to predict `SalePrice`.

## 5. Data Preprocessing

The shared dataset contains:

- **36 Numerical Features**
- **43 Categorical Features**
- **79 Total Input Features**

I used a Scikit-learn `Pipeline` and `ColumnTransformer` to prepare the data.

### Numerical Features

Numerical features were passed through without additional transformation.

### Categorical Features

Categorical features were converted into numerical representations using `OneHotEncoder`.

I also used:

```python
handle_unknown="ignore"
```

This prevents errors when the validation dataset contains categories that were not seen during training.

### Missing Values

I checked the training and validation datasets before model training. All missing-value counts were zero.

## 6. Initial Model Training

I trained an initial Decision Tree Regressor using the shared training dataset.

The initial model used:

- **Algorithm:** `DecisionTreeRegressor`
- **Random State:** `42`

### Initial Model Results

| Metric | Result |
|---|---:|
| Training R² | 1.0000 |
| Validation R² | 0.7611 |
| MAE | $27,139.43 |
| RMSE | $42,804.70 |

The initial model showed overfitting because its training R² was much higher than its validation R².

## 7. Hyperparameter Tuning

To improve the model and reduce overfitting, I used `GridSearchCV` with 5-fold cross-validation.

I searched the following hyperparameters:

| Hyperparameter | Values Tested |
|---|---|
| `max_depth` | 3, 5, 7, 10, None |
| `min_samples_split` | 2, 5, 10 |
| `min_samples_leaf` | 1, 5, 10 |

A total of 45 parameter combinations were tested using 5-fold cross-validation, resulting in 225 model fits.

### Best Hyperparameters

| Parameter | Best Value |
|---|---|
| `max_depth` | None |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 10 |

**Best Cross-Validation R² Score: 0.7374**

The selected model requires at least 10 samples in each leaf. This helps prevent the tree from creating overly small groups.

`GridSearchCV` automatically refitted the selected best model using the full training dataset. The validation dataset was not used for hyperparameter tuning.

## 8. Final Model Evaluation

After hyperparameter tuning, I evaluated the best model using the validation dataset.

### Best Decision Tree Results

| Evaluation Metric | Result |
|---|---:|
| Training R² | 0.8738 |
| Validation R² | 0.7954 |
| MAE | $24,282.42 |
| RMSE | $39,615.03 |

### Evaluation Metric Explanation

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted house prices.
- **RMSE (Root Mean Squared Error):** Measures prediction errors and gives greater influence to larger errors.
- **R² Score:** Measures how much variation in house prices is explained by the model.

The final validation R² score was **0.7954**, meaning the model explains approximately **79.54% of the variation** in house prices on the validation dataset.

## 9. Baseline Model Comparison

I used `DummyRegressor(strategy="mean")` as the baseline model.

The baseline predicts the average house price from the training dataset for every validation sample.

| Model | Validation R² |
|---|---:|
| Dummy Regressor (Baseline) | -0.0009 |
| Decision Tree Regressor | 0.7954 |

The Decision Tree Regressor performed substantially better than the baseline model based on the validation R² score.

## 10. Overfitting Analysis

I compared the training and validation R² scores before and after hyperparameter tuning.

| Model | Training R² | Validation R² | Difference |
|---|---:|---:|---:|
| Initial Decision Tree | 1.0000 | 0.7611 | 0.2389 |
| Tuned Decision Tree | 0.8738 | 0.7954 | 0.0784 |

The difference decreased from **0.2389 to 0.0784** after tuning.

This indicates that hyperparameter tuning helped reduce overfitting and improved the model's ability to predict unseen data.

## 11. Feature Importance

Feature Importance helps identify which input features contributed most to the Decision Tree's predictions.

### Top 10 Important Features

| Feature | Importance |
|---|---:|
| OverallQual | 72.80% |
| GrLivArea | 10.28% |
| TotalBsmtSF | 3.01% |
| BsmtFinSF1 | 2.47% |
| 1stFlrSF | 1.74% |
| BedroomAbvGr | 1.57% |
| GarageArea | 1.15% |
| GarageCars | 1.10% |
| GarageType_Detchd | 0.94% |
| WoodDeckSF | 0.79% |

`OverallQual` was the most important feature, with an importance score of approximately **72.80%**.

This indicates that the model relied heavily on overall house quality when making predictions.

## 12. Model Visualizations

The project includes two main visualizations.

### 1. Decision Tree Visualization

A visualization showing the first three levels of the trained Decision Tree. It helps explain how the model makes decisions based on feature values.

### 2. Actual vs. Predicted House Prices

A scatter plot comparing actual house prices with predicted house prices.

Points closer to the diagonal reference line indicate predictions closer to the actual prices.

## 13. Saved Model and Results

The trained model and evaluation results are saved in the project folders.

| File | Description |
|---|---|
| `models/lyhim_decision_tree.pkl` | Saved best Decision Tree model |
| `results/lyhim_decision_tree_results.csv` | Saved model evaluation results |
| `notebooks/decision_tree.ipynb` | Model training, preprocessing, tuning, and visualization |
| `notebooks/decision_tree_model_evaluation.ipynb` | Model evaluation and results reporting |

The saved model can be loaded later using Joblib without training the model again.

Example:

```python
import joblib

best_model = joblib.load(
    "../models/lyhim_decision_tree.pkl"
)
```

## 14. Installation and Setup

### Requirements

- Python 3
- Required Python libraries listed in `requirements.txt`

### Install Dependencies

Open a terminal in the project root directory and run:

```bash
pip install -r requirements.txt
```

### Run the Notebooks

1. Open the project folder in VS Code.
2. Open the `notebooks` folder.
3. Open `decision_tree.ipynb` to train and tune the model.
4. Open `decision_tree_model_evaluation.ipynb` to evaluate the saved model.
5. Make sure the required dataset files are available in the correct folders.
6. Run all cells from top to bottom.

## 15. Conclusion

In this individual project, I developed and evaluated a Decision Tree Regressor to predict house prices.

I used Pipeline, OneHotEncoder, and GridSearchCV to prepare the data and tune the model.

The final model achieved:

- **Validation R² Score:** 0.7954
- **MAE:** $24,282.42
- **RMSE:** $39,615.03

The model performed substantially better than the baseline model. Hyperparameter tuning also helped reduce overfitting.

The most important feature was `OverallQual`, which contributed approximately 72.80% of the model's feature importance.

This project helped me understand the Machine Learning workflow, including data preprocessing, model training, hyperparameter tuning, evaluation, and prediction using Decision Tree Regressor.
>>>>>>> a3d4aa0 (Update README with project documentation)
