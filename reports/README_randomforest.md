# House Price Prediction — Random Forest Regressor

## 1. Project Overview

This project aims to predict house prices using Machine Learning.

My individual responsibility is to develop, train, and evaluate a **Random Forest Regressor** model using the Ames Housing Dataset.

The model learns relationships between house characteristics and their selling prices to estimate the price of a house.

Random Forest combines multiple Decision Trees to improve prediction accuracy and reduce overfitting compared with a single unrestricted Decision Tree.

## 2. Dataset Information

- **Dataset:** House Prices — Advanced Regression Techniques
- **Source:** [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- **Original training records:** 1,460
- **Input features:** 79
- **Target variable:** `SalePrice`

### Shared Dataset

The team uses the same training and validation datasets.

| File | Records | Description |
|---|---:|---|
| `X_train.csv` | 1,168 | Training features |
| `X_val.csv` | 292 | Validation features |
| `y_train.csv` | 1,168 | Training target |
| `y_val.csv` | 292 | Validation target |

All models use the same data split to ensure a fair comparison.

## 3. Machine Learning Algorithm

### Random Forest Regressor

Random Forest is a supervised Machine Learning algorithm used for regression and classification.

It combines multiple Decision Trees and averages their predictions to produce a final result.

For example:
- Tree 1 predicts $180,000.
- Tree 2 predicts $190,000.
- Tree 3 predicts $200,000.

The Random Forest prediction is the average of the individual tree predictions.

### How It Works

1. Randomly selects samples from the training dataset.
2. Builds multiple Decision Trees.
3. Each tree learns different patterns.
4. Combines predictions from all trees.
5. Calculates the average prediction as the final house price.

### Advantages

- Captures nonlinear relationships.
- Reduces overfitting compared with an unrestricted single Decision Tree.
- Handles complex datasets.
- Provides feature importance.
- Usually performs well with limited preprocessing.

### Disadvantages

- Requires more computational resources than a single Decision Tree.
- Can take longer to train.
- More difficult to interpret than Linear Regression.
- Performance depends on hyperparameter selection.

## 4. Data Preprocessing

The dataset contains numerical and categorical features.

| Feature Type | Number of Features | Processing |
|---|---:|---|
| Numerical | 36 | Numerical preprocessing |
| Categorical | 43 | OneHotEncoder |
| Total | 79 | Combined preprocessing |

The preprocessing workflow includes:

1. Loading the shared training and validation datasets.
2. Checking missing values.
3. Separating numerical and categorical features.
4. Encoding categorical features using `OneHotEncoder`.
5. Applying the preprocessing pipeline.
6. Preparing the data for Random Forest training.

A Scikit-learn `Pipeline` and `ColumnTransformer` help organize preprocessing and model training.

## 5. Model Training

The Random Forest model was trained using the shared training dataset.

**Algorithm:** `RandomForestRegressor`

The model learns from multiple Decision Trees and combines their predictions.

The validation dataset is used to evaluate how well the model performs on unseen data.

## 6. Model Evaluation

The model was evaluated using three regression metrics.

### Evaluation Metrics

**MAE (Mean Absolute Error)**

Measures the average absolute difference between actual and predicted house prices. Lower MAE indicates better predictions.

**RMSE (Root Mean Squared Error)**

Measures prediction errors while giving larger errors more influence. Lower RMSE indicates better performance.

**R² Score**

Measures how much variation in house prices is explained by the model. A score closer to 1 generally indicates better performance.

### Random Forest Validation Results

| Metric | Result |
|---|---:|
| MAE | $17,050.39 |
| RMSE | $28,655.60 |
| R² | 0.8929 |

The validation R² score of 0.8929 means that the model explains approximately 89.29% of the variation in house prices in the validation dataset.

The model demonstrates strong predictive performance.

## 7. Model Comparison

The Random Forest model was compared with other regression algorithms trained by the team.

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Decision Tree | 24,282.42 | 39,615.03 | 0.7954 |
| Multiple Linear Regression | 20,754.29 | 31,543.57 | 0.8703 |
| Random Forest | 17,050.39 | 28,655.60 | 0.8929 |
| SVR | 15,546.91 | 26,919.88 | 0.9055 |
| Neural Network | 16,745.57 | 26,915.49 | 0.9056 |

### Comparison Findings

- Random Forest performs better than Decision Tree.
- Random Forest achieves a higher R² than Multiple Linear Regression.
- SVR achieves a lower MAE than Random Forest.
- Neural Network achieves a slightly higher R².
- Random Forest provides a strong balance between prediction accuracy and model interpretability.

## 8. Feature Importance

Random Forest provides feature importance scores to identify which features contribute most to its predictions.

Potentially important house characteristics include:

- `OverallQual`: Overall house quality.
- `GrLivArea`: Above-ground living area.
- `TotalBsmtSF`: Total basement area.
- `GarageCars`: Garage capacity.
- `YearBuilt`: Original construction year.

Use the actual feature-importance output from the executed Random Forest notebook when reporting the final ranking and scores. Do not estimate these values.

## 9. Overfitting Analysis

Overfitting occurs when a model performs very well on training data but performs worse on unseen data.

Random Forest can reduce overfitting compared with an individual Decision Tree by averaging predictions from multiple trees.

To evaluate overfitting, compare:
- Training R².
- Validation R².
- Training MAE.
- Validation MAE.

A large difference between training and validation performance may indicate overfitting. Add the actual training metrics from the notebook before submission.

## 10. Saved Model and Results

The trained model can be saved for future predictions.

| File | Description |
|---|---|
| `models/random_forest_model.joblib` | Saved Random Forest model (if present) |
| `notebooks/03_random_forest.ipynb` | Random Forest model development |
| `data/processed/X_train.csv` | Training features |
| `data/processed/X_val.csv` | Validation features |
| `data/processed/y_train.csv` | Training target |
| `data/processed/y_val.csv` | Validation target |

### Load the Saved Model

```python
import joblib

model = joblib.load("../models/random_forest_model.joblib")
```

The model path above assumes the file exists and the code is run from the `notebooks/` directory. Update the path or filename if your saved artifact is different.

## 11. Installation and Setup

### Requirements

- Python 3.10 or later
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

### Install Dependencies

From the project root directory:

```bash
pip install -r requirements.txt
```

### Run the Notebook

1. Open the project in VS Code or Jupyter Notebook.
2. Open the `notebooks` folder.
3. Open `03_random_forest.ipynb`.
4. Ensure the processed dataset files are available.
5. Run all cells from top to bottom.

## 12. Conclusion

In this individual project, I developed a Random Forest Regressor to predict house prices using the Ames Housing Dataset.

The model combines multiple Decision Trees to improve predictive performance and reduce the limitations of a single Decision Tree.

The final model achieved:

- **MAE:** $17,050.39
- **RMSE:** $28,655.60
- **R²:** 0.8929

The results demonstrate that Random Forest is an effective algorithm for house price prediction.

It performed better than Decision Tree and Multiple Linear Regression in our experiment, although SVR and Neural Network achieved slightly better validation performance on some metrics.

This project helped me understand ensemble learning, model training, data preprocessing, regression evaluation, and the practical application of Machine Learning in real estate.

## 13. Acknowledgement

Dataset source: Kaggle — House Prices: Advanced Regression Techniques.

This project was developed for educational purposes as part of a Machine Learning group project.
