# House Price Prediction Using Machine Learning

## 1. Project Overview

This project aims to predict residential house prices using Machine Learning techniques. It uses housing characteristics such as overall quality, living area, garage capacity, basement size, and year built to estimate the selling price of a house.

The project uses the **House Prices – Advanced Regression Techniques** dataset from Kaggle.

The main objective is to build and evaluate machine learning models that can predict house prices accurately and support data-driven decisions in the real estate business.

## 2. Business Problem

Accurately estimating house prices is important for buyers, sellers, and real estate companies.

Traditional property valuation can be time-consuming and subjective. Machine Learning can help estimate property values based on historical housing data.

This project addresses the following question:

**Can we predict a house's selling price using its characteristics and historical housing data?**

## 3. Dataset

**Dataset:** House Prices – Advanced Regression Techniques

**Source:** Kaggle

Dataset files:

- `train.csv` – Training dataset containing house features and actual selling prices.
- `test.csv` – Testing dataset without actual selling prices.
- `data_description.txt` – Description of dataset features.
- `sample_submission.csv` – Example submission format.

Target variable:

- `SalePrice` – The actual selling price of each house.

## 4. Project Structure

```text
House-Price-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── data_description.txt
│
├── models/
│   ├── preprocessor.joblib
│   └── random_forest_model.joblib
│
├── notebooks/
│   ├── 01_data_exploration_complete.ipynb
│   ├── 02_data_preprocessing_complete.ipynb
│   ├── 03_random_forest.ipynb
│   └── 04_model_evaluation.ipynb
│
├── outputs/
│   ├── preprocessed_data.joblib
│   └── submission.csv
│
├── reports/
│
├── src/
│   ├── random_forest.py
│   └── evaluate_models.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 5. Machine Learning Workflow

The project follows these main steps:

### Step 1: Data Exploration

- Load and inspect the training and testing datasets.
- Understand feature distributions.
- Identify missing values and duplicates.
- Explore relationships between house features and selling prices.
- Analyze correlations and important variables.

### Step 2: Data Preprocessing

- Separate input features and target variable.
- Remove unnecessary identifier columns.
- Handle missing numerical values using median imputation.
- Handle missing categorical values.
- Apply One-Hot Encoding to categorical features.
- Split the training data into training and validation sets.

### Step 3: Model Training

The assigned model is **Random Forest Regressor**.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make predictions.

The model uses the following configuration:

- Number of estimators: 300
- Random state: 42
- Maximum features: 0.8
- Minimum samples per leaf: 1
- Number of CPU jobs: -1

### Step 4: Model Evaluation

The model is evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted house prices.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while giving larger errors more weight.
- **R² Score:** Measures how much variation in house prices is explained by the model.

### Step 5: Prediction

The trained model predicts house prices for the Kaggle testing dataset and generates a `submission.csv` file.

## 6. Random Forest Model Results

The current validation results are:

| Evaluation Metric | Training | Validation |
|---|---:|---:|
| MAE | $6,428.98 | $17,340.12 |
| R² Score | 0.9796 | 0.8908 |

**Interpretation:**

- The validation MAE indicates an average absolute prediction error of approximately $17,340.
- The validation R² score of 0.8908 indicates that the model explains approximately 89.08% of the variation in validation house prices.
- The difference between training and validation performance suggests some overfitting.

These results indicate promising predictive performance, although further improvements may be possible.

## 7. Feature Importance

The Random Forest model identifies the following important features:

1. OverallQual
2. GrLivArea
3. GarageCars
4. TotalBsmtSF
5. 2ndFlrSF
6. BsmtFinSF1
7. 1stFlrSF
8. YearBuilt
9. GarageArea
10. LotArea

**Key finding:**

OverallQual is the most important feature in the current Random Forest model, with an importance score of approximately 0.483.

This suggests that the overall quality of a house is a particularly useful predictor of its selling price.

Feature importance indicates predictive usefulness, not necessarily a causal relationship.

## 8. Technologies Used

- Python 3.14.2
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn 1.9.1
- Joblib
- Jupyter Notebook
- Visual Studio Code

## 9. Installation and Setup

### Step 1: Clone the repository

```bash
git clone <repository-url>
```

### Step 2: Navigate to the project directory

```bash
cd House-Price-Prediction
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the notebooks in order

1. `01_data_exploration_complete.ipynb`
2. `02_data_preprocessing_complete.ipynb`
3. `03_random_forest.ipynb`
4. `04_model_evaluation.ipynb`

Run the notebooks in order because later notebooks depend on files generated by earlier notebooks.

## 10. Limitations and Future Improvements

Although the Random Forest model demonstrates promising results, several improvements can be explored:

- Hyperparameter tuning to improve model performance.
- Feature engineering to create more informative variables.
- Outlier analysis and treatment.
- Comparison with other regression algorithms.
- Cross-validation for more reliable performance estimates.
- Further investigation of the training-validation performance gap.

## 11. Conclusion

This project demonstrates how Machine Learning can be applied to real estate price prediction.

The Random Forest Regressor achieved a validation R² score of 0.8908 and a validation MAE of approximately $17,340.

The results show that housing characteristics can provide useful information for estimating residential property prices.

The project also demonstrates the importance of data exploration, preprocessing, model training, evaluation, and feature importance analysis in developing a Machine Learning solution.

---

**Project:** House Price Prediction  
**Machine Learning Model:** Random Forest Regressor  
**Target Variable:** SalePrice  
**Dataset:** Kaggle – House Prices: Advanced Regression Techniques
