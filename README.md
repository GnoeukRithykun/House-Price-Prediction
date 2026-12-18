# House Price Prediction Using Machine Learning

A machine learning group project that predicts residential house prices using property characteristics from the **Ames Housing Dataset**. The project explores and compares five regression algorithms, evaluates their performance using a shared training and validation dataset, and demonstrates the selected model through an interactive Streamlit web application.

---

## 1. Project Overview

House prices depend on many factors, including living area, location, construction quality, number of bedrooms, garage capacity, and other property characteristics.

The goal of this project is to develop machine learning regression models that can estimate house prices based on these features.

**Main objectives:**
- Explore and understand the Ames Housing Dataset.
- Perform data cleaning and preprocessing.
- Train and evaluate five regression algorithms.
- Compare model performance using consistent evaluation metrics.
- Select a suitable model for house price prediction.
- Develop an interactive web application for making predictions.

## 2. Dataset

**Dataset:** [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

**Source:** Kaggle  
**Original training dataset:** 1,460 records  
**Original features:** 79 explanatory features and 1 target variable.

**Target variable:** `SalePrice`

The dataset contains residential property information from Ames, Iowa, including:

- Property size and living area
- Neighborhood and location
- Overall quality and condition
- Number of bedrooms and bathrooms
- Basement characteristics
- Garage information
- Construction and remodeling years

### Dataset split

The team used a shared training and validation split to ensure fair comparison between models.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,168 | 80% |
| Validation | 292 | 20% |
| Total | 1,460 | 100% |

The split was created using `train_test_split` with `random_state=42`.

## 3. Data Preprocessing

Data preprocessing was performed before model training to improve data quality and ensure that the algorithms could work with the dataset.

Main preprocessing steps:

1. **Missing value handling:** Missing values were handled according to the meaning of each feature. For example, some missing garage and basement values represent properties without those facilities.
2. **Numerical imputation:** Missing numerical values such as `LotFrontage` were filled using appropriate training-set statistics.
3. **Categorical imputation:** Missing categorical values were handled using meaningful categories or the most frequent value where appropriate.
4. **Feature adjustment:** The `Id` column was removed, and `MSSubClass` was treated as a categorical feature.
5. **Feature scaling:** `StandardScaler` was applied to numerical features where required.
6. **Categorical encoding:** `OneHotEncoder` converted categorical features into numerical representations.
7. **Consistent data splitting:** All team models used the same training and validation datasets.

The final processed dataset contains 79 original input features, which are transformed into numerical model inputs during preprocessing.

## 4. Machine Learning Algorithms

The project compares five supervised learning regression algorithms.

### 4.1 Multiple Linear Regression

Multiple Linear Regression predicts house prices by learning the relationship between several input variables and the target price.

**How it works:** It estimates coefficients for the input features and combines their contributions to produce a predicted house price.

**Strengths:**
- Simple and easy to understand.
- Fast to train.
- Provides an interpretable baseline for regression.

**Weaknesses:**
- Assumes a linear relationship between features and price.
- May not capture complex relationships between property characteristics.

### 4.2 Decision Tree Regressor

A Decision Tree Regressor predicts house prices by splitting the dataset into smaller groups based on feature values.

**How it works:** It creates decision rules that divide houses into groups and predicts a value based on the resulting leaf node.

**Strengths:**
- Easy to visualize and explain.
- Can capture nonlinear relationships.
- Requires relatively little preprocessing.

**Weaknesses:**
- Can overfit training data.
- Small changes in data may produce a different tree.
- May not perform as well as ensemble methods.

### 4.3 Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees.

**How it works:** It trains many decision trees using different samples and feature selections, then averages their predictions.

**Strengths:**
- Can capture complex relationships.
- Generally more stable than a single decision tree.
- Reduces the risk of overfitting compared with an unrestricted individual tree.

**Weaknesses:**
- Requires more computational resources.
- Can take longer to train.
- More difficult to interpret than a single decision tree.

### 4.4 Support Vector Regression (SVR)

Support Vector Regression is a supervised learning algorithm that estimates continuous numerical values.

**How it works:** SVR attempts to find a function that predicts values while keeping prediction errors within a specified tolerance where possible. It can use kernels to model nonlinear relationships.

**Strengths:**
- Can model nonlinear relationships.
- Effective for complex regression problems.
- Performs well with properly scaled features.

**Weaknesses:**
- Sensitive to parameter selection and feature scaling.
- Can be computationally expensive for larger datasets.
- Less interpretable than linear regression.

### 4.5 Neural Network Regressor

The Neural Network model uses a Multi-Layer Perceptron Regressor (`MLPRegressor`) from Scikit-learn.

**How it works:** It processes input features through interconnected neurons and hidden layers. During training, it adjusts weights using backpropagation and the Adam optimizer to reduce prediction errors.

**Architecture:**
- Input layer: 315 processed features.
- Hidden layer 1: 256 neurons.
- Hidden layer 2: 128 neurons.
- Hidden layer 3: 64 neurons.
- Output layer: 1 neuron for predicting house price.

**Main parameters:**

| Parameter | Value |
|---|---|
| Hidden layers | (256, 128, 64) |
| Activation | ReLU |
| Solver | Adam |
| Learning rate | 0.001 |
| Alpha | 0.1 |
| Maximum iterations | 500 |
| Early stopping | True |
| Random state | 42 |

The model also uses `StandardScaler` to scale the target variable during training and converts predictions back to the original house-price scale.

**Strengths:**
- Can learn complex nonlinear relationships.
- Handles many transformed input features.
- Achieved strong validation performance in this project.

**Weaknesses:**
- More difficult to interpret.
- Requires parameter tuning.
- May overfit if not properly controlled.

## 5. Model Evaluation and Comparison

All five models were evaluated using the same validation dataset.

The project uses three main regression evaluation metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted prices. Lower is better.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily. Lower is better.
- **R² Score:** Measures how much variation in the target variable is explained by the model. Higher is generally better.

### Validation results

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Baseline (Mean Prediction) | 62,575.93 | 87,619.03 | -0.0009 |
| Decision Tree | 24,282.42 | 39,615.03 | 0.7954 |
| Multiple Linear Regression | 20,754.29 | 31,543.57 | 0.8703 |
| Random Forest | 17,050.39 | 28,655.60 | 0.8929 |
| Neural Network | 16,745.57 | **26,915.49** | **0.9056** |
| SVR | **15,546.91** | 26,919.88 | 0.9055 |

### Comparison findings

- SVR achieved the lowest MAE, meaning it had the smallest average absolute prediction error.
- Neural Network achieved the lowest RMSE and highest R² score.
- Random Forest also delivered strong performance.
- Multiple Linear Regression performed better than the Decision Tree in this experiment.
- All five trained machine learning models performed substantially better than the baseline model.

### Final model selection

The team selected **Neural Network Regressor** as the recommended model for the demonstration application.

The main reasons are:
- Lowest validation RMSE: $26,915.49.
- Highest validation R²: 0.9056.
- Strong ability to model complex relationships in the housing dataset.

SVR was a very close competitor and achieved a lower MAE. Therefore, Neural Network is not the best model across every metric; the final selection prioritizes RMSE and R².

## 6. Neural Network Analysis

Additional experiments were performed to improve and understand the Neural Network model.

### Hyperparameter experiments

The team tested different:
- Hidden layer architectures.
- Alpha regularization values.
- Learning rates.

The selected configuration used three hidden layers `(256, 128, 64)`, `alpha=0.1`, and `learning_rate_init=0.001`.

### Additional visualizations and analysis

The Neural Network notebook includes:
- Actual vs. Predicted Price.
- Residual Plot.
- Training Loss Curve.
- Hyperparameter Comparison.
- Prediction Error Distribution.
- Permutation Feature Importance analysis.
- Prediction Error by House Price Range.
- Percentage Error by House Price Range.
- Learning Curve.

The training and validation MAE were approximately $7,510.52 and $16,745.57, respectively. This difference suggests some overfitting or a generalization gap, although validation performance remained strong.

## 7. Streamlit Web Application

The project includes an interactive web application built using **Streamlit**.

The application loads the saved Neural Network model and allows users to enter house characteristics to receive an estimated selling price.

### Main features

- Interactive house feature inputs.
- Neural Network price prediction.
- Model performance metrics.
- Actual vs. Predicted visualization.
- House Price Distribution visualization.
- Prediction Error Distribution visualization.

The application uses the previously trained model rather than training a new model every time it starts.

### Run the application

From the project root directory, activate the virtual environment and run:

```bash
streamlit run app/app.py
```

Then open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

**Note:** The application requires its saved model and the processed data files used by its code to be available in the expected project directories.

## 8. Project Structure

The repository is organized into the following main directories:

```text
House-Price-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│       ├──train.csv
│       └──test.csv

│   └── processed/
│       ├── X_train.csv
│       ├── X_val.csv
│       ├── y_train.csv
│       └── y_val.csv
│
├── models/
│   ├── final_neural_network_improved.pkl
│   ├── final_svr_model.pkl
│   ├── house_price_multiple_linear_regression.joblib
│   ├── lyhim_decision_tree.pkl
│   ├── random_forest_model.joblib
│   └── preprocessor.joblib
│
├── notebooks/
│   ├── Neural_Network.ipynb
│   ├── decision_tree.ipynb
│   ├── 02_house_price_multiple_linear_regression.ipynb
│   ├── 02_model_evaluation.ipynb
│   ├── decision_tree_model_evaluation.ipynb
│   ├── model_comparison.ipynb
│   ├── Support Vector Regression.ipynb
│   ├── model_evaluation(randomforest).ipynb
│   └── random_forest.ipynb
├── reports/
│   ├── README_SVR.md
│   ├── README_linear_regression.md
│   ├── README_randomforest.md
│   ├── README_decisiontree.md
│   └── README_NeuralNetwork.md
│
├── results/
│
├── .gitignore
└── README.md
```

*This is an overview of the main project files; some local files and folders may not be included in the public repository.*

## 9. Installation and Setup

### Requirements

- Python 3.10 or later recommended.
- Git.
- Jupyter Notebook or VS Code.
- Required Python libraries.

### Step 1: Clone the repository

```bash
git clone https://github.com/GnoeukRithykun/House-Price-Prediction.git
```

### Step 2: Enter the project directory

```bash
cd House-Price-Prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit jupyter
```

### Step 6: Download and prepare the dataset

Download the dataset from Kaggle and place the original CSV files in the appropriate local data directory.

Run the project's preprocessing notebook or script to generate the processed training and validation CSV files.

### Step 7: Run the application

```bash
streamlit run app/app.py
```

## 10. Limitations

Despite achieving good validation performance, the project has several limitations.

**1. Limited geographical coverage**

The dataset represents house sales in Ames, Iowa. The model may not generalize well to other cities or countries where housing markets, property values, and buyer behavior are different.

**2. Historical data**

The dataset contains historical sales information. It may not reflect current market conditions, inflation, interest rates, or recent changes in housing demand.

**3. Model interpretability**

Neural Networks can be difficult to explain because their predictions depend on many learned weights and interactions between features.

**4. Prediction errors**

The model does not predict every house price accurately. Error analysis shows that prediction errors can vary across different house-price ranges.

**5. Generalization gap**

The Neural Network has lower training error than validation error, suggesting some overfitting. Further testing would help evaluate its ability to generalize to unseen properties.

## 11. Future Improvements

With additional time and resources, the project could be improved by:

- Collecting more recent housing data from different locations.
- Testing additional feature engineering techniques.
- Performing more extensive hyperparameter tuning.
- Using cross-validation for more reliable model evaluation.
- Improving model explainability.
- Investigating large prediction errors.
- Testing the model on new, unseen housing data.
- Improving the Streamlit interface and adding batch CSV predictions.

## 12. Team Members

This project was developed collaboratively by five members.

| Member | Responsibility |
|---|---|
| Kun | Project Coordinator and Neural Network |
| Reach | Support Vector regression Model Development |
| Nak | Multiple Linear regression Model Development |
| Him | Decision Tree Model Development |
| Chea | Random Forest Model Development |

The team collaborated on dataset preparation, model evaluation, comparison, and the final demonstration.

## 13. Tools and Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Model development and experimentation |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and collaboration |

## 14. Acknowledgement

Dataset source: Kaggle — House Prices: Advanced Regression Techniques.

This project was developed for educational purposes as part of a Machine Learning course. The predictions are estimates based on historical data and should not be treated as professional property valuations.

---

**Repository:** https://github.com/GnoeukRithykun/House-Price-Prediction
