
# Neural Network Model – House Price Prediction

## 1. Overview

This project uses a Neural Network Regressor to predict residential house prices based on housing characteristics.

The model is developed using Scikit-learn's `MLPRegressor` and trained on the Kaggle House Prices: Advanced Regression Techniques dataset (Ames Housing).

The objective is to estimate a house's sale price using features such as living area, house quality, garage size, number of bedrooms, and other property characteristics.

## 2. Model Architecture

The selected model is a **Multi-Layer Perceptron (MLP) Regressor**, a type of feedforward neural network.

The architecture consists of:

| Layer | Number of neurons |
|---|---:|
| Input layer | 315 processed features |
| Hidden layer 1 | 256 |
| Hidden layer 2 | 128 |
| Hidden layer 3 | 64 |
| Output layer | 1 (predicted house price) |

The model uses ReLU activation in its hidden layers and an identity activation in the output layer for regression.

### How it works

1. Input housing features are passed into the network.
2. Each neuron processes weighted inputs and a bias.
3. ReLU activation introduces non-linearity.
4. The network generates a predicted house price.
5. Backpropagation calculates errors and updates weights using the Adam optimizer.
6. Training continues until the stopping condition is reached.

## 3. Data Preprocessing

The original dataset contains 1,460 training records and 81 columns, including the target variable.

The following preprocessing steps were applied:

- Removed the `Id` column.
- Handled missing numerical and categorical values.
- Converted `MSSubClass` into a categorical feature.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Split the dataset into training and validation sets.

### Dataset split

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 1,168 | 80% |
| Validation | 292 | 20% |
| Total | 1,460 | 100% |

The split used `random_state=42`.

The preprocessing pipeline is included in the saved model, so the original 79 input features are transformed automatically when making predictions.

## 4. Hyperparameters

The final model configuration is:

| Parameter | Selected value |
|---|---|
| Model | MLPRegressor |
| Hidden layers | (256, 128, 64) |
| Activation | ReLU |
| Solver | Adam |
| Learning rate | 0.001 |
| Alpha (L2 regularization) | 0.1 |
| Maximum iterations | 500 |
| Early stopping | True |
| Random state | 42 |

Although the maximum iteration setting is 500, early stopping ended training after 29 iterations.

The target variable was also standardized during training and transformed back into the original price scale when making predictions.

## 5. Model Evaluation

The final model was evaluated using the validation dataset.

| Evaluation metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | $16,745.57 |
| Root Mean Squared Error (RMSE) | $26,915.49 |
| R-squared (R²) | 0.9056 |

### Metric interpretation

- **MAE:** The average absolute prediction error was approximately $16,746.
- **RMSE:** The RMSE was approximately $26,915, indicating that larger prediction errors have a stronger influence on this metric.
- **R²:** The model achieved an R² score of approximately 90.56%, indicating a strong fit on the validation dataset.

## 6. Hyperparameter Experiments

Several experiments were conducted to improve model performance.

### Hidden layer architecture

Different hidden layer configurations were tested, including:

- (256, 128, 64)
- (128, 64)
- (64,)
- (16,)

The architecture (256, 128, 64) performed best among the tested configurations based on the overall comparison.

### Alpha regularization

Tested values:

- 0.0001
- 0.1
- 1

The value 0.1 achieved the best validation results among these tested values.

### Learning rate

Tested values:

- 0.0005
- 0.001
- 0.01

The learning rate of 0.001 was selected because it achieved the best RMSE and R² results among the tested values.

## 7. Saved Model

The final trained model is saved at:

`models/final_neural_network_improved.pkl`

The saved file contains the trained Neural Network and its preprocessing pipeline.

It can be loaded using Joblib without retraining the model.

### Load the model

```python
import joblib

model = joblib.load(
    "models/final_neural_network_improved.pkl"
)
```

### Make predictions

The model expects a pandas DataFrame containing the same 79 original input features used during training, with compatible column names and data types.

```python
import pandas as pd
import joblib

model = joblib.load(
    "models/final_neural_network_improved.pkl"
)

# Example: load prepared input data
new_data = pd.read_csv("new_house_data.csv")

# Generate predictions
predictions = model.predict(new_data)

print(predictions)
```

The predictions are returned in the original house-price scale.

## 8. Strengths and Limitations

### Strengths

- Learns complex, non-linear relationships between housing features and prices.
- Achieved strong validation performance.
- Automatically handles feature scaling and categorical encoding through its pipeline.
- Can process multiple house records for prediction.

### Limitations

- More difficult to interpret than simpler models such as Linear Regression or Decision Trees.
- Training and performance depend on hyperparameter choices.
- The training and validation MAE show a noticeable generalization gap, suggesting some overfitting.
- The dataset represents historical house sales in Ames, Iowa, so predictions may not generalize to other locations or current housing markets.

## 9. Future Improvements

With more time, the model could be improved by:

- Testing additional network architectures and regularization settings.
- Using more recent housing data from multiple locations.
- Applying cross-validation for more robust evaluation.
- Investigating large prediction errors.
- Exploring explainability techniques to better understand feature contributions.

## 10. Project Integration

This Neural Network is also used in the project's Streamlit demonstration application.

To run the application from the repository root:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The application loads the saved model and allows users to enter housing information to receive estimated house prices.

---

**Model:** Multi-Layer Perceptron Regressor (Neural Network)  
**Library:** Scikit-learn  
**Dataset:** Kaggle House Prices – Advanced Regression Techniques  
**Model file:** `final_neural_network_improved.pkl`  
**Validation R²:** 0.9056