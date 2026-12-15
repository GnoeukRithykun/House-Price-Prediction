
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------
# 1. File paths
# ---------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "final_neural_network_improved.pkl"
)

DATA_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "X_train.csv"
)


# ---------------------------------------
# 2. Load saved model
# ---------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ---------------------------------------
# 3. Load training data
# ---------------------------------------


# ---------------------------------------
# 3. Load training data and model
# ---------------------------------------

@st.cache_data
def load_training_data():
    return pd.read_csv(
        DATA_PATH,
        keep_default_na=False
    )


model = load_model()
X_train = load_training_data()

@st.cache_data
def load_training_target():
    return pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "y_train.csv"
    ).squeeze("columns")


y_train = load_training_target()

# Get categorical columns from the trained model
preprocessor = model.regressor_.named_steps["preprocessor"]

categorical_columns = next(
    columns
    for name, transformer, columns in preprocessor.transformers_
    if name == "cat"
)

# Convert categorical columns to strings
for column in categorical_columns:
    X_train[column] = X_train[column].astype(str)


# Load validation data
@st.cache_data
def load_validation_data():

    X_val = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "X_val.csv",
        keep_default_na=False
    )

    y_val = pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "y_val.csv"
    ).squeeze("columns")

    return X_val, y_val


X_val, y_val = load_validation_data()

# Match categorical data types
for column in categorical_columns:
    X_val[column] = X_val[column].astype(str)

# ---------------------------------------
# Calculate validation performance
# ---------------------------------------

validation_predictions = model.predict(X_val)

mae = mean_absolute_error(y_val, validation_predictions)

rmse = mean_squared_error(
    y_val,
    validation_predictions
) ** 0.5

r2 = r2_score(y_val, validation_predictions)
# ---------------------------------------
# 4. Prepare default input values
# ---------------------------------------

def create_default_input():

    defaults = {}

    numerical_columns = X_train.select_dtypes(
        include="number"
    ).columns

    categorical_columns = X_train.select_dtypes(
        exclude="number"
    ).columns

    # Numerical features: use training medians
    for column in numerical_columns:
        defaults[column] = X_train[column].median()

    # Categorical features: use training modes
    for column in categorical_columns:
        defaults[column] = X_train[column].mode().iloc[0]

    return defaults


# ---------------------------------------
# 5. Streamlit page design
# ---------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ---------------------------------------
# Custom App Styling
# ---------------------------------------

st.markdown("""
<style>

.main {
    background-color: #F7F9FC;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1 {
    color: #183153;
    font-weight: 800;
}

h2, h3 {
    color: #24476B;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #183153;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.6rem 1rem;
    font-weight: 600;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #315B85;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------
# Sidebar - Project Information
# ---------------------------------------

with st.sidebar:

    st.title("🏠 House Predictor")

    st.write("Machine Learning Project")

    st.divider()

    st.subheader("About This Project")

    st.write(
        "This application predicts house selling prices "
        "using a trained Neural Network regression model."
    )

    st.divider()

    st.subheader("Dataset")

    st.write("Ames Housing Dataset")

    st.caption("Source: Kaggle House Prices Competition")

    st.divider()

    st.subheader("Machine Learning Model")

    st.write("Neural Network Regressor")

    st.write("Algorithm: MLPRegressor")

    st.write("Framework: Scikit-learn")

    st.divider()

    st.subheader("Model Evaluation")

    st.metric("MAE", f"${mae:,.0f}")

    st.metric("RMSE", f"${rmse:,.0f}")

    st.metric("R² Score", f"{r2:.3f}")

    st.divider()

    st.caption("Developed as a student group project.")


# ---------------------------------------
# Main Dashboard Header
# ---------------------------------------

st.title("🏠 House Price Prediction")

st.markdown("""
<div style="
    background-color: #183153;
    padding: 25px;
    border-radius: 20px;
    margin-bottom: 25px;
    height: 200px;
">


    

</div>
""", unsafe_allow_html=True)

st.divider()

# ---------------------------------------
# 6. User input form
# ---------------------------------------

# ---------------------------------------
# 6. Expanded user input form
# ---------------------------------------

st.subheader("Enter House Information")

st.write(
    "Provide details about the house. "
    "The remaining features will use default "
    "values from the training dataset."
)


# Helper function for numerical inputs
def house_number_input(column, label, step=1):

    values = pd.to_numeric(
        X_train[column],
        errors="coerce"
    )

    minimum = int(values.min())
    maximum = int(values.max())
    default = int(round(values.median()))

    return st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=default,
        step=step
    )


# Helper function for categorical dropdowns
def house_selectbox(column, label):

    options = sorted(
        X_train[column].astype(str).unique().tolist()
    )

    default = str(X_train[column].mode().iloc[0])

    default_index = options.index(default)

    return st.selectbox(
        label,
        options,
        index=default_index
    )


with st.form("house_prediction_form"):

    # Numerical features
    st.markdown("### 1. House Size and Land")

    col1, col2 = st.columns(2)

    with col1:
        lot_area = house_number_input(
            "LotArea", "Lot Area (sq ft)", 100
        )

        gr_liv_area = house_number_input(
            "GrLivArea", "Living Area (sq ft)", 10
        )

        total_bsmt_sf = house_number_input(
            "TotalBsmtSF", "Basement Area (sq ft)", 10
        )

        first_flr_sf = house_number_input(
            "1stFlrSF", "First Floor Area (sq ft)", 10
        )

        second_flr_sf = house_number_input(
            "2ndFlrSF", "Second Floor Area (sq ft)", 10
        )

        garage_area = house_number_input(
            "GarageArea", "Garage Area (sq ft)", 10
        )

    with col2:
        wood_deck_sf = house_number_input(
            "WoodDeckSF", "Wood Deck Area (sq ft)", 10
        )

        open_porch_sf = house_number_input(
            "OpenPorchSF", "Open Porch Area (sq ft)", 10
        )

        fireplaces = house_number_input(
            "Fireplaces", "Number of Fireplaces"
        )

        total_rooms = house_number_input(
            "TotRmsAbvGrd", "Total Rooms"
        )

        bedrooms = house_number_input(
            "BedroomAbvGr", "Bedrooms"
        )

        garage_cars = house_number_input(
            "GarageCars", "Garage Capacity (cars)"
        )


    st.markdown("### 2. House Quality and Age")

    col3, col4 = st.columns(2)

    with col3:
        overall_qual = house_number_input(
            "OverallQual", "Overall Quality (1–10)"
        )

        overall_cond = house_number_input(
            "OverallCond", "Overall Condition (1–10)"
        )

        year_built = house_number_input(
            "YearBuilt", "Year Built"
        )

    with col4:
        full_bath = house_number_input(
            "FullBath", "Full Bathrooms"
        )

        kitchen_quality = house_selectbox(
            "KitchenQual", "Kitchen Quality"
        )

        central_air = house_selectbox(
            "CentralAir", "Central Air Conditioning"
        )


    st.markdown("### 3. House Type and Location")

    col5, col6 = st.columns(2)

    with col5:
        neighborhood = house_selectbox(
            "Neighborhood", "Neighborhood"
        )

        house_style = house_selectbox(
            "HouseStyle", "House Style"
        )

    with col6:
        building_type = house_selectbox(
            "BldgType", "Building Type"
        )

        foundation = house_selectbox(
            "Foundation", "Foundation Type"
        )


    predict_button = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )


# ---------------------------------------
# 7. Make prediction
# ---------------------------------------

if predict_button:

    house = create_default_input()

    # Update numerical features
    house["LotArea"] = lot_area
    house["GrLivArea"] = gr_liv_area
    house["TotalBsmtSF"] = total_bsmt_sf
    house["1stFlrSF"] = first_flr_sf
    house["2ndFlrSF"] = second_flr_sf
    house["GarageArea"] = garage_area
    house["WoodDeckSF"] = wood_deck_sf
    house["OpenPorchSF"] = open_porch_sf
    house["Fireplaces"] = fireplaces
    house["TotRmsAbvGrd"] = total_rooms
    house["BedroomAbvGr"] = bedrooms
    house["GarageCars"] = garage_cars
    house["OverallQual"] = overall_qual
    house["OverallCond"] = overall_cond
    house["YearBuilt"] = year_built
    house["FullBath"] = full_bath

    # Update categorical features
    house["KitchenQual"] = kitchen_quality
    house["CentralAir"] = central_air
    house["Neighborhood"] = neighborhood
    house["HouseStyle"] = house_style
    house["BldgType"] = building_type
    house["Foundation"] = foundation

    input_df = pd.DataFrame(
        [house],
        columns=X_train.columns
    )

    prediction = model.predict(input_df)[0]
    st.session_state["prediction"] = prediction

    st.divider()
    st.subheader("Prediction Result")

    st.success(
        f"Estimated House Price: ${prediction:,.2f}"
    )

    st.caption(
        "This is an estimated price, not a guaranteed "
        "market value. Unedited features use training-data defaults."
    )

# ---------------------------------------
# 8. Model Performance
# ---------------------------------------

st.divider()

st.subheader("📊 Model Performance")

st.write(
    "The following metrics evaluate our Neural Network "
    "using the validation dataset."
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    f"${mae:,.0f}"
)

col2.metric(
    "RMSE",
    f"${rmse:,.0f}"
)

col3.metric(
    "R² Score",
    f"{r2:.3f}"
)

# ---------------------------------------
# 9. Actual vs Predicted Graph
# ---------------------------------------


# ---------------------------------------
# 9. Model Analytics Dashboard
# ---------------------------------------

st.divider()

st.header("📊 Model Analytics Dashboard")

st.write(
    "Explore the Neural Network's prediction results "
    "and understand how well the model performs."
)

# Two graphs side by side
col1, col2 = st.columns(2)

# ---------------------------------------
# Graph 1: Actual vs Predicted
# ---------------------------------------

with col1:

    st.subheader("Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.scatter(
        y_val,
        validation_predictions,
        alpha=0.6
    )

    low = min(y_val.min(), validation_predictions.min())
    high = max(y_val.max(), validation_predictions.max())

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--"
    )

    ax.set_xlabel("Actual Price ($)")
    ax.set_ylabel("Predicted Price ($)")
    ax.set_title("Actual vs Predicted Prices")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------
# Graph 2: House Price Distribution
# ---------------------------------------

with col2:

    st.subheader("House Price Distribution")

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(
        y_train,
        bins=30,
        edgecolor="black",
        alpha=0.8
    )

    if "prediction" in st.session_state:

        predicted_price = st.session_state["prediction"]

        ax.axvline(
            predicted_price,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Your Prediction: ${predicted_price:,.0f}"
        )

        ax.legend()

    ax.set_xlabel("House Price ($)")
    ax.set_ylabel("Number of Houses")
    ax.set_title("Training House Price Distribution")

    ax.ticklabel_format(style="plain", axis="x")

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------
# Graph 3: Prediction Error Distribution
# ---------------------------------------

st.divider()

st.subheader("Prediction Error Distribution")

prediction_errors = y_val - validation_predictions

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    prediction_errors,
    bins=30,
    edgecolor="black",
    alpha=0.8
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Zero Error"
)

ax.set_xlabel("Prediction Error ($)")
ax.set_ylabel("Number of Houses")
ax.set_title("Distribution of Prediction Errors")

ax.legend()

fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
