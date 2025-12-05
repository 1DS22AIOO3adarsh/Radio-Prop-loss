import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from math import sqrt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Classical ML Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

# ------------------------------------------------------------------------------
# 1. Helper Functions
# ------------------------------------------------------------------------------

def get_dummy_data():
    """Generates synthetic data if no CSV is uploaded."""
    np.random.seed(42)
    n_samples = 500
    data = {
        'Tx_X': np.random.uniform(0, 100, n_samples),
        'Tx_Y': np.random.uniform(0, 100, n_samples),
        'Tx_Z': np.random.uniform(10, 50, n_samples),
        'Rx_X': np.random.uniform(0, 100, n_samples),
        'Rx_Y': np.random.uniform(0, 100, n_samples),
        'Rx_Z': np.random.uniform(1, 3, n_samples),
        'LOS': np.random.randint(0, 2, n_samples),
        'Building_Height_Avg': np.random.uniform(5, 30, n_samples),
        'Azimuth_Deg': np.random.uniform(0, 360, n_samples),
        'Elevation_Deg': np.random.uniform(-10, 10, n_samples)
    }
    df = pd.DataFrame(data)
    # Approximate Distance 3D
    df['Distance_3D'] = np.sqrt((df['Tx_X'] - df['Rx_X'])**2 + 
                                (df['Tx_Y'] - df['Rx_Y'])**2 + 
                                (df['Tx_Z'] - df['Rx_Z'])**2)
    # Synthetic Target
    df['Path_Loss_dB'] = 20 * np.log10(df['Distance_3D']) + 20 + np.random.normal(0, 5, n_samples)
    return df

@st.cache_resource
def train_and_evaluate(df):
    """Trains all models and returns results, trained models, and scaler."""
    
    # Feature definition
    X = df[['Tx_X','Tx_Y','Tx_Z','Rx_X','Rx_Y','Rx_Z',
            'Distance_3D','LOS','Building_Height_Avg','Azimuth_Deg','Elevation_Deg']]
    y = df['Path_Loss_dB']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Define Models
    models_ml = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(),
        "ElasticNet": ElasticNet(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10),
        "Random Forest": RandomForestRegressor(n_estimators=300),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300),
        "AdaBoost": AdaBoostRegressor(n_estimators=300),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6),
        "CatBoost": CatBoostRegressor(iterations=300, learning_rate=0.05, depth=8, verbose=0),
    }

    results = []
    trained_models = {}

    # Training Loop
    for name, model in models_ml.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        rmse = sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)
        
        results.append({"Model": name, "RMSE": rmse, "R2": r2})
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values(by="RMSE")
    return results_df, trained_models, scaler

# ------------------------------------------------------------------------------
# 2. Main Streamlit Application
# ------------------------------------------------------------------------------

st.set_page_config(page_title="Path Loss Prediction", layout="wide")
st.title("📡 Path Loss Prediction Models")
st.markdown("Comparison of Machine Learning Models for 5G Path Loss Prediction")

# Sidebar for options
st.sidebar.header("Options")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

# Load data
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("Data loaded successfully!")
    st.sidebar.write(f"Dataset shape: {df.shape}")
else:
    st.sidebar.error("Please upload a CSV file to proceed")
    st.stop()

# Train models
st.write("### Training Models...")
results_df, trained_models, scaler = train_and_evaluate(df)
st.success("Models trained successfully!")

# Display results
st.write("### Model Performance Comparison")
st.dataframe(results_df, use_container_width=True)

# Visualizations
col1, col2 = st.columns(2)

with col1:
    st.write("### RMSE Comparison")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(results_df["Model"], results_df["RMSE"], color="steelblue")
    ax.set_xlabel("RMSE")
    ax.set_title("Root Mean Squared Error by Model")
    st.pyplot(fig)

with col2:
    st.write("### R² Score Comparison")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(results_df["Model"], results_df["R2"], color="seagreen")
    ax.set_xlabel("R² Score")
    ax.set_title("R² Score by Model")
    st.pyplot(fig)