import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from pathlib import Path

# Paths to saved models
MODEL_DIR = Path("saved_models")
MODEL_PATH = MODEL_DIR / "car_price_model.keras"
SCALER_INPUT_PATH = MODEL_DIR / "scaler_input.pkl"
SCALER_OUTPUT_PATH = MODEL_DIR / "scaler_output.pkl"
ENCODER_PATHS = {
    "seller_type": MODEL_DIR / "dealer_encoder.pkl",
    #"transmission": MODEL_DIR / "le_transmission.pkl",
    "owner": MODEL_DIR / "owner_encoder.pkl",
    "brand": MODEL_DIR / "brand_encoder.pkl",  # Assuming you saved this as lb_encoder
}

# Load model and preprocessors
@st.cache_resource
def load_model_and_preprocessors():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler_input = joblib.load(SCALER_INPUT_PATH)
    scaler_output = joblib.load(SCALER_OUTPUT_PATH)
    encoders = {
        "seller_type": joblib.load(ENCODER_PATHS["seller_type"]),
        #"transmission": joblib.load(ENCODER_PATHS["transmission"]),
        "owner": joblib.load(ENCODER_PATHS["owner"]),
        "brand": joblib.load(ENCODER_PATHS["brand"]),
    }
    return model, scaler_input, scaler_output, encoders

model, scaler_input, scaler_output, encoders = load_model_and_preprocessors()


# Add this after: model, scaler_input, scaler_output, encoders = load_model_and_preprocessors()

# Debug: Inspect encoders (run once to check)
st.sidebar.header("Encoder Debug (Check if correct)")

def get_encoder_options(encoder):
    if hasattr(encoder, 'classes_'):
        return list(encoder.classes_)
    else:
        return list(encoder.categories_[0])

st.sidebar.write("**Seller Type Encoder:**")
st.sidebar.write(get_encoder_options(encoders['seller_type']))

st.sidebar.write("**Owner Encoder:**")
st.sidebar.write(get_encoder_options(encoders['owner']))

st.sidebar.write("**Brand Encoder (first 10 for brevity):**")
st.sidebar.write(get_encoder_options(encoders['brand'])[:10])  # Truncate if too many brands

# Define the feature columns in the order expected by the model
features = [
    'year', 'km_driven', 'seller_type', 'transmission', 'owner', 
    'mileage(km/ltr/kg)', 'engine', 'max_power', 'seats', 'brand', 
    'fuel_CNG', 'fuel_Diesel', 'fuel_LPG', 'fuel_Petrol'
]

# Numerical columns that need scaling
num_scaled_cols = ['year', 'km_driven', 'mileage(km/ltr/kg)', 'engine', 'max_power']

def predict_price(year, km_driven, seller_type_str, transmission_str, owner_str, mileage, engine, max_power, seats, brand_str, fuel_type):
    """
    Predicts the selling price for a given car based on input features.
    Categorical inputs are strings; they will be encoded inside the function.
    """
    # Create DataFrame with raw inputs
    data = {
        'year': [year],
        'km_driven': [km_driven],
        'mileage(km/ltr/kg)': [mileage],
        'engine': [engine],
        'max_power': [max_power],
        'seats': [seats],
        'fuel_CNG': [1 if fuel_type.upper() == 'CNG' else 0],
        'fuel_Diesel': [1 if fuel_type.upper() == 'DIESEL' else 0],
        'fuel_LPG': [1 if fuel_type.upper() == 'LPG' else 0],
        'fuel_Petrol': [1 if fuel_type.upper() == 'PETROL' else 0]
    }
    
    df = pd.DataFrame(data)
    
    # Encode categorical columns (strings to ints) - Robust extraction for 1D/2D output
    df['seller_type'] = encoders['seller_type'].transform([[seller_type_str]]).flatten()[0]
    df['transmission'] = 1 if transmission_str == 'Manual' else 0  # Direct mapping
    df['owner'] = encoders['owner'].transform([[owner_str]]).flatten()[0]
    df['brand'] = encoders['brand'].transform([[brand_str]]).flatten()[0]
    
    # Scale numerical features
    df[num_scaled_cols] = scaler_input.transform(df[num_scaled_cols])
    
    # Prepare input for model
    input_data = df[features].values.reshape(1, -1)
    
    # Predict scaled price
    pred_scaled = model.predict(input_data, verbose=0)
    
    # Inverse transform to get actual price
    pred_price = scaler_output.inverse_transform(pred_scaled)[0][0]
    
    return pred_price

# Streamlit App
st.title("Used Car Price Predictor")
st.write("Enter the details of the used car to get a predicted selling price.")

# Input widgets
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Year", min_value=1900, max_value=2025, value=2020, step=1)
    km_driven = st.number_input("KM Driven", min_value=0, value=50000, step=1000)
    mileage = st.number_input("Mileage (km/ltr/kg)", min_value=0.0, value=20.0, step=0.1)
    engine = st.number_input("Engine (cc)", min_value=500.0, value=1200.0, step=100.0)

with col2:
    max_power = st.number_input("Max Power (bhp)", min_value=50.0, value=80.0, step=10.0)
    seats = st.number_input("Seats", min_value=2, max_value=10, value=5, step=1)
# Helper to get categories/classes compatibly
def get_encoder_options(encoder):
    if hasattr(encoder, 'classes_'):
        return list(encoder.classes_)
    else:
        return list(encoder.categories_[0])

# Categorical inputs
st.subheader("Categorical Details")

seller_type_options = get_encoder_options(encoders['seller_type'])
seller_type = st.selectbox("Seller Type", options=seller_type_options)

# Hardcoded transmission options since no encoder is loaded
transmission = st.selectbox("Transmission", options=['Manual', 'Automatic'])

owner_options = get_encoder_options(encoders['owner'])
owner = st.selectbox("Owner", options=owner_options)

brand_options = get_encoder_options(encoders['brand'])
brand_index = brand_options.index('Maruti') if 'Maruti' in brand_options else 0
brand = st.selectbox("Brand", options=brand_options, index=brand_index)

fuel_type = st.selectbox("Fuel Type", options=['Petrol', 'Diesel', 'CNG', 'LPG'])

# Predict button
if st.button("Predict Price"):
    try:
        predicted_price = predict_price(
            year, km_driven, seller_type, transmission, owner, 
            mileage, engine, max_power, seats, brand, fuel_type
        )
        st.success(f"Predicted Selling Price: ₹{predicted_price:,.2f}")
    except ValueError as e:
        st.error(f"Prediction failed: {str(e)}. Check if inputs match training data.")
    except Exception as e:
        st.error(f"An unexpected error occurred: {str(e)}")

# Note: If encoders are not saved, save them in your training script like:
# joblib.dump(le_seller_type, 'saved_models/dealer_encoder.pkl')
# Similarly for others, and rename lb_encoder to brand_encoder.pkl if needed.