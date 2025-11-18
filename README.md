# Used Car Price Prediction using ANN

Used Car Price Prediction System using Artificial Neural Networks. Developed a full data pipeline including preprocessing, model training, and deployment via Streamlit. Technologies: Python, TensorFlow, Scikit-learn, Streamlit.
A deep learning project that predicts the price of a used car based on its specifications like brand, year, mileage, engine power, and fuel type.

##  Project Structure
- `notebooks/` → Model training notebook
- `src/` → Main app which includes Preprocessing, model creation, and prediction scripts
- `saved_models/` → Trained ANN model and scalers
- `old models and scalers/` → model and scalers (outdated)
  
## Tech Stack
- Python, TensorFlow/Keras
- Pandas, Scikit-learn, NumPy
- Streamlit (for web app)

## Features
- End-to-end machine learning pipeline
- Data preprocessing and feature encoding
- ANN model for regression
- Interactive web app for price prediction

## Run Locally
```bash
git clone https://github.com/<yourusername>/used-car-price-prediction.git
cd used-car-price-prediction
pip install -r requirements.txt
streamlit run src/app.py
```

## Data Description
### Numerical Features

These features were scaled using MinMaxScaler (0–1) to stabilize training and improve convergence.

Feature	Description	Preprocessing
- mileage	Fuel efficiency of the vehicle (km/litre or km/kg)	Scaled (MinMax)
- price (target)	Selling price of the car	Scaled separately with MinMax
- horsepower	Extracted HP value from engine text (e.g., “200 hp”)	Extracted using regex + scaled
- engine_capacity	Engine displacement in liters (e.g., 2.0, 3.5)	Extracted via regex + scaled
- car_age	Age of the car derived from manufacturing year	Computed + scaled

### Categorical Features
All categorical features were encoded using One-Hot Encoding with pandas.get_dummies(drop_first=True) to avoid multicollinearity.

Feature	Type	Description	Encoding
- brand	Categorical	First word extracted from the car name column (e.g., Toyota, BMW)	One-Hot
- fuel_type	Categorical	One of: Petrol, Diesel, CNG, LPG	, One-Hot
- transmission	Categorical	Manual / Automatic	One-Hot
- seller_type	Categorical	Dealer / Individual / Trustmark	One-Hot
- Engine Feature Extraction (Regex-Based)


Output variable (price) was scaled but inverse-transformed during evaluation.
