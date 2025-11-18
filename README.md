# Used Car Price Prediction using ANN

Used Car Price Prediction System using Artificial Neural Networks. Developed a full data pipeline including preprocessing, model training, and deployment via Streamlit. Technologies: Python, TensorFlow, Scikit-learn, Streamlit.
A deep learning project that predicts the price of a used car based on its specifications like brand, year, mileage, engine power, and fuel type.

![App Layout](/app(1).png?raw=true "Optional Title")

![Predicted Price](/app(2).png?raw=true "Optional Title")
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

## Data Features
- year - year the car was made
- selling_price - price in rupees
- km_driven - distance the car has driven in total
- seller_type - individual, dealer, trusted dealer
- transmission - automatic or manual
- owner - test drive car, 1st, 2nd, 3rd or 4th owner
- mileage(km/ltr/kg) - fuel consumption
- engine - capacity in cc
- max_power - horsepower
- seats - no of seats
- brand - brand of the car
- fuel - cng, diesel, lpg, petrol

