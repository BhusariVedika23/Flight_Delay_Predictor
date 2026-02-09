import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model and encoders
model = joblib.load("xgb_flight_model.pkl")
scaler = joblib.load("scaler.pkl")
le_dict = joblib.load("label_encoders.pkl")
features_used = joblib.load("features_used.pkl")
st.title("✈️ US Flight Delay Predictor")

# Input fields
dep_hour = st.slider("Departure Hour", 0, 23, 12)
mkt_carrier = st.selectbox("Market Carrier", le_dict['MKT_UNIQUE_CARRIER'].classes_)
origin = st.selectbox("Origin Airport", le_dict['ORIGIN'].classes_)
dest = st.selectbox("Destination Airport", le_dict['DEST'].classes_)
dew_point = st.number_input("Dew Point", value=10.0)
rel_humidity = st.number_input("Relative Humidity (%)", value=60.0)
altimeter = st.number_input("Altimeter", value=30.00)
cloud_cover = st.selectbox("Cloud Cover", le_dict['CLOUD_COVER'].classes_)
active_weather = st.selectbox("Active Weather", le_dict['ACTIVE_WEATHER'].classes_)
lowest_cloud = st.selectbox("Lowest Cloud Layer", le_dict['LOWEST_CLOUD_LAYER'].classes_)
n_cloud_layer = st.number_input("Number of Cloud Layers", value=2)
low_cloud = st.selectbox("Low-Level Cloud", le_dict['LOW_LEVEL_CLOUD'].classes_)
mid_cloud = st.selectbox("Mid-Level Cloud", le_dict['MID_LEVEL_CLOUD'].classes_)
high_cloud = st.selectbox("High-Level Cloud", le_dict['HIGH_LEVEL_CLOUD'].classes_)
day_of_week = st.slider("Day of Week", 0, 6, 3)
month = st.slider("Month", 1, 12, 5)

# Prepare input for prediction
input_dict = {
    'DEP_HOUR': dep_hour,
    'MKT_UNIQUE_CARRIER': le_dict['MKT_UNIQUE_CARRIER'].transform([mkt_carrier])[0],
    'ORIGIN': le_dict['ORIGIN'].transform([origin])[0],
    'DEST': le_dict['DEST'].transform([dest])[0],
    'DEW_POINT': dew_point,
    'REL_HUMIDITY': rel_humidity,
    'ALTIMETER': altimeter,
    'CLOUD_COVER': le_dict['CLOUD_COVER'].transform([cloud_cover])[0],
    'ACTIVE_WEATHER': le_dict['ACTIVE_WEATHER'].transform([active_weather])[0],
    'LOWEST_CLOUD_LAYER': le_dict['LOWEST_CLOUD_LAYER'].transform([lowest_cloud])[0],
    'N_CLOUD_LAYER': n_cloud_layer,
    'LOW_LEVEL_CLOUD': le_dict['LOW_LEVEL_CLOUD'].transform([low_cloud])[0],
    'MID_LEVEL_CLOUD': le_dict['MID_LEVEL_CLOUD'].transform([mid_cloud])[0],
    'HIGH_LEVEL_CLOUD': le_dict['HIGH_LEVEL_CLOUD'].transform([high_cloud])[0],
    'DAY_OF_WEEK': day_of_week,
    'MONTH': month
}

input_df = pd.DataFrame([input_dict])
num_features = ['DEP_HOUR', 'DEW_POINT', 'REL_HUMIDITY', 'ALTIMETER', 'N_CLOUD_LAYER', 'DAY_OF_WEEK', 'MONTH']
num_df = input_df[num_features].copy()
num_df.columns = scaler.feature_names_in_  # Align column names

# Scale numerical columns
scaled_num = scaler.transform(num_df)
scaled_df = pd.DataFrame(scaled_num, columns=num_features)

# Replace original numerical columns with scaled ones
input_df[num_features] = scaled_df

# Reorder columns to match training feature order
input_df = input_df[features_used]

# Predict
if st.button("Predict Delay"):
    prediction = model.predict(input_df)[0]
    st.success(f"✈️ Predicted Departure Delay: {prediction:.2f} minutes")

# Feature Importance Visualization
if st.checkbox("Show Feature Importances"):
    importances = model.feature_importances_
    features = list(input_dict.keys())

    fig, ax = plt.subplots()
    ax.barh(features, importances)
    ax.set_title("Feature Importances")
    st.pyplot(fig)
