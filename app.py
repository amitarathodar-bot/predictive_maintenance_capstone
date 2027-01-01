import os
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Engine Predictive Maintenance System",
    page_icon="🔧",
    layout="centered"
)

# Load the best model committed to the repository
@st.cache_resource
def load_model():
    candidate_paths = [
        "models/best_engine_model.pkl",
        "../models/best_engine_model.pkl",
        "predictive_maintenance_capstone/models/best_engine_model.pkl"
    ]
    model_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if model_path is None:
        raise FileNotFoundError(
            "Model file 'best_engine_model.pkl' not found. Ensure models/best_engine_model.pkl is committed to GitHub."
        )
    return joblib.load(model_path)

model = load_model()

st.title("🔧 Engine Predictive Maintenance Monitor")
st.markdown(
    "Enter live engine sensor readings below to classify whether the engine is operating normally or requires preventive maintenance."
)

# Collect user inputs for all 6 sensor parameters
st.subheader("Engine Sensor Telemetry Inputs")

col1, col2 = st.columns(2)

with col1:
    engine_rpm = st.number_input(
        "Engine RPM (rev/min)", min_value=50.0, max_value=2500.0, value=750.0, step=10.0
    )
    lub_oil_pressure = st.number_input(
        "Lub Oil Pressure (bar/kPa)", min_value=0.0, max_value=10.0, value=3.20, step=0.1
    )
    fuel_pressure = st.number_input(
        "Fuel Pressure (bar/kPa)", min_value=0.0, max_value=25.0, value=6.20, step=0.1
    )

with col2:
    coolant_pressure = st.number_input(
        "Coolant Pressure (bar/kPa)", min_value=0.0, max_value=10.0, value=2.20, step=0.1
    )
    lub_oil_temp = st.number_input(
        "Lub Oil Temperature (°C)", min_value=50.0, max_value=120.0, value=76.8, step=0.2
    )
    coolant_temp = st.number_input(
        "Coolant Temperature (°C)", min_value=50.0, max_value=210.0, value=78.4, step=0.5
    )

# Save user inputs into a structured DataFrame matching training feature order
input_df = pd.DataFrame([{
    "Engine_RPM": engine_rpm,
    "Lub_Oil_Pressure": lub_oil_pressure,
    "Fuel_Pressure": fuel_pressure,
    "Coolant_Pressure": coolant_pressure,
    "Lub_Oil_Temperature": lub_oil_temp,
    "Coolant_Temperature": coolant_temp
}])

with st.expander("View Input DataFrame Sent to Model"):
    st.dataframe(input_df, use_container_width=True)

# Predict Engine Condition (1 = Normal, 0 = Maintenance Required)
if st.button("Predict Engine Condition", type="primary", use_container_width=True):
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    prob_maintenance = float(probabilities[0])
    prob_normal = float(probabilities[1])

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(
            f"✅ **NORMAL OPERATION (Class 1)** — Engine health is normal "
            f"(Normal Probability: **{prob_normal:.1%}** | Maintenance Risk: **{prob_maintenance:.1%}**)."
        )
    else:
        st.error(
            f"⚠️ **MAINTENANCE REQUIRED (Class 0)** — Potential failure risk detected "
            f"(Maintenance Risk: **{prob_maintenance:.1%}** | Normal Probability: **{prob_normal:.1%}**). "
            "Schedule proactive inspection."
        )
