import streamlit as st
import numpy as np
import pickle
import pandas as pd
import seaborn as sns



# Load model, scaler, feature names
model        = pickle.load(open('best_model.pkl', 'rb'))
scaler       = pickle.load(open('scalerrr.pkl', 'rb'))
feature_names = pickle.load(open('feature_names.pkl', 'rb'))

st.title("📊 Customer Churn Prediction App")
st.write("Enter customer details to predict whether they will churn or not.")

# ── INPUTS ──────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    gender           = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen   = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner          = st.selectbox("Partner", ["Yes", "No"])
    dependents       = st.selectbox("Dependents", ["Yes", "No"])
    tenure           = st.slider("Tenure (Months)", 0, 72, 12)
    phone_service    = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines   = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security  = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    online_backup    = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
    tech_support      = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    streaming_tv      = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    streaming_movies  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    contract          = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method    = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                                         "Bank transfer (automatic)",
                                                         "Credit card (automatic)"])
    monthly_charges   = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0)
    total_charges     = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)

# ── ENCODING ────────────────────────────────────────────
def encode_input():
    yes_no        = {"Yes": 1, "No": 0}
    yes_no_nps    = {"Yes": 1, "No": 0, "No phone service": 2}
    yes_no_nis    = {"Yes": 1, "No": 0, "No internet service": 2}
    gender_map    = {"Male": 1, "Female": 0}
    internet_map  = {"DSL": 0, "Fiber optic": 1, "No": 2}
    contract_map  = {"Month-to-month": 0, "One year": 1, "Two year": 2}
    payment_map   = {
        "Electronic check": 0, "Mailed check": 1,
        "Bank transfer (automatic)": 2, "Credit card (automatic)": 3
    }

    # Must match EXACTLY the order in feature_names
    data = {
        "gender":           gender_map[gender],
        "SeniorCitizen":    1 if senior_citizen == "Yes" else 0,
        "Partner":          yes_no[partner],
        "Dependents":       yes_no[dependents],
        "tenure":           tenure,
        "PhoneService":     yes_no[phone_service],
        "MultipleLines":    yes_no_nps[multiple_lines],
        "InternetService":  internet_map[internet_service],
        "OnlineSecurity":   yes_no_nis[online_security],
        "OnlineBackup":     yes_no_nis[online_backup],
        "DeviceProtection": yes_no_nis[device_protection],
        "TechSupport":      yes_no_nis[tech_support],
        "StreamingTV":      yes_no_nis[streaming_tv],
        "StreamingMovies":  yes_no_nis[streaming_movies],
        "Contract":         contract_map[contract],
        "PaperlessBilling": yes_no[paperless_billing],
        "PaymentMethod":    payment_map[payment_method],
        "MonthlyCharges":   monthly_charges,
        "TotalCharges":     total_charges,
    }

    df_input = pd.DataFrame([data])[feature_names]  # enforces correct column order
    return df_input.values

# ── PREDICTION ──────────────────────────────────────────
if st.button("Predict Churn"):
    input_data   = encode_input()
    input_scaled = scaler.transform(input_data)

    prediction  = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to CHURN\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ Customer is likely to STAY\nProbability: {1 - probability:.2f}")