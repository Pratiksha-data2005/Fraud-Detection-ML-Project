import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load saved files
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, 'fraud_detection_model.pkl'))
threshold = joblib.load(os.path.join(BASE_DIR, 'fraud_threshold.pkl'))

encoder = joblib.load('fraud_encoder.pkl')
scaler = joblib.load('fraud_scaler.pkl')

categorical_features = joblib.load('categorical_features.pkl')
numerical_features = joblib.load('numerical_features.pkl')

# App heading
st.title("Fraud Detection System")

st.write("Enter transaction details to check whether a transaction is fraudulent.")
st.subheader("Enter Transaction Details")

# Numerical Inputs
transaction_amount = st.number_input("Transaction Amount", min_value=0.0, value=1000.0)

time_of_transaction = st.number_input("Time of Transaction", min_value=0.0, max_value=23.0, value=12.0)

previous_fraud = st.number_input("Previous Fraudulent Transactions", min_value=0, value=0)

account_age = st.number_input("Account Age", min_value=0, value=12)

transactions_24h = st.number_input("Number of Transactions Last 24H", min_value=0, value=1)

amount_missing = st.selectbox("Amount Missing", [0, 1])

time_missing = st.selectbox("Time Missing", [0, 1])
# Categorical Inputs

transaction_type = st.selectbox(
    "Transaction Type",
    ['ATM Withdrawal', 'Bank Transfer', 'Bill Payment',
     'Online Purchase', 'POS Payment']
)

device_used = st.selectbox(
    "Device Used",
    ['Desktop', 'Mobile', 'Tablet', 'Unknown', 'Unknown Device']
)

location = st.selectbox(
    "Location",
    ['Boston', 'Chicago', 'Houston', 'Los Angeles',
     'Miami', 'New York', 'San Francisco', 'Seattle', 'Unknown']
)

payment_method = st.selectbox(
    "Payment Method",
    ['Credit Card', 'Debit Card', 'Invalid Method',
     'Net Banking', 'UPI', 'Unknown']
)
# Create Input DataFrame

input_data = pd.DataFrame({
    'Transaction_Amount': [transaction_amount],
    'Time_of_Transaction': [time_of_transaction],
    'Previous_Fraudulent_Transactions': [previous_fraud],
    'Account_Age': [account_age],
    'Number_of_Transactions_Last_24H': [transactions_24h],
    'Amount_Missing': [amount_missing],
    'Time_Missing': [time_missing],
    'Transaction_Type': [transaction_type],
    'Device_Used': [device_used],
    'Location': [location],
    'Payment_Method': [payment_method]
})
# Encoding

input_encoded = encoder.transform(input_data[categorical_features])

# Scaling

input_scaled = scaler.transform(input_data[numerical_features])

# Combine Numerical and Categorical Data

input_processed = np.concatenate(
    [input_scaled, input_encoded],
    axis=1
)
# Fraud Prediction

if st.button("Check Transaction"):

    fraud_probability = model.predict_proba(input_processed)[0][1]

    prediction = int(fraud_probability >= threshold)

    st.write("Fraud Probability:", round(fraud_probability * 100, 2), "%")

    if prediction == 1:
        st.error("⚠️ Fraudulent Transaction Detected!")
    else:
        st.success("✅ Legitimate Transaction")
