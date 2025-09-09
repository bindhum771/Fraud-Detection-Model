import streamlit as st
import pandas as pd
import joblib
import os

# --- Main App Logic (Default View) ---
st.set_page_config(page_title="Credit Fraud Predictor", layout="centered")
st.title("💳 Credit Card Fraud Predictor")
st.markdown("Use the form below to predict if a transaction is fraudulent.")
st.markdown("---")

# Load the trained model pipeline
model_path = 'fraud_detection_model.pkl'
try:
    if not os.path.exists(model_path):
        st.error(f"Model file '{model_path}' not found. Please run 'train_model.py' first.")
    else:
        model_pipeline = joblib.load(model_path)

        # Input form for user data
        with st.form(key='fraud_form'):
            st.subheader("Enter Transaction Details")
            time = st.number_input('Time (in seconds from first transaction)', min_value=0, value=172792, key='input_time')
            amount = st.number_input('Transaction Amount', min_value=0.0, value=10.0, key='input_amount')

            st.subheader("Advanced Features (Principal Components V1-V28)")
            st.markdown("Enter the values for the principal component features below:")
            
            # Using columns for a cleaner layout
            cols = st.columns(4)
            v_features = {}
            for i in range(28):
                v_index = i + 1
                v_features[f'V{v_index}'] = cols[i % 4].number_input(f'V{v_index}', value=0.0, step=0.01, key=f'V{v_index}')

            submit_button = st.form_submit_button(label='Predict Fraud')

        if submit_button:
            input_data = {
                'Time': time,
                'Amount': amount,
                **v_features
            }
            features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            input_df = pd.DataFrame([input_data], columns=features)
            
            prediction = model_pipeline.predict(input_df)[0]
            prediction_proba = model_pipeline.predict_proba(input_df)[0]

            st.markdown("---")
            
            if prediction == 1:
                st.error("⚠️ Prediction: This transaction is likely fraudulent!")
                st.info(f"Probability of Fraud: {prediction_proba[1]:.2f}%")
            else:
                st.success("✅ Prediction: This transaction is likely not fraudulent.")
                st.info(f"Probability of Not Fraud: {prediction_proba[0]:.2f}%")

except FileNotFoundError:
    st.error(f"The model file '{model_path}' was not found. Please run the `train_model.py` script first to generate the model.")

# --- Manual CSV Uploader Section ---
st.markdown("---")
st.header("📂 Manual Dataset Uploader")
st.markdown("Upload any CSV file to inspect its contents and basic statistics.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("File uploaded and read successfully!")
        
        st.subheader("DataFrame Preview")
        st.dataframe(df.head())
        
        st.subheader("Data Summary")
        st.write(f"**Number of Rows:** {df.shape[0]}")
        st.write(f"**Number of Columns:** {df.shape[1]}")
        
        st.subheader("Column Information")
        info_df = pd.DataFrame({
            'Column Name': df.columns,
            'Data Type': df.dtypes
        })
        st.table(info_df)
        
        st.subheader("Descriptive Statistics")
        st.write(df.describe())
        
    except Exception as e:
        st.error(f"There was an error processing the file: {e}")
        st.info("Please ensure the file is a valid CSV and is not corrupted.")
