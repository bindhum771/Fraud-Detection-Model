Credit Card Fraud Detection App

Licensed by Google
This is a Streamlit web application for predicting fraudulent credit card transactions using a pre-trained machine learning model. The application also includes a feature to inspect any CSV file, making it a versatile tool for data exploration.

Features
Fraud Prediction: Predicts whether a credit card transaction is fraudulent based on user-entered data.

Interactive Form: Provides a user-friendly interface with input fields for transaction details.

Manual Data Uploader: Allows you to upload any CSV file to quickly inspect its contents, column information, and descriptive statistics.

Automated Data Download: The train_model.py script automatically downloads the necessary dataset from Kaggle Hub.

Requirements
To run this application, you need to have the following Python libraries installed:

streamlit

pandas

scikit-learn

joblib

kagglehub

You can install all of them at once using pip:

pip install streamlit pandas scikit-learn joblib kagglehub

Setup and Usage
Follow these two simple steps to get the application running on your local machine.

Step 1: Train the Model
The model must be trained and saved before the application can use it for predictions.

Make sure you have the train_model.py file in your project directory.

Open your terminal or command prompt.

Navigate to your project directory.

Run the training script with the following command:

python train_model.py

This script will automatically download the required dataset, train the model, and save it as fraud_detection_model.pkl.

Step 2: Run the Web Application
Once the model file is generated, you can start the application.

Make sure you have the app.py file in the same directory.

In your terminal, run the following command:

streamlit run app.py

Your web browser will automatically open and display the application.

How to Use the App
The application has two main sections:

Credit Card Fraud Predictor: This is the default view. Simply fill in the transaction details and click the "Predict Fraud" button to get a prediction.

Manual Dataset Uploader: Scroll to the bottom of the page to find the file uploader. Choose any .csv file from your computer to inspect its data.

Data Source
The model is trained on the Credit Card Fraud Detection dataset, available on Kaggle. The kagglehub library handles the downloading process automatically.

Author
Your Name Here