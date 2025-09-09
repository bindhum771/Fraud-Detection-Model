import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib
import kagglehub
import os

def load_and_prepare_data():
    """
    Downloads the Credit Card Fraud Detection dataset from KaggleHub and loads it.
    """
    try:
        print("Downloading Credit Card Fraud Detection dataset from KaggleHub...")
        # Download the latest version of the dataset
        path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        
        # The 'path' returned is the directory where the files are stored.
        # We need to find the specific CSV file within this directory.
        data_filepath = os.path.join(path, "creditcard.csv")
        
        # Load the dataset using the downloaded path
        df = pd.read_csv(data_filepath)
        
        # The target variable is 'Class' (0 for non-fraudulent, 1 for fraudulent)
        if 'Class' not in df.columns:
            raise KeyError("The 'Class' column was not found. Please ensure the dataset is correct.")
        
        # Separate features (X) and target (y)
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        return X, y
    except Exception as e:
        print(f"Error during data preparation: {e}")
        exit()

# --- Main Script ---
print("Loading and preparing Credit Card Fraud data...")
X, y = load_and_prepare_data()

# Create a full pipeline with preprocessing and the classifier
model_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
])

# Train the model
print("Training the Random Forest model on fraud detection data...")
model_pipeline.fit(X, y)

# Save the trained pipeline to a file
joblib.dump(model_pipeline, 'fraud_detection_model.pkl')

print("Model training complete and saved as 'fraud_detection_model.pkl'")
