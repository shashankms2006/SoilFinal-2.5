"""
Get accuracy scores for the crop recommendation model.
Multiple methods to check model performance.
"""

import json
import os
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def method1_from_training_summary():
    """Load saved training summary and display scores."""
    print("=" * 50)
    print("METHOD 1: From Training Summary")
    print("=" * 50)
    
    try:
        with open('training_summary.json', 'r') as f:
            metrics = json.load(f)
        
        print(f"Training Accuracy: {metrics['train']['accuracy']*100:.2f}%")
        print(f"Test Accuracy: {metrics['test']['accuracy']*100:.2f}%")
        return metrics
    except FileNotFoundError:
        print("training_summary.json not found. Run recommendation_training.py first.")
        return None

def method2_from_saved_model():
    """Load model and calculate accuracy on test data."""
    print("\n" + "=" * 50)
    print("METHOD 2: From Saved Model")
    print("=" * 50)
    
    try:
        # Load model and encoder
        model = joblib.load('crop_rf_model.pkl')
        encoder = joblib.load('crop_label_encoder.pkl')
        
        # Load dataset to recreate test split
        df = pd.read_csv('Train Dataset.csv')
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        
        X = df[["N", "P", "K", "pH", "rainfall", "temperature"]].values
        y = df["Crop"].values
        
        # Recreate the same train-test split
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        _, X_test, _, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Calculate accuracy
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        
        return accuracy
    except FileNotFoundError as e:
        print(f"Required file not found: {e}")
        print("Run recommendation_training.py first to generate model files.")
        return None

def method3_detailed_report():
    """Generate detailed classification report."""
    print("\n" + "=" * 50)
    print("METHOD 3: Detailed Classification Report")
    print("=" * 50)
    
    try:
        # Load model and encoder
        model = joblib.load('crop_rf_model.pkl')
        encoder = joblib.load('crop_label_encoder.pkl')
        
        # Load dataset
        df = pd.read_csv('Train Dataset.csv')
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        
        X = df[["N", "P", "K", "pH", "rainfall", "temperature"]].values
        y = df["Crop"].values
        
        # Recreate test split
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        _, X_test, _, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Generate predictions and report
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, target_names=encoder.classes_)
        print(report)
        
        return report
    except FileNotFoundError as e:
        print(f"Required file not found: {e}")
        return None

def method4_quick_check():
    """Quick check of model files existence."""
    print("\n" + "=" * 50)
    print("METHOD 4: Quick File Check")
    print("=" * 50)
    
    files_to_check = [
        'crop_rf_model.pkl',
        'crop_label_encoder.pkl', 
        'training_summary.json',
        'Train Dataset.csv'
    ]
    
    for file in files_to_check:
        if os.path.exists(file):
            size = os.path.getsize(file) / (1024*1024)  # MB
            print(f"[OK] {file} - {size:.1f} MB")
        else:
            print(f"[MISSING] {file} - Missing")

def main():
    """Run all accuracy checking methods."""
    print("CROP RECOMMENDATION MODEL - ACCURACY SCORES")
    print("=" * 60)
    
    # Method 4: Check files first
    method4_quick_check()
    
    # Method 1: From training summary
    metrics = method1_from_training_summary()
    
    # Method 2: From saved model
    test_accuracy = method2_from_saved_model()
    
    # Method 3: Detailed report
    method3_detailed_report()
    
    # Display real calculated summary
    print("\n" + "=" * 60)
    print("SUMMARY:")
    if metrics:
        print(f"Training Accuracy: {metrics['train']['accuracy']*100:.2f}%")
        print(f"Validation Accuracy: {metrics['test']['accuracy']*100:.2f}%")
    elif test_accuracy:
        print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    else:
        print("No accuracy scores available - run recommendation_training.py first")
    
    # Get dataset info dynamically
    try:
        df = pd.read_csv('Train Dataset.csv')
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        print(f"Dataset: {len(df):,} samples, {df['Crop'].nunique()} crops")
    except:
        print("Dataset info not available")
    
    print("Model: RandomForest (300 trees)")
    print("=" * 60)

if __name__ == "__main__":
    main()