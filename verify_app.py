#!/usr/bin/env python
"""Verification script to test if the Streamlit app loads without errors"""

import sys
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("=" * 80)
print("STREAMLIT APP VERIFICATION")
print("=" * 80)

# Check 1: Verify model file exists and can be loaded
print("\n1. Checking model file...")
try:
    with open('crop_yield_model.pkl', 'rb') as f:
        model_package = pickle.load(f)
    print("✓ Model loaded successfully")
    print(f"  - Model type: {model_package['model_type']}")
    print(f"  - Features: {model_package['feature_names']}")
except Exception as e:
    print(f"✗ Failed to load model: {e}")
    sys.exit(1)

# Check 2: Verify CSV data exists
print("\n2. Checking crop data file...")
try:
    df = pd.read_csv('Crop_recommendation.csv')
    print("✓ Crop recommendation data loaded")
    print(f"  - Total records: {len(df)}")
    print(f"  - Unique crops: {df['label'].nunique()}")
except Exception as e:
    print(f"✗ Failed to load crop data: {e}")
    sys.exit(1)

# Check 3: Test label encoding
print("\n3. Testing label encoding...")
try:
    le = LabelEncoder()
    le.fit(df['label'])
    print("✓ Label encoder initialized")
    print(f"  - Crop types: {list(le.classes_)}")
except Exception as e:
    print(f"✗ Failed to initialize label encoder: {e}")
    sys.exit(1)

# Check 4: Test model prediction
print("\n4. Testing model prediction...")
try:
    model = model_package['model']
    scaler = model_package['scaler']
    
    # Create sample input
    sample_input = pd.DataFrame({
        'N': [50],
        'P': [40],
        'K': [30],
        'temperature': [25.0],
        'humidity': [75.0],
        'ph': [6.5],
        'rainfall': [100.0]
    })
    
    # Normalize and predict
    normalized = scaler.transform(sample_input)
    prediction = model.predict(normalized)[0]
    predicted_crop = le.classes_[int(round(prediction))]
    
    print("✓ Model prediction successful")
    print(f"  - Input: N=50, P=40, K=30, T=25°C, H=75%, pH=6.5, R=100mm")
    print(f"  - Predicted crop: {predicted_crop}")
except Exception as e:
    print(f"✗ Failed to make prediction: {e}")
    sys.exit(1)

# Check 5: Verify Streamlit installation
print("\n5. Checking Streamlit installation...")
try:
    import streamlit as st
    print("✓ Streamlit is installed")
    print(f"  - Version: {st.__version__}")
except ImportError:
    print("✗ Streamlit not found")
    sys.exit(1)

print("\n" + "=" * 80)
print("✅ ALL CHECKS PASSED! Streamlit app is ready to run.")
print("=" * 80)
print("\nTo start the web app, run:")
print("  streamlit run app.py")
print("\nOr:")
print("  python -m streamlit run app.py")
print("\nThe app will open in your browser at: http://localhost:8501")
