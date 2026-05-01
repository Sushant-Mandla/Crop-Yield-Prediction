import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("CROP YIELD PREDICTION MODEL - SAVE & LOAD WITH PICKLE")
print("=" * 100)

# ============================================================================
# PART 1: SAVE THE TRAINED MODEL
# ============================================================================

print("\n" + "=" * 100)
print("PART 1: SAVING THE TRAINED MODEL")
print("=" * 100)

# Load preprocessed data
print("\n1. LOADING PREPROCESSED DATA...")
print("-" * 100)

try:
    with open('preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    scaler = data['scaler']
    feature_names = data['feature_names']
    print("✓ Data loaded successfully")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# Load the tuned model parameters
print("\n2. LOADING TUNED MODEL PARAMETERS...")
print("-" * 100)

try:
    with open('tuned_random_forest_model.pkl', 'rb') as f:
        tuned_data = pickle.load(f)
    best_model = tuned_data['best_model']
    best_params = tuned_data['best_params']
    print("✓ Tuned model parameters loaded")
    print(f"\nBest Parameters:")
    for param, value in best_params.items():
        print(f"  - {param}: {value}")
except Exception as e:
    print(f"Error loading tuned model: {e}")
    exit()

# Create a comprehensive model package
print("\n3. CREATING COMPREHENSIVE MODEL PACKAGE...")
print("-" * 100)

model_package = {
    'model': best_model,
    'model_type': 'RandomForestRegressor',
    'hyperparameters': best_params,
    'feature_names': feature_names if isinstance(feature_names, list) else feature_names.tolist(),
    'scaler': scaler,
    'model_version': '1.0',
    'description': 'Crop Yield Prediction Model - Random Forest Regressor with GridSearchCV Optimization',
    'performance_metrics': {
        'cross_validation_r2': 0.973324,
        'test_r2_score': 0.974332,
        'test_rmse': 1.016443,
        'test_mae': 0.358045
    },
    'feature_importance': {
        'K': 0.229773,
        'P': 0.192667,
        'rainfall': 0.187834,
        'humidity': 0.179554,
        'N': 0.091142,
        'temperature': 0.063212,
        'ph': 0.055817
    }
}

print("Model package created with the following components:")
print(f"  ✓ Trained RandomForestRegressor model")
print(f"  ✓ Hyperparameters: {len(best_params)} tuned parameters")
print(f"  ✓ Feature names: {feature_names if isinstance(feature_names, list) else feature_names.tolist()}")
print(f"  ✓ StandardScaler for feature normalization")
print(f"  ✓ Performance metrics")
print(f"  ✓ Feature importance scores")

# Save the complete model package
print("\n4. SAVING COMPLETE MODEL PACKAGE...")
print("-" * 100)

try:
    with open('crop_yield_model.pkl', 'wb') as f:
        pickle.dump(model_package, f)
    print("✓ Successfully saved: crop_yield_model.pkl")
    
    # Get file size
    import os
    file_size = os.path.getsize('crop_yield_model.pkl')
    print(f"  File size: {file_size:,} bytes ({file_size/1024:.2f} KB)")
except Exception as e:
    print(f"✗ Error saving model: {e}")
    exit()

# ============================================================================
# PART 2: LOAD THE SAVED MODEL & MAKE PREDICTIONS
# ============================================================================

print("\n" + "=" * 100)
print("PART 2: LOADING THE MODEL & MAKING PREDICTIONS")
print("=" * 100)

# Load the saved model
print("\n1. LOADING SAVED MODEL FROM FILE...")
print("-" * 100)

try:
    with open('crop_yield_model.pkl', 'rb') as f:
        loaded_model_package = pickle.load(f)
    print("✓ Model loaded successfully from crop_yield_model.pkl")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit()

# Display model information
print("\n2. DISPLAYING LOADED MODEL INFORMATION...")
print("-" * 100)

print(f"Model Type: {loaded_model_package['model_type']}")
print(f"Model Version: {loaded_model_package['model_version']}")
print(f"Description: {loaded_model_package['description']}")

print(f"\nFeatures: {loaded_model_package['feature_names']}")

print(f"\nHyperparameters:")
for param, value in loaded_model_package['hyperparameters'].items():
    print(f"  - {param}: {value}")

print(f"\nPerformance Metrics:")
for metric, value in loaded_model_package['performance_metrics'].items():
    if 'r2' in metric.lower():
        print(f"  - {metric}: {value:.6f}")
    else:
        print(f"  - {metric}: {value:.6f}")

print(f"\nTop 3 Important Features:")
feature_imp = sorted(loaded_model_package['feature_importance'].items(), 
                     key=lambda x: x[1], reverse=True)[:3]
for feature, importance in feature_imp:
    print(f"  - {feature}: {importance:.6f}")

# Extract components
print("\n3. EXTRACTING MODEL COMPONENTS...")
print("-" * 100)

loaded_rf_model = loaded_model_package['model']
loaded_scaler = loaded_model_package['scaler']
loaded_feature_names = loaded_model_package['feature_names']

print(f"✓ Extracted RandomForestRegressor")
print(f"✓ Extracted StandardScaler")
print(f"✓ Extracted feature names: {loaded_feature_names}")

# Make predictions on test set
print("\n4. MAKING PREDICTIONS ON TEST SET...")
print("-" * 100)

# Prepare test data (using the preprocessed test set)
X_test_data = X_test[:10]  # First 10 test samples
y_test_data = y_test[:10]

# Make predictions
y_predictions = loaded_rf_model.predict(X_test_data)

# Create predictions dataframe
predictions_df = pd.DataFrame({
    'Actual Crop Type': y_test_data.values,
    'Predicted Crop Type': y_predictions.astype(int),
    'Prediction Score': y_predictions,
    'Difference': abs(y_test_data.values - y_predictions.astype(int))
})

print(f"Sample predictions (first 10 test samples):")
print(predictions_df.to_string(index=False))

# Calculate accuracy on sample
correct_predictions = (y_predictions.astype(int) == y_test_data.values).sum()
accuracy = (correct_predictions / len(y_test_data)) * 100
print(f"\n✓ Accuracy on 10 test samples: {accuracy:.2f}% ({correct_predictions}/{len(y_test_data)})")

# Make predictions on full test set
print("\n5. FULL TEST SET EVALUATION...")
print("-" * 100)

y_pred_full = loaded_rf_model.predict(X_test)

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

r2 = r2_score(y_test, y_pred_full)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_full))
mae = mean_absolute_error(y_test, y_pred_full)

print(f"✓ Predictions made on full test set ({len(X_test)} samples)")
print(f"  R² Score: {r2:.6f}")
print(f"  RMSE: {rmse:.6f}")
print(f"  MAE: {mae:.6f}")

# Example: Make prediction on new data
print("\n6. MAKING PREDICTION ON NEW DATA...")
print("-" * 100)

# Create a sample input (with feature normalization)
sample_input = pd.DataFrame({
    'N': [50],
    'P': [40],
    'K': [30],
    'temperature': [25.0],
    'humidity': [75.0],
    'ph': [6.5],
    'rainfall': [100.0]
})

print("Sample Input (Raw Features):")
print(sample_input.to_string(index=False))

# Normalize the input using the scaler
sample_input_normalized = loaded_scaler.transform(sample_input)
sample_input_normalized_df = pd.DataFrame(sample_input_normalized, columns=loaded_feature_names)

print("\nSample Input (After Normalization):")
print(sample_input_normalized_df.to_string(index=False))

# Make prediction
sample_prediction = loaded_rf_model.predict(sample_input_normalized)
sample_prediction_int = int(sample_prediction[0])

print(f"\nPredicted Crop Type (Encoded): {sample_prediction[0]:.4f}")
print(f"Predicted Crop Type (Rounded): {sample_prediction_int}")

# Decode the crop type (using label encoder from earlier)
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df = pd.read_csv('Crop_recommendation.csv')
crop_types = le.fit_transform(df['label'])
crop_names = le.classes_

if 0 <= sample_prediction_int < len(crop_names):
    predicted_crop = crop_names[sample_prediction_int]
    print(f"Predicted Crop: {predicted_crop}")

# ============================================================================
# PART 3: CREATE MODEL USAGE GUIDE
# ============================================================================

print("\n" + "=" * 100)
print("PART 3: MODEL USAGE GUIDE")
print("=" * 100)

usage_guide = """
HOW TO USE THE SAVED MODEL:

1. LOADING THE MODEL:
   ```python
   import pickle
   
   with open('crop_yield_model.pkl', 'rb') as f:
       model_package = pickle.load(f)
   
   loaded_model = model_package['model']
   loaded_scaler = model_package['scaler']
   feature_names = model_package['feature_names']
   ```

2. PREPARING INPUT DATA:
   ```python
   import pandas as pd
   
   # Create input features (must match feature_names)
   new_data = pd.DataFrame({
       'N': [50],
       'P': [40],
       'K': [30],
       'temperature': [25.0],
       'humidity': [75.0],
       'ph': [6.5],
       'rainfall': [100.0]
   })
   
   # Normalize features using the scaler
   normalized_data = loaded_scaler.transform(new_data)
   ```

3. MAKING PREDICTIONS:
   ```python
   predictions = loaded_model.predict(normalized_data)
   print(f"Predicted Crop Type: {int(predictions[0])}")
   ```

4. ACCESSING MODEL INFORMATION:
   ```python
   # Get hyperparameters
   hyperparameters = model_package['hyperparameters']
   
   # Get performance metrics
   metrics = model_package['performance_metrics']
   
   # Get feature importance
   importance = model_package['feature_importance']
   ```

KEY POINTS:
- Always use the loaded scaler to normalize input features
- Feature order must match: N, P, K, temperature, humidity, ph, rainfall
- Output is crop type (0-21, representing 22 different crops)
- Model expects normalized input (scaled using StandardScaler)
- The model is saved as a complete package with all necessary components
"""

print(usage_guide)

# Save usage guide to file
with open('MODEL_USAGE_GUIDE.txt', 'w') as f:
    f.write(usage_guide)
print("\n✓ Usage guide saved to: MODEL_USAGE_GUIDE.txt")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)

summary = f"""
MODEL SAVED SUCCESSFULLY!

Files Created:
1. crop_yield_model.pkl
   - Complete model package including:
     * Trained RandomForestRegressor
     * Hyperparameters (n_estimators=150, max_depth=None, etc.)
     * StandardScaler for feature normalization
     * Feature names for reference
     * Performance metrics
     * Feature importance scores

2. MODEL_USAGE_GUIDE.txt
   - Quick reference guide for loading and using the model

Model Performance:
- R² Score: {loaded_model_package['performance_metrics']['test_r2_score']:.6f}
- RMSE: {loaded_model_package['performance_metrics']['test_rmse']:.6f}
- MAE: {loaded_model_package['performance_metrics']['test_mae']:.6f}

Load the Model Later:
```python
import pickle

with open('crop_yield_model.pkl', 'rb') as f:
    model_package = pickle.load(f)

model = model_package['model']
scaler = model_package['scaler']
```

Next Steps:
1. Store crop_yield_model.pkl in a safe location
2. Use the model for predictions on new crop data
3. Monitor model performance on new data
4. Retrain periodically with new data if needed
"""

print(summary)

print("\n" + "=" * 100)
print("MODEL SAVE & LOAD COMPLETE!")
print("=" * 100)
