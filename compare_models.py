import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("REGRESSION MODELS COMPARISON - RMSE & R² SCORE ANALYSIS")
print("=" * 100)

# Load preprocessed data
print("\nLoading preprocessed data...")
try:
    with open('preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    print("✓ Data loaded successfully\n")
except Exception as e:
    print(f"Error loading data: {e}\n")
    exit()

# Dictionary to store models and their configurations
models_config = {
    'Linear Regression': {
        'model': LinearRegression(),
        'params': 'Default parameters'
    },
    'Decision Tree Regressor': {
        'model': DecisionTreeRegressor(max_depth=10, random_state=42, min_samples_split=5, min_samples_leaf=2),
        'params': 'max_depth=10, min_samples_split=5, min_samples_leaf=2'
    },
    'Random Forest Regressor': {
        'model': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, 
                                      min_samples_split=5, min_samples_leaf=2, n_jobs=-1),
        'params': 'n_estimators=100, max_depth=10, min_samples_split=5, min_samples_leaf=2'
    }
}

# Train and evaluate each model
results = []

print("Training models and evaluating performance...\n")
print("-" * 100)

for model_name, config in models_config.items():
    print(f"\nTraining: {model_name}")
    print(f"Parameters: {config['params']}")
    
    # Train the model
    model = config['model']
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics for training set
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    
    # Calculate metrics for testing set
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    # Store results
    results.append({
        'Model': model_name,
        'Train RMSE': train_rmse,
        'Test RMSE': test_rmse,
        'Train R²': train_r2,
        'Test R²': test_r2,
        'Train MAE': train_mae,
        'Test MAE': test_mae
    })
    
    print(f"✓ Training complete")
    print(f"  Train RMSE: {train_rmse:.6f} | Test RMSE: {test_rmse:.6f}")
    print(f"  Train R²: {train_r2:.6f} | Test R²: {test_r2:.6f}")

# Create comprehensive comparison table
print("\n" + "=" * 100)
print("MODEL COMPARISON - DETAILED RESULTS")
print("=" * 100)

results_df = pd.DataFrame(results)

# Display full comparison
print("\n1. FULL PERFORMANCE COMPARISON:")
print("-" * 100)
print(results_df.to_string(index=False))

# Display RMSE comparison
print("\n\n2. RMSE (Root Mean Squared Error) COMPARISON:")
print("-" * 100)
rmse_df = results_df[['Model', 'Train RMSE', 'Test RMSE']].copy()
rmse_df['Difference'] = abs(rmse_df['Test RMSE'] - rmse_df['Train RMSE'])
rmse_df = rmse_df.sort_values('Test RMSE')
print(rmse_df.to_string(index=False))
print(f"\nBest Model (Lowest Test RMSE): {rmse_df.iloc[0]['Model']} ({rmse_df.iloc[0]['Test RMSE']:.6f})")

# Display R² Score comparison
print("\n\n3. R² SCORE COMPARISON:")
print("-" * 100)
r2_df = results_df[['Model', 'Train R²', 'Test R²']].copy()
r2_df['Difference'] = abs(r2_df['Test R²'] - r2_df['Train R²'])
r2_df = r2_df.sort_values('Test R²', ascending=False)
print(r2_df.to_string(index=False))
print(f"\nBest Model (Highest Test R²): {r2_df.iloc[0]['Model']} ({r2_df.iloc[0]['Test R²']:.6f})")

# Display MAE comparison
print("\n\n4. MAE (Mean Absolute Error) COMPARISON:")
print("-" * 100)
mae_df = results_df[['Model', 'Train MAE', 'Test MAE']].copy()
mae_df = mae_df.sort_values('Test MAE')
print(mae_df.to_string(index=False))
print(f"\nBest Model (Lowest Test MAE): {mae_df.iloc[0]['Model']} ({mae_df.iloc[0]['Test MAE']:.6f})")

# Summary insights
print("\n" + "=" * 100)
print("SUMMARY & INSIGHTS")
print("=" * 100)

best_model_r2 = r2_df.iloc[0]['Model']
best_r2_score = r2_df.iloc[0]['Test R²']
best_model_rmse = rmse_df.iloc[0]['Model']
best_rmse_score = rmse_df.iloc[0]['Test RMSE']

print(f"\n✓ BEST MODEL (by R² Score): {best_model_r2}")
print(f"  - R² Score: {best_r2_score:.6f} (explains {best_r2_score*100:.2f}% of variance)")
print(f"  - Test RMSE: {results_df[results_df['Model'] == best_model_r2]['Test RMSE'].values[0]:.6f}")
print(f"  - Test MAE: {results_df[results_df['Model'] == best_model_r2]['Test MAE'].values[0]:.6f}")

print(f"\n✓ BEST MODEL (by RMSE): {best_model_rmse}")
print(f"  - Test RMSE: {best_rmse_score:.6f}")
print(f"  - R² Score: {results_df[results_df['Model'] == best_model_rmse]['Test R²'].values[0]:.6f}")
print(f"  - Test MAE: {results_df[results_df['Model'] == best_model_rmse]['Test MAE'].values[0]:.6f}")

# Analyze overfitting
print(f"\n✓ OVERFITTING ANALYSIS:")
print(f"  Model | Train R² | Test R² | Difference")
print(f"  " + "-" * 45)
for idx, row in results_df.iterrows():
    diff = abs(row['Train R²'] - row['Test R²'])
    status = "Good Generalization" if diff < 0.05 else "Potential Overfitting" if diff > 0.1 else "Moderate"
    print(f"  {row['Model']:25s} | {row['Train R²']:8.4f} | {row['Test R²']:7.4f} | {diff:.4f} ({status})")

# Ranking
print(f"\n✓ OVERALL RANKING (by Test R² Score):")
ranking = results_df.sort_values('Test R²', ascending=False).reset_index(drop=True)
for idx, row in ranking.iterrows():
    print(f"  {idx+1}. {row['Model']:30s} - R²: {row['Test R²']:.6f}, RMSE: {row['Test RMSE']:.6f}, MAE: {row['Test MAE']:.6f}")

print("\n" + "=" * 100)
print("COMPARISON COMPLETE!")
print("=" * 100)

# Create detailed comparison CSV file
comparison_csv = pd.DataFrame({
    'Model': results_df['Model'],
    'Train RMSE': results_df['Train RMSE'].round(6),
    'Test RMSE': results_df['Test RMSE'].round(6),
    'Train R²': results_df['Train R²'].round(6),
    'Test R²': results_df['Test R²'].round(6),
    'Train MAE': results_df['Train MAE'].round(6),
    'Test MAE': results_df['Test MAE'].round(6)
})

comparison_csv.to_csv('model_comparison_results.csv', index=False)
print("\n✓ Results saved to: model_comparison_results.csv")
