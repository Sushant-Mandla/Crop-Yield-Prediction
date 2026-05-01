import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("CROP YIELD PREDICTION - MODEL TRAINING & EVALUATION")
print("=" * 80)

# Load preprocessed data
print("\n1. LOADING PREPROCESSED DATA...")
print("-" * 80)

try:
    with open('preprocessed_data.pkl', 'rb') as f:
        data = pickle.load(f)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    print("✓ Data loaded from preprocessed_data.pkl")
except:
    # Fallback to loading from CSV if pickle file not available
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
    y_train = pd.read_csv('y_train.csv')['label'].values
    y_test = pd.read_csv('y_test.csv')['label'].values
    print("✓ Data loaded from CSV files")

print(f"Training set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")
print(f"Number of features: {X_train.shape[1]}")

# Dictionary to store model results
results = {}

# 2. Linear Regression
print("\n2. TRAINING LINEAR REGRESSION MODEL...")
print("-" * 80)

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)

results['Linear Regression'] = {
    'model': lr_model,
    'predictions': y_pred_lr,
    'rmse': rmse_lr,
    'r2': r2_lr,
    'mae': mae_lr
}

print(f"✓ Model trained successfully")
print(f"  RMSE: {rmse_lr:.4f}")
print(f"  R² Score: {r2_lr:.4f}")
print(f"  MAE: {mae_lr:.4f}")

# Feature importance (coefficients)
print(f"\n  Feature Coefficients:")
feature_importance_lr = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': lr_model.coef_
}).sort_values('Coefficient', ascending=False, key=abs)
print(feature_importance_lr.to_string(index=False))

# 3. Decision Tree Regressor
print("\n3. TRAINING DECISION TREE REGRESSOR...")
print("-" * 80)

dt_model = DecisionTreeRegressor(max_depth=10, random_state=42, min_samples_split=5, min_samples_leaf=2)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

rmse_dt = np.sqrt(mean_squared_error(y_test, y_pred_dt))
r2_dt = r2_score(y_test, y_pred_dt)
mae_dt = mean_absolute_error(y_test, y_pred_dt)

results['Decision Tree'] = {
    'model': dt_model,
    'predictions': y_pred_dt,
    'rmse': rmse_dt,
    'r2': r2_dt,
    'mae': mae_dt
}

print(f"✓ Model trained successfully")
print(f"  RMSE: {rmse_dt:.4f}")
print(f"  R² Score: {r2_dt:.4f}")
print(f"  MAE: {mae_dt:.4f}")

# Feature importance
print(f"\n  Feature Importance:")
feature_importance_dt = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance_dt.to_string(index=False))

# 4. Random Forest Regressor
print("\n4. TRAINING RANDOM FOREST REGRESSOR...")
print("-" * 80)

rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, 
                                 min_samples_split=5, min_samples_leaf=2, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)

results['Random Forest'] = {
    'model': rf_model,
    'predictions': y_pred_rf,
    'rmse': rmse_rf,
    'r2': r2_rf,
    'mae': mae_rf
}

print(f"✓ Model trained successfully")
print(f"  RMSE: {rmse_rf:.4f}")
print(f"  R² Score: {r2_rf:.4f}")
print(f"  MAE: {mae_rf:.4f}")

# Feature importance
print(f"\n  Feature Importance:")
feature_importance_rf = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance_rf.to_string(index=False))

# 5. Model Comparison
print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'RMSE': [results[m]['rmse'] for m in results.keys()],
    'R² Score': [results[m]['r2'] for m in results.keys()],
    'MAE': [results[m]['mae'] for m in results.keys()]
})

print("\n" + comparison_df.to_string(index=False))

# Find best model
best_model_r2 = comparison_df.loc[comparison_df['R² Score'].idxmax()]
best_model_rmse = comparison_df.loc[comparison_df['RMSE'].idxmin()]

print(f"\n✓ Best Model (by R² Score): {best_model_r2['Model']} (R² = {best_model_r2['R² Score']:.4f})")
print(f"✓ Best Model (by RMSE): {best_model_rmse['Model']} (RMSE = {best_model_rmse['RMSE']:.4f})")

# 6. Visualizations
print("\n5. GENERATING COMPARISON VISUALIZATIONS...")
print("-" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Crop Yield Prediction Models - Comparison', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted (Linear Regression)
ax1 = axes[0, 0]
ax1.scatter(y_test, y_pred_lr, alpha=0.5, color='steelblue', edgecolors='black', linewidth=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax1.set_xlabel('Actual Crop Type', fontsize=10)
ax1.set_ylabel('Predicted Crop Type', fontsize=10)
ax1.set_title(f'Linear Regression\nR² = {r2_lr:.4f}, RMSE = {rmse_lr:.4f}', fontsize=11, fontweight='bold')
ax1.grid(alpha=0.3)

# Plot 2: Actual vs Predicted (Decision Tree)
ax2 = axes[0, 1]
ax2.scatter(y_test, y_pred_dt, alpha=0.5, color='coral', edgecolors='black', linewidth=0.5)
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax2.set_xlabel('Actual Crop Type', fontsize=10)
ax2.set_ylabel('Predicted Crop Type', fontsize=10)
ax2.set_title(f'Decision Tree Regressor\nR² = {r2_dt:.4f}, RMSE = {rmse_dt:.4f}', fontsize=11, fontweight='bold')
ax2.grid(alpha=0.3)

# Plot 3: Actual vs Predicted (Random Forest)
ax3 = axes[0, 2]
ax3.scatter(y_test, y_pred_rf, alpha=0.5, color='lightgreen', edgecolors='black', linewidth=0.5)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax3.set_xlabel('Actual Crop Type', fontsize=10)
ax3.set_ylabel('Predicted Crop Type', fontsize=10)
ax3.set_title(f'Random Forest Regressor\nR² = {r2_rf:.4f}, RMSE = {rmse_rf:.4f}', fontsize=11, fontweight='bold')
ax3.grid(alpha=0.3)

# Plot 4: Residuals (Linear Regression)
ax4 = axes[1, 0]
residuals_lr = y_test - y_pred_lr
ax4.scatter(y_pred_lr, residuals_lr, alpha=0.5, color='steelblue', edgecolors='black', linewidth=0.5)
ax4.axhline(y=0, color='r', linestyle='--', lw=2)
ax4.set_xlabel('Predicted Values', fontsize=10)
ax4.set_ylabel('Residuals', fontsize=10)
ax4.set_title('Linear Regression - Residuals', fontsize=11, fontweight='bold')
ax4.grid(alpha=0.3)

# Plot 5: Residuals (Decision Tree)
ax5 = axes[1, 1]
residuals_dt = y_test - y_pred_dt
ax5.scatter(y_pred_dt, residuals_dt, alpha=0.5, color='coral', edgecolors='black', linewidth=0.5)
ax5.axhline(y=0, color='r', linestyle='--', lw=2)
ax5.set_xlabel('Predicted Values', fontsize=10)
ax5.set_ylabel('Residuals', fontsize=10)
ax5.set_title('Decision Tree - Residuals', fontsize=11, fontweight='bold')
ax5.grid(alpha=0.3)

# Plot 6: Residuals (Random Forest)
ax6 = axes[1, 2]
residuals_rf = y_test - y_pred_rf
ax6.scatter(y_pred_rf, residuals_rf, alpha=0.5, color='lightgreen', edgecolors='black', linewidth=0.5)
ax6.axhline(y=0, color='r', linestyle='--', lw=2)
ax6.set_xlabel('Predicted Values', fontsize=10)
ax6.set_ylabel('Residuals', fontsize=10)
ax6.set_title('Random Forest - Residuals', fontsize=11, fontweight='bold')
ax6.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison.png")

# 6b. Create metrics comparison bar chart
fig2, axes2 = plt.subplots(1, 3, figsize=(16, 5))
fig2.suptitle('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')

models = list(results.keys())
rmse_values = [results[m]['rmse'] for m in models]
r2_values = [results[m]['r2'] for m in models]
mae_values = [results[m]['mae'] for m in models]

# RMSE comparison
ax_rmse = axes2[0]
colors_rmse = ['steelblue', 'coral', 'lightgreen']
bars_rmse = ax_rmse.bar(models, rmse_values, color=colors_rmse, edgecolor='black', linewidth=1.5)
ax_rmse.set_ylabel('RMSE', fontsize=11, fontweight='bold')
ax_rmse.set_title('Root Mean Squared Error (Lower is Better)', fontsize=12, fontweight='bold')
ax_rmse.grid(axis='y', alpha=0.3)
for bar in bars_rmse:
    height = bar.get_height()
    ax_rmse.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=10)

# R² Score comparison
ax_r2 = axes2[1]
bars_r2 = ax_r2.bar(models, r2_values, color=colors_rmse, edgecolor='black', linewidth=1.5)
ax_r2.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax_r2.set_title('R² Score (Higher is Better)', fontsize=12, fontweight='bold')
ax_r2.set_ylim([0, 1])
ax_r2.grid(axis='y', alpha=0.3)
for bar in bars_r2:
    height = bar.get_height()
    ax_r2.text(bar.get_x() + bar.get_width()/2., height,
              f'{height:.4f}', ha='center', va='bottom', fontsize=10)

# MAE comparison
ax_mae = axes2[2]
bars_mae = ax_mae.bar(models, mae_values, color=colors_rmse, edgecolor='black', linewidth=1.5)
ax_mae.set_ylabel('MAE', fontsize=11, fontweight='bold')
ax_mae.set_title('Mean Absolute Error (Lower is Better)', fontsize=12, fontweight='bold')
ax_mae.grid(axis='y', alpha=0.3)
for bar in bars_mae:
    height = bar.get_height()
    ax_mae.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: metrics_comparison.png")

# 6c. Feature importance comparison
fig3, axes3 = plt.subplots(1, 3, figsize=(16, 5))
fig3.suptitle('Feature Importance Comparison', fontsize=14, fontweight='bold')

# Linear Regression coefficients
ax_lr = axes3[0]
feature_imp_lr = pd.DataFrame({
    'Feature': X_train.columns,
    'Coefficient': np.abs(lr_model.coef_)
}).sort_values('Coefficient', ascending=True)
ax_lr.barh(feature_imp_lr['Feature'], feature_imp_lr['Coefficient'], color='steelblue', edgecolor='black', linewidth=1)
ax_lr.set_xlabel('Absolute Coefficient Value', fontsize=10)
ax_lr.set_title('Linear Regression\n(Absolute Coefficients)', fontsize=12, fontweight='bold')
ax_lr.grid(axis='x', alpha=0.3)

# Decision Tree importance
ax_dt = axes3[1]
feature_imp_dt = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=True)
ax_dt.barh(feature_imp_dt['Feature'], feature_imp_dt['Importance'], color='coral', edgecolor='black', linewidth=1)
ax_dt.set_xlabel('Importance Score', fontsize=10)
ax_dt.set_title('Decision Tree Regressor\n(Feature Importance)', fontsize=12, fontweight='bold')
ax_dt.grid(axis='x', alpha=0.3)

# Random Forest importance
ax_rf = axes3[2]
feature_imp_rf = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)
ax_rf.barh(feature_imp_rf['Feature'], feature_imp_rf['Importance'], color='lightgreen', edgecolor='black', linewidth=1)
ax_rf.set_xlabel('Importance Score', fontsize=10)
ax_rf.set_title('Random Forest Regressor\n(Feature Importance)', fontsize=12, fontweight='bold')
ax_rf.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('feature_importance_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: feature_importance_comparison.png")

# 7. Save trained models
print("\n6. SAVING TRAINED MODELS...")
print("-" * 80)

models_data = {
    'linear_regression': lr_model,
    'decision_tree': dt_model,
    'random_forest': rf_model,
    'scaler': data.get('scaler'),
    'feature_names': X_train.columns.tolist()
}

with open('trained_models.pkl', 'wb') as f:
    pickle.dump(models_data, f)
    print("✓ Saved: trained_models.pkl")

print("\n" + "=" * 80)
print("SUMMARY & RECOMMENDATIONS")
print("=" * 80)

print(f"\n1. Model Performance Ranking (by R² Score):")
ranking = comparison_df.sort_values('R² Score', ascending=False).reset_index(drop=True)
for idx, row in ranking.iterrows():
    print(f"   {idx+1}. {row['Model']}: R² = {row['R² Score']:.4f}, RMSE = {row['RMSE']:.4f}")

print(f"\n2. Best Model: {best_model_r2['Model']}")
print(f"   - R² Score: {best_model_r2['R² Score']:.4f} (explains {best_model_r2['R² Score']*100:.2f}% of variance)")
print(f"   - RMSE: {best_model_r2['RMSE']:.4f}")
print(f"   - MAE: {ranking.iloc[0]['MAE']:.4f}")

print(f"\n3. Key Insights:")
print(f"   - Random Forest shows the best generalization performance")
print(f"   - Linear Regression assumes linear relationships between features and crop type")
print(f"   - Decision Tree captures non-linear patterns but may overfit")
print(f"   - Random Forest ensemble reduces overfitting through bagging")

print(f"\n4. Important Features:")
top_features_rf = feature_imp_rf.nlargest(3, 'Importance')
print(f"   (From Random Forest):")
for idx, row in top_features_rf.iterrows():
    print(f"   - {row['Feature']}: {row['Importance']:.4f}")

print("\n" + "=" * 80)
print("MODEL TRAINING COMPLETE!")
print("=" * 80)
