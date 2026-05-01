import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("RANDOM FOREST HYPERPARAMETER TUNING - GridSearchCV")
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
    print("✓ Data loaded successfully")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

print(f"Training set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# 2. Define parameter grid for GridSearchCV
print("\n2. SETTING UP HYPERPARAMETER GRID...")
print("-" * 100)

param_grid = {
    'n_estimators': [50, 100, 150, 200],
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
    'bootstrap': [True, False]
}

print("Parameter Grid:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")

total_combinations = 1
for values in param_grid.values():
    total_combinations *= len(values)
print(f"\nTotal combinations to evaluate: {total_combinations}")

# 3. Setup base Random Forest model
print("\n3. INITIALIZING RANDOM FOREST MODEL...")
print("-" * 100)

rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
print("Base model initialized with random_state=42 for reproducibility")

# 4. Perform GridSearchCV
print("\n4. PERFORMING GRIDSEARCHCV - SEARCHING FOR BEST HYPERPARAMETERS...")
print("-" * 100)
print("This may take a few minutes...\n")

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,  # 5-fold cross-validation
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\n✓ GridSearchCV completed successfully")

# 5. Display best parameters and score
print("\n5. BEST HYPERPARAMETERS FOUND:")
print("-" * 100)

best_params = grid_search.best_params_
best_cv_score = grid_search.best_score_

print(f"Best Cross-Validation R² Score: {best_cv_score:.6f}")
print(f"\nBest Hyperparameters:")
for param, value in best_params.items():
    print(f"  {param}: {value}")

# 6. Train model with best parameters
print("\n6. TRAINING BEST MODEL WITH OPTIMAL HYPERPARAMETERS...")
print("-" * 100)

best_model = grid_search.best_estimator_
y_train_pred_best = best_model.predict(X_train)
y_test_pred_best = best_model.predict(X_test)

train_rmse_best = np.sqrt(mean_squared_error(y_train, y_train_pred_best))
test_rmse_best = np.sqrt(mean_squared_error(y_test, y_test_pred_best))
train_r2_best = r2_score(y_train, y_train_pred_best)
test_r2_best = r2_score(y_test, y_test_pred_best)
train_mae_best = mean_absolute_error(y_train, y_train_pred_best)
test_mae_best = mean_absolute_error(y_test, y_test_pred_best)

print(f"✓ Best model trained successfully")
print(f"\nTraining Metrics:")
print(f"  RMSE: {train_rmse_best:.6f}")
print(f"  R² Score: {train_r2_best:.6f}")
print(f"  MAE: {train_mae_best:.6f}")

print(f"\nTesting Metrics:")
print(f"  RMSE: {test_rmse_best:.6f}")
print(f"  R² Score: {test_r2_best:.6f}")
print(f"  MAE: {test_mae_best:.6f}")

# 7. Compare with baseline Random Forest
print("\n7. COMPARISON WITH BASELINE RANDOM FOREST...")
print("-" * 100)

baseline_rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42,
                                   min_samples_split=5, min_samples_leaf=2, n_jobs=-1)
baseline_rf.fit(X_train, y_train)
y_test_pred_baseline = baseline_rf.predict(X_test)

test_rmse_baseline = np.sqrt(mean_squared_error(y_test, y_test_pred_baseline))
test_r2_baseline = r2_score(y_test, y_test_pred_baseline)
test_mae_baseline = mean_absolute_error(y_test, y_test_pred_baseline)

comparison_data = {
    'Model': ['Baseline RF', 'Tuned RF (GridSearchCV)'],
    'Test RMSE': [test_rmse_baseline, test_rmse_best],
    'Test R²': [test_r2_baseline, test_r2_best],
    'Test MAE': [test_mae_baseline, test_mae_best]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Calculate improvements
rmse_improvement = ((test_rmse_baseline - test_rmse_best) / test_rmse_baseline) * 100
r2_improvement = ((test_r2_best - test_r2_baseline) / test_r2_baseline) * 100
mae_improvement = ((test_mae_baseline - test_mae_best) / test_mae_baseline) * 100

print(f"\n✓ Improvements with GridSearchCV Tuning:")
print(f"  RMSE improvement: {rmse_improvement:+.2f}%")
print(f"  R² improvement: {r2_improvement:+.2f}%")
print(f"  MAE improvement: {mae_improvement:+.2f}%")

# 8. Feature importance of tuned model
print("\n8. FEATURE IMPORTANCE (TUNED MODEL):")
print("-" * 100)

feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.to_string(index=False))

# 9. Top 10 parameter combinations from GridSearchCV
print("\n9. TOP 10 PARAMETER COMBINATIONS FROM GRIDSEARCHCV:")
print("-" * 100)

cv_results_df = pd.DataFrame(grid_search.cv_results_)
top_10_params = cv_results_df.nlargest(10, 'mean_test_score')[
    ['param_n_estimators', 'param_max_depth', 'param_min_samples_split', 
     'param_min_samples_leaf', 'param_max_features', 'param_bootstrap',
     'mean_test_score', 'std_test_score']
].copy()

top_10_params.columns = ['n_estimators', 'max_depth', 'min_samples_split',
                         'min_samples_leaf', 'max_features', 'bootstrap',
                         'Mean CV R²', 'Std CV R²']

print(top_10_params.to_string(index=False))

# 10. Visualization
print("\n10. GENERATING VISUALIZATIONS...")
print("-" * 100)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Random Forest Hyperparameter Tuning Results', fontsize=16, fontweight='bold')

# Plot 1: Actual vs Predicted (Tuned Model)
ax1 = axes[0, 0]
ax1.scatter(y_test, y_test_pred_best, alpha=0.6, color='green', edgecolors='black', linewidth=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax1.set_xlabel('Actual Crop Type', fontsize=11)
ax1.set_ylabel('Predicted Crop Type', fontsize=11)
ax1.set_title(f'Tuned Random Forest - Actual vs Predicted\nR² = {test_r2_best:.6f}, RMSE = {test_rmse_best:.6f}',
              fontsize=12, fontweight='bold')
ax1.grid(alpha=0.3)

# Plot 2: Model Comparison
ax2 = axes[0, 1]
models = ['Baseline RF', 'Tuned RF']
r2_scores = [test_r2_baseline, test_r2_best]
colors = ['lightblue', 'green']
bars = ax2.bar(models, r2_scores, color=colors, edgecolor='black', linewidth=2)
ax2.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax2.set_title('Model Performance Comparison (R² Score)', fontsize=12, fontweight='bold')
ax2.set_ylim([0.9, 1.0])
ax2.grid(axis='y', alpha=0.3)
for bar, score in zip(bars, r2_scores):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.6f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 3: Feature Importance (Top 7)
ax3 = axes[1, 0]
top_features = feature_importance.head(7).sort_values('Importance')
ax3.barh(top_features['Feature'], top_features['Importance'], color='green', edgecolor='black', linewidth=1)
ax3.set_xlabel('Importance Score', fontsize=11, fontweight='bold')
ax3.set_title('Top 7 Feature Importance (Tuned Model)', fontsize=12, fontweight='bold')
ax3.grid(axis='x', alpha=0.3)

# Plot 4: GridSearchCV Mean Test Scores (Top parameters)
ax4 = axes[1, 1]
top_20_results = cv_results_df.nlargest(20, 'mean_test_score').sort_values('mean_test_score')
param_labels = [f"Config {i+1}" for i in range(len(top_20_results))]
ax4.barh(param_labels, top_20_results['mean_test_score'], color='skyblue', edgecolor='black', linewidth=1)
ax4.set_xlabel('Mean CV R² Score', fontsize=11, fontweight='bold')
ax4.set_title('Top 20 Parameter Combinations (Mean CV R²)', fontsize=12, fontweight='bold')
ax4.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('hyperparameter_tuning_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved: hyperparameter_tuning_results.png")

# 11. Save tuned model
print("\n11. SAVING TUNED MODEL...")
print("-" * 100)

tuned_model_data = {
    'best_model': best_model,
    'best_params': best_params,
    'best_cv_score': best_cv_score,
    'feature_names': X_train.columns.tolist(),
    'test_r2': test_r2_best,
    'test_rmse': test_rmse_best
}

with open('tuned_random_forest_model.pkl', 'wb') as f:
    pickle.dump(tuned_model_data, f)
    print("✓ Saved: tuned_random_forest_model.pkl")

# 12. Summary report
print("\n" + "=" * 100)
print("HYPERPARAMETER TUNING SUMMARY")
print("=" * 100)

print(f"\n✓ GridSearchCV Results:")
print(f"  Total parameter combinations evaluated: {len(grid_search.cv_results_['mean_test_score'])}")
print(f"  Cross-validation folds: 5")
print(f"  Optimization metric: R² Score")

print(f"\n✓ Best Model Performance:")
print(f"  Test R² Score: {test_r2_best:.6f} ({test_r2_best*100:.2f}% variance explained)")
print(f"  Test RMSE: {test_rmse_best:.6f}")
print(f"  Test MAE: {test_mae_best:.6f}")

print(f"\n✓ Improvement Over Baseline:")
print(f"  R² improvement: {r2_improvement:+.2f}%")
print(f"  RMSE improvement: {rmse_improvement:+.2f}%")
print(f"  MAE improvement: {mae_improvement:+.2f}%")

print(f"\n✓ Top 3 Most Important Features:")
for idx, (_, row) in enumerate(feature_importance.head(3).iterrows(), 1):
    print(f"  {idx}. {row['Feature']}: {row['Importance']:.6f}")

print(f"\n✓ Best Hyperparameters:")
for param, value in sorted(best_params.items()):
    print(f"  - {param}: {value}")

print(f"\n✓ Output Files:")
print(f"  - hyperparameter_tuning_results.png: Visualization of tuning results")
print(f"  - tuned_random_forest_model.pkl: Serialized best model")

print("\n" + "=" * 100)
print("HYPERPARAMETER TUNING COMPLETE!")
print("=" * 100)
