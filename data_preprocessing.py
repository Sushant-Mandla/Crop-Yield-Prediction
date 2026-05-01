import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('Crop_recommendation.csv')

print("=" * 80)
print("DATA PREPROCESSING PIPELINE")
print("=" * 80)

# Step 1: Load and display original dataset info
print("\n1. ORIGINAL DATASET:")
print("-" * 80)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")

# Step 2: Handle missing values
print("\n2. HANDLING MISSING VALUES:")
print("-" * 80)
missing_before = df.isnull().sum().sum()
print(f"Total missing values before: {missing_before}")

# Separate numerical and categorical columns
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"Numerical columns: {numerical_cols}")
print(f"Categorical columns: {categorical_cols}")

# Fill missing numerical values with mean
for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        mean_val = df[col].mean()
        df[col].fillna(mean_val, inplace=True)
        print(f"  → Filled {col} with mean: {mean_val:.4f}")

# Fill missing categorical values with mode
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"  → Filled {col} with mode: {mode_val}")

missing_after = df.isnull().sum().sum()
print(f"Total missing values after: {missing_after}")

# Step 3: Convert categorical columns to numerical
print("\n3. CONVERTING CATEGORICAL TO NUMERICAL:")
print("-" * 80)

# Option 1: Label Encoding for the target variable (crop type)
label_encoders = {}
df_encoded = df.copy()

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"  → Label encoded '{col}':")
    for i, class_name in enumerate(le.classes_):
        print(f"    {class_name}: {i}")

# Step 4: Prepare features and target variable
print("\n4. PREPARING FEATURES AND TARGET:")
print("-" * 80)

# Assuming 'label' is the target variable (crop type)
# and all other columns are features
X = df_encoded.drop('label', axis=1)
y = df_encoded['label']

print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print(f"Feature columns: {X.columns.tolist()}")
print(f"Target variable: label (crop type)")

# Step 5: Normalize numerical features
print("\n5. NORMALIZING NUMERICAL FEATURES:")
print("-" * 80)

# Create StandardScaler object
scaler = StandardScaler()

# Get all numerical column names from X
feature_cols = X.columns.tolist()

# Fit and transform the features
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

print(f"Scaling applied to all {len(feature_cols)} features")
print(f"\nFeature statistics AFTER scaling:")
print(f"Mean:\n{X_scaled.mean()}")
print(f"\nStandard Deviation:\n{X_scaled.std()}")

# Step 6: Train-Test Split (80-20)
print("\n6. TRAIN-TEST SPLIT (80-20):")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, 
    y, 
    test_size=0.2, 
    random_state=42,
    stratify=y  # Stratify to maintain class distribution
)

print(f"Training set size: {X_train.shape[0]} ({X_train.shape[0]/len(X_scaled)*100:.1f}%)")
print(f"Testing set size: {X_test.shape[0]} ({X_test.shape[0]/len(X_scaled)*100:.1f}%)")
print(f"Number of features: {X_train.shape[1]}")

# Display class distribution
print(f"\nClass distribution in training set:")
print(y_train.value_counts().sort_index())
print(f"\nClass distribution in testing set:")
print(y_test.value_counts().sort_index())

# Step 7: Display sample data
print("\n7. SAMPLE DATA AFTER PREPROCESSING:")
print("-" * 80)
print("Training set (first 5 rows):")
print(X_train.head())
print(f"\nCorresponding target values:")
print(y_train.head().values)

# Step 8: Summary statistics
print("\n8. PREPROCESSING SUMMARY:")
print("-" * 80)
print(f"✓ Missing values handled (mean for numerical, mode for categorical)")
print(f"✓ Categorical variables converted to numerical using label encoding")
print(f"✓ Features normalized using StandardScaler")
print(f"✓ Data split: 80% training ({X_train.shape[0]} samples), 20% testing ({X_test.shape[0]} samples)")
print(f"✓ Pipeline ready for model training!")

# Save the preprocessed data for later use
print("\n9. SAVING PREPROCESSED DATA:")
print("-" * 80)

# Save as pickle for easy loading
import pickle

preprocessing_data = {
    'X_train': X_train,
    'X_test': X_test,
    'y_train': y_train,
    'y_test': y_test,
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_names': feature_cols
}

with open('preprocessed_data.pkl', 'wb') as f:
    pickle.dump(preprocessing_data, f)
    print("✓ Saved: preprocessed_data.pkl")

# Also save as CSV for inspection
X_train.to_csv('X_train.csv', index=False)
X_test.to_csv('X_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False, header=['label'])
y_test.to_csv('y_test.csv', index=False, header=['label'])
print("✓ Saved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")

print("\n" + "=" * 80)
print("PREPROCESSING COMPLETE!")
print("=" * 80)
