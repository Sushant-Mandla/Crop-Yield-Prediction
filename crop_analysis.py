import pandas as pd
import numpy as np

# Load the crop yield dataset from CSV file
df = pd.read_csv('Crop_recommendation.csv')

print("=" * 80)
print("CROP YIELD DATASET ANALYSIS")
print("=" * 80)

# Display first 5 rows
print("\n1. FIRST 5 ROWS OF THE DATASET:")
print("-" * 80)
print(df.head())

# Display dataset information
print("\n2. DATASET INFORMATION:")
print("-" * 80)
print(df.info())

# Display summary statistics
print("\n3. SUMMARY STATISTICS:")
print("-" * 80)
print(df.describe())

# Check for missing values
print("\n4. MISSING VALUES ANALYSIS:")
print("-" * 80)
missing_values = df.isnull().sum()
missing_percentage = (df.isnull().sum() / len(df)) * 100

missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': missing_values.values,
    'Missing_Percentage': missing_percentage.values
})

print(missing_data.to_string(index=False))

# Summary of missing values
print("\n5. MISSING VALUES SUMMARY:")
print("-" * 80)
total_missing = df.isnull().sum().sum()
total_cells = df.shape[0] * df.shape[1]
print(f"Total missing cells: {total_missing} out of {total_cells}")
print(f"Overall missing percentage: {(total_missing / total_cells) * 100:.2f}%")

if total_missing == 0:
    print("✓ No missing values found in the dataset!")
else:
    columns_with_missing = missing_data[missing_data['Missing_Count'] > 0]['Column'].tolist()
    print(f"✗ Columns with missing values: {', '.join(columns_with_missing)}")
