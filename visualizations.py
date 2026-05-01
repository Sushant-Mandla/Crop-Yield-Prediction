import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
df = pd.read_csv('Crop_recommendation.csv')

print("=" * 80)
print("CROP YIELD DATASET VISUALIZATION")
print("=" * 80)

# Encode the categorical label column for correlation analysis
df_for_corr = df.copy()
le = LabelEncoder()
df_for_corr['label'] = le.fit_transform(df_for_corr['label'])

# Set the style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 12)

# Create a figure with multiple subplots
fig = plt.figure(figsize=(20, 16))

# 1. Correlation Heatmap
print("\n1. GENERATING CORRELATION HEATMAP...")
print("-" * 80)
ax1 = plt.subplot(3, 3, 1)
correlation_matrix = df_for_corr.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax1, fmt='.2f')
ax1.set_title('Correlation Heatmap of All Features', fontsize=12, fontweight='bold')
print("✓ Correlation heatmap created")

# 2. Distribution plot for Rainfall
print("2. GENERATING HISTOGRAMS FOR NUMERICAL FEATURES...")
print("-" * 80)
ax2 = plt.subplot(3, 3, 2)
plt.hist(df['rainfall'], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
plt.xlabel('Rainfall (mm)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Distribution of Rainfall', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ Rainfall distribution histogram created")

# 3. Distribution plot for Temperature
ax3 = plt.subplot(3, 3, 3)
plt.hist(df['temperature'], bins=30, color='coral', edgecolor='black', alpha=0.7)
plt.xlabel('Temperature (°C)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Distribution of Temperature', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ Temperature distribution histogram created")

# 4. Distribution plot for Humidity
ax4 = plt.subplot(3, 3, 4)
plt.hist(df['humidity'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
plt.xlabel('Humidity (%)', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Distribution of Humidity', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ Humidity distribution histogram created")

# 5. Distribution plot for pH
ax5 = plt.subplot(3, 3, 5)
plt.hist(df['ph'], bins=30, color='mediumpurple', edgecolor='black', alpha=0.7)
plt.xlabel('pH Level', fontsize=10)
plt.ylabel('Frequency', fontsize=10)
plt.title('Distribution of pH', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ pH distribution histogram created")

# 6. Scatter plot: Rainfall vs Crop Label (as proxy for yield)
ax6 = plt.subplot(3, 3, 6)
crop_numeric = le.transform(df['label'])
scatter1 = plt.scatter(df['rainfall'], crop_numeric, alpha=0.5, c=crop_numeric, 
                       cmap='tab20', s=50, edgecolors='black', linewidth=0.5)
plt.xlabel('Rainfall (mm)', fontsize=10)
plt.ylabel('Crop Type (Encoded)', fontsize=10)
plt.title('Rainfall vs Crop Type', fontsize=12, fontweight='bold')
plt.colorbar(scatter1, label='Crop Type')
plt.grid(alpha=0.3)
print("✓ Rainfall vs Crop scatter plot created")

# 7. Scatter plot: Temperature vs Crop Label (as proxy for yield)
ax7 = plt.subplot(3, 3, 7)
scatter2 = plt.scatter(df['temperature'], crop_numeric, alpha=0.5, c=crop_numeric, 
                       cmap='tab20', s=50, edgecolors='black', linewidth=0.5)
plt.xlabel('Temperature (°C)', fontsize=10)
plt.ylabel('Crop Type (Encoded)', fontsize=10)
plt.title('Temperature vs Crop Type', fontsize=12, fontweight='bold')
plt.colorbar(scatter2, label='Crop Type')
plt.grid(alpha=0.3)
print("✓ Temperature vs Crop scatter plot created")

# 8. Boxplot for Nitrogen (N)
ax8 = plt.subplot(3, 3, 8)
plt.boxplot(df['N'], vert=True, patch_artist=True,
            boxprops=dict(facecolor='lightblue', alpha=0.7),
            medianprops=dict(color='red', linewidth=2),
            whiskerprops=dict(color='black'),
            capprops=dict(color='black'))
plt.ylabel('Nitrogen (N)', fontsize=10)
plt.title('Boxplot: Nitrogen Distribution\n(Outlier Detection)', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ Nitrogen boxplot created")

# 9. Boxplot for Phosphorus (P), Potassium (K), and comparison
ax9 = plt.subplot(3, 3, 9)
nutrient_data = [df['N'], df['P'], df['K']]
bp = plt.boxplot(nutrient_data, labels=['N', 'P', 'K'], patch_artist=True)
for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen', 'lightyellow']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
for median in bp['medians']:
    median.set(color='red', linewidth=2)
plt.ylabel('Nutrient Level (mg/kg)', fontsize=10)
plt.title('Boxplot: Nutrient Distribution\n(N, P, K Comparison)', fontsize=12, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
print("✓ Nutrient comparison boxplot created")

plt.tight_layout()
plt.savefig('crop_yield_visualizations.png', dpi=300, bbox_inches='tight')
print("\n✓ All visualizations saved as: crop_yield_visualizations.png")
plt.close(fig)

# Additional detailed analysis
print("\n" + "=" * 80)
print("DETAILED STATISTICAL ANALYSIS")
print("=" * 80)

# Correlation analysis
print("\n1. CORRELATION ANALYSIS:")
print("-" * 80)
print("Top 10 Strongest Correlations (excluding self-correlation):")
corr_unstacked = correlation_matrix.unstack()
corr_unstacked = corr_unstacked[corr_unstacked != 1.0].sort_values(ascending=False)
print(corr_unstacked.head(10))

# Outlier detection for nutrients
print("\n2. OUTLIER DETECTION IN SOIL NUTRIENTS:")
print("-" * 80)

for nutrient in ['N', 'P', 'K']:
    Q1 = df[nutrient].quantile(0.25)
    Q3 = df[nutrient].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[nutrient] < lower_bound) | (df[nutrient] > upper_bound)]
    outlier_count = len(outliers)
    outlier_percentage = (outlier_count / len(df)) * 100
    
    print(f"\n{nutrient} (Nitrogen {'(N)' if nutrient == 'N' else '(P)' if nutrient == 'P' else '(K)'}):")
    print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
    print(f"  Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")
    print(f"  Outliers: {outlier_count} ({outlier_percentage:.2f}%)")

# Distribution statistics
print("\n3. DISTRIBUTION STATISTICS:")
print("-" * 80)
print("\nRainfall Statistics:")
print(f"  Mean: {df['rainfall'].mean():.2f} mm")
print(f"  Median: {df['rainfall'].median():.2f} mm")
print(f"  Std Dev: {df['rainfall'].std():.2f} mm")
print(f"  Range: {df['rainfall'].min():.2f} - {df['rainfall'].max():.2f} mm")

print("\nTemperature Statistics:")
print(f"  Mean: {df['temperature'].mean():.2f} °C")
print(f"  Median: {df['temperature'].median():.2f} °C")
print(f"  Std Dev: {df['temperature'].std():.2f} °C")
print(f"  Range: {df['temperature'].min():.2f} - {df['temperature'].max():.2f} °C")

print("\nHumidity Statistics:")
print(f"  Mean: {df['humidity'].mean():.2f} %")
print(f"  Median: {df['humidity'].median():.2f} %")
print(f"  Std Dev: {df['humidity'].std():.2f} %")
print(f"  Range: {df['humidity'].min():.2f} - {df['humidity'].max():.2f} %")

print("\nPH Statistics:")
print(f"  Mean: {df['ph'].mean():.2f}")
print(f"  Median: {df['ph'].median():.2f}")
print(f"  Std Dev: {df['ph'].std():.2f}")
print(f"  Range: {df['ph'].min():.2f} - {df['ph'].max():.2f}")

# Crop distribution
print("\n4. CROP TYPE DISTRIBUTION:")
print("-" * 80)
crop_counts = df['label'].value_counts().sort_values(ascending=False)
print(crop_counts)
print(f"\nTotal unique crops: {df['label'].nunique()}")

print("\n" + "=" * 80)
print("VISUALIZATION COMPLETE!")
print("=" * 80)
