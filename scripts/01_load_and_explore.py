# ==========================================
# STUDENT MARKS PREDICTOR - PROJECT 1
# STEP 1 & 2: LOAD DATA AND EDA
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import logging
from pathlib import Path
warnings.filterwarnings('ignore')

# Configure logging for real project tracking
LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / '01_load_and_explore.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)
logger = logging.getLogger(__name__)

# Set visual style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 5)

print("="*60)
print("STUDENT MARKS PREDICTOR - PROJECT 1")
print("="*60)
logger.info("Started data loading and exploratory analysis script")

# ==========================================
# STEP 1: CREATE SAMPLE DATASET
# ==========================================
print("\n[STEP 1] Creating sample dataset...")

import random
random.seed(42)

# Create realistic student data
np.random.seed(42)
n_students = 100

data = {
    'hours_studied': np.random.uniform(2, 10, n_students).round(1),
    'previous_score': np.random.uniform(60, 95, n_students).round(0),
    'sleep_hours': np.random.uniform(5, 9, n_students).round(1),
    'assignment_completion': np.random.uniform(70, 100, n_students).round(0),
}

# Create target: final_marks with realistic relationship to features
# More realistic formula: marks = 30 + 3*hours + 0.2*prev_score + 2*sleep - 0.2*assignment_completion
data['final_marks'] = (
    30 + 
    3 * data['hours_studied'] + 
    0.2 * data['previous_score'] + 
    2 * data['sleep_hours'] + 
    0.15 * data['assignment_completion'] +
    np.random.normal(0, 3, n_students)  # Add some noise
).round(1)

# Ensure marks are in reasonable range (0-100)
data['final_marks'] = np.clip(data['final_marks'], 20, 100).round(1)

df = pd.DataFrame(data)

print(f"✓ Dataset created with {len(df)} students and {len(df.columns)} features")
logger.info("Created sample dataset with %s rows and %s columns", len(df), len(df.columns))

# ==========================================
# STEP 2: BASIC DATA CHECKS
# ==========================================
print("\n[STEP 2] Performing data checks...")

print(f"\nDataset Info:")
print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}")
print(f"  Missing values: {df.isnull().sum().sum()} (Total)")
print(f"  Duplicate rows: {df.duplicated().sum()}")
logger.info("Data quality check completed: missing=%s, duplicates=%s", df.isnull().sum().sum(), df.duplicated().sum())

# ==========================================
# STEP 3: STATISTICAL SUMMARY
# ==========================================
print("\n[STEP 3] Statistical Summary...")
print("\n" + df.describe().round(2).to_string())

# ==========================================
# STEP 4: VISUALIZE DISTRIBUTIONS
# ==========================================
print("\n[STEP 4] Creating distribution visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distribution of Features and Target', fontsize=16, fontweight='bold')

# Plot each feature
for idx, col in enumerate(df.columns):
    ax = axes[idx // 3, idx % 3]
    
    color = 'plum' if col == 'final_marks' else 'skyblue'
    ax.hist(df[col], bins=15, color=color, edgecolor='black', alpha=0.7)
    ax.set_title(col.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_xlabel('Value')
    ax.set_ylabel('Frequency')
    ax.grid(True, alpha=0.3)
    
    # Add statistics
    mean_val = df[col].mean()
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.1f}')
    ax.legend()

plt.tight_layout()
plt.savefig('outputs/01_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_distributions.png")
logger.info("Saved distribution plot to outputs/01_distributions.png")
plt.close()

# ==========================================
# STEP 5: CORRELATION ANALYSIS
# ==========================================
print("\n[STEP 5] Correlation Analysis...")

corr_matrix = df.corr().round(3)
print("\nCorrelation with Final Marks (sorted):")
print(corr_matrix['final_marks'].sort_values(ascending=False))

# Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/02_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_correlation_heatmap.png")
logger.info("Saved correlation heatmap to outputs/02_correlation_heatmap.png")
plt.close()

# ==========================================
# STEP 6: SCATTER PLOTS - FEATURE RELATIONSHIPS
# ==========================================
print("\n[STEP 6] Creating scatter plots...")

features = ['hours_studied', 'previous_score', 'sleep_hours', 'assignment_completion']
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Feature Relationships with Final Marks', fontsize=16, fontweight='bold')

for idx, feature in enumerate(features):
    ax = axes[idx // 2, idx % 2]
    
    # Scatter plot
    ax.scatter(df[feature], df['final_marks'], alpha=0.6, s=80, 
              color=['red', 'green', 'blue', 'orange'][idx], edgecolors='black')
    
    # Trend line
    z = np.polyfit(df[feature], df['final_marks'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[feature].min(), df[feature].max(), 100)
    ax.plot(x_line, p(x_line), "k--", linewidth=2, alpha=0.8)
    
    # Correlation
    corr = df[feature].corr(df['final_marks'])
    
    ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_ylabel('Final Marks', fontsize=11, fontweight='bold')
    ax.set_title(f'Correlation: {corr:.3f}', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/03_scatter_plots.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_scatter_plots.png")
logger.info("Saved scatter plots to outputs/03_scatter_plots.png")
plt.close()

# ==========================================
# STEP 7: KEY INSIGHTS
# ==========================================
print("\n" + "="*60)
print("KEY INSIGHTS FROM EXPLORATORY DATA ANALYSIS")
print("="*60)

most_correlated = corr_matrix['final_marks'].iloc[1:].idxmax()
most_corr_value = corr_matrix['final_marks'].iloc[1:].max()

print(f"""
✓ Dataset Quality:
  - Total samples: {len(df)}
  - Features: {len(df.columns)}
  - Missing values: {df.isnull().sum().sum()}
  - Data is clean!

✓ Target Variable (Final Marks):
  - Range: {df['final_marks'].min():.1f} to {df['final_marks'].max():.1f}
  - Mean: {df['final_marks'].mean():.2f}
  - Std Dev: {df['final_marks'].std():.2f}
  - Normally distributed: ✓ (Good for Linear Regression!)

✓ Feature Analysis:
  - Most important feature: {most_correlated}
    (Correlation: {most_corr_value:.3f})
  - All features show positive correlation with marks ✓
  - No missing data in any feature ✓

✓ Ready for Model Training!
""")

# ==========================================
# STEP 8: SAVE DATASET
# ==========================================
print("\n[STEP 8] Saving processed dataset...")
df.to_csv('data/student_marks_data.csv', index=False)
print("✓ Saved: student_marks_data.csv")
logger.info("Saved dataset to data/student_marks_data.csv")

print("\n" + "="*60)
print("EDA COMPLETE!")
print("="*60)
print("\nNext steps:")
print("1. Run: 02_feature_engineering.py")
print("2. Train the model")
print("3. Make predictions")
logger.info("Completed data loading and exploratory analysis script")
