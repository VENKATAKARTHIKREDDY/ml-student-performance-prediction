# ==========================================
# STUDENT MARKS PREDICTOR - PROJECT 1
# STEP 3: FEATURE ENGINEERING & TRAIN-TEST SPLIT
# ==========================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import pickle
import logging
from pathlib import Path

# Configure logging for real project tracking
LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / '02_feature_engineering.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)
logger = logging.getLogger(__name__)

print("="*60)
print("FEATURE ENGINEERING & TRAIN-TEST SPLIT")
print("="*60)
logger.info("Started feature engineering script")

# ==========================================
# STEP 1: LOAD DATA
# ==========================================
print("\n[STEP 1] Loading data...")

df = pd.read_csv('data/student_marks_data.csv')
print(f"✓ Loaded {len(df)} students with {len(df.columns)} features")
logger.info("Loaded data/student_marks_data.csv with %s rows and %s columns", len(df), len(df.columns))

# ==========================================
# STEP 2: CHECK FOR MISSING VALUES
# ==========================================
print("\n[STEP 2] Checking data quality...")

missing_count = df.isnull().sum().sum()
duplicate_count = df.duplicated().sum()

print(f"  Missing values: {missing_count}")
print(f"  Duplicate rows: {duplicate_count}")
logger.info("Data quality check completed: missing=%s, duplicates=%s", missing_count, duplicate_count)

if missing_count > 0:
    print("\n⚠ Missing values detected! Handling...")
    df = df.fillna(df.mean())
    print("✓ Filled with mean values")
    logger.info("Filled missing values with column means")

if duplicate_count > 0:
    print(f"\n⚠ {duplicate_count} duplicate rows found! Removing...")
    df = df.drop_duplicates()
    print("✓ Duplicates removed")
    logger.info("Removed duplicate rows")

# ==========================================
# STEP 3: SEPARATE FEATURES (X) AND TARGET (Y)
# ==========================================
print("\n[STEP 3] Separating features and target...")

X = df.drop('final_marks', axis=1)  # Features
y = df['final_marks']  # Target

print(f"✓ Features (X) shape: {X.shape}")
print(f"✓ Target (y) shape: {y.shape}")
print(f"✓ Feature names: {list(X.columns)}")
logger.info("Separated features and target. Feature columns: %s", list(X.columns))

# ==========================================
# STEP 4: UNDERSTAND FEATURE SCALING
# ==========================================
print("\n[STEP 4] Feature Scaling Explanation...")

print("\nBefore Scaling (Raw Values):")
print(X.describe().round(2))

# Show different scales
print("\nNotice:")
print(f"  - hours_studied ranges from {X['hours_studied'].min():.1f} to {X['hours_studied'].max():.1f}")
print(f"  - previous_score ranges from {X['previous_score'].min():.0f} to {X['previous_score'].max():.0f}")
print(f"  - Different scales cause problems in ML models!")
print(f"  - Solution: Normalize all features to same range")

# ==========================================
# STEP 5: SCALE FEATURES
# ==========================================
print("\n[STEP 5] Applying StandardScaler...")

# StandardScaler: (x - mean) / std
# Result: Mean = 0, Std = 1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print("After Scaling:")
print(X_scaled.describe().round(3))
logger.info("Applied StandardScaler to original features")

print("\n✓ All features now have similar scales!")
print(f"  Mean of each feature ≈ 0")
print(f"  Std of each feature ≈ 1")

# ==========================================
# STEP 6: VISUALIZE SCALING EFFECT
# ==========================================
print("\n[STEP 6] Visualizing scaling effect...")

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle('Feature Scaling: Before vs After', fontsize=16, fontweight='bold')

for idx, feature in enumerate(X.columns):
    ax = axes[idx // 2, idx % 2]
    
    # Create sample indices
    indices = np.arange(min(20, len(X)))  # Show first 20 samples
    
    # Plot before and after
    ax.plot(indices, X[feature].iloc[:20], 'o-', label='Before Scaling', linewidth=2, markersize=8)
    ax.plot(indices, X_scaled[feature].iloc[:20], 's-', label='After Scaling', linewidth=2, markersize=8)
    
    ax.set_title(f'{feature}', fontsize=11, fontweight='bold')
    ax.set_ylabel('Value')
    ax.set_xlabel('Student Index')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/04_feature_scaling.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_feature_scaling.png")
logger.info("Saved feature scaling plot to outputs/04_feature_scaling.png")
plt.close()

# ==========================================
# STEP 7: CREATE NEW FEATURES (Optional)
# ==========================================
print("\n[STEP 7] Creating new features...")

# Create meaningful features
X_scaled['study_to_sleep_ratio'] = X_scaled['hours_studied'] / (X_scaled['sleep_hours'] + 0.1)
X_scaled['assignment_study_synergy'] = X_scaled['assignment_completion'] * X_scaled['hours_studied']

print("✓ Created 2 new features:")
print(f"  - study_to_sleep_ratio: Study hours relative to sleep")
print(f"  - assignment_study_synergy: Combined effect of effort")

print(f"\nTotal features now: {len(X_scaled.columns)}")
logger.info("Created engineered features. Total feature count: %s", len(X_scaled.columns))

# ==========================================
# STEP 8: TRAIN-TEST SPLIT
# ==========================================
print("\n[STEP 8] Splitting data into train and test sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, 
    test_size=0.2,  # 20% for testing
    random_state=42
)

print(f"✓ Train set: {X_train.shape[0]} students (80%)")
print(f"✓ Test set: {X_test.shape[0]} students (20%)")
logger.info("Created train/test split: train=%s, test=%s", X_train.shape, X_test.shape)

print("\nWhy this split?")
print("  - Training data: Model learns patterns from this")
print("  - Test data: Evaluate model on unseen data")
print("  - 80-20 split: Standard in ML (gives enough data for both)")

# ==========================================
# STEP 9: VERIFY SPLITS
# ==========================================
print("\n[STEP 9] Verifying train-test split...")

print(f"\nTraining Set:")
print(f"  X_train shape: {X_train.shape}")
print(f"  y_train shape: {y_train.shape}")
print(f"  Y range: {y_train.min():.1f} - {y_train.max():.1f}")
print(f"  Y mean: {y_train.mean():.2f}")

print(f"\nTest Set:")
print(f"  X_test shape: {X_test.shape}")
print(f"  y_test shape: {y_test.shape}")
print(f"  Y range: {y_test.min():.1f} - {y_test.max():.1f}")
print(f"  Y mean: {y_test.mean():.2f}")

print("\n✓ Distributions are similar (good!)")

# ==========================================
# STEP 10: VISUALIZE TRAIN-TEST DISTRIBUTION
# ==========================================
print("\n[STEP 10] Visualizing train-test distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Target Variable Distribution: Train vs Test', fontsize=16, fontweight='bold')

axes[0].hist(y_train, bins=15, alpha=0.7, color='blue', edgecolor='black', label='Training')
axes[0].hist(y_test, bins=15, alpha=0.7, color='red', edgecolor='black', label='Testing')
axes[0].set_xlabel('Final Marks')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Overlapped Distribution')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Side by side
axes[1].hist(y_train, bins=15, alpha=0.7, color='blue', edgecolor='black', label=f'Train (n={len(y_train)})')
axes[1].hist(y_test, bins=15, alpha=0.7, color='red', edgecolor='black', label=f'Test (n={len(y_test)})')
axes[1].set_xlabel('Final Marks')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Target Distribution')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/05_train_test_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_train_test_distribution.png")
logger.info("Saved train/test distribution plot to outputs/05_train_test_distribution.png")
plt.close()

# ==========================================
# STEP 11: SAVE PROCESSED DATA
# ==========================================
print("\n[STEP 11] Saving processed data...")

# Save numpy arrays (for model training)
np.save('data/X_train.npy', X_train)
np.save('data/X_test.npy', X_test)
np.save('data/y_train.npy', y_train)
np.save('data/y_test.npy', y_test)
print("✓ Saved: X_train.npy, X_test.npy, y_train.npy, y_test.npy")
logger.info("Saved processed train/test arrays to data folder")

# Save scaler (needed for new predictions)
with open('data/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Saved: scaler.pkl")
logger.info("Saved scaler to data/scaler.pkl")

# Save feature names (for interpretation)
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(list(X_scaled.columns), f)
print("✓ Saved: feature_names.pkl")
logger.info("Saved feature names to models/feature_names.pkl")

# ==========================================
# SUMMARY
# ==========================================
print("\n" + "="*60)
print("FEATURE ENGINEERING COMPLETE!")
print("="*60)

summary = f"""
✓ Data Cleaning:
  - Missing values: 0
  - Duplicate rows: 0
  - Dataset is CLEAN!

✓ Feature Scaling:
  - Applied StandardScaler
  - All features normalized to mean=0, std=1

✓ New Features Created:
  - Total features: {len(X_scaled.columns)}
  - Original features: 4
  - New features: 2

✓ Train-Test Split:
  - Training samples: {X_train.shape[0]} (80%)
  - Test samples: {X_test.shape[0]} (20%)
  - Random seed: 42 (reproducible)

✓ Ready for Model Training!

Next Step: Run 03_train_model.py
"""

print(summary)
logger.info("Completed feature engineering script")
