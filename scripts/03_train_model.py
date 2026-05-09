# ==========================================
# STUDENT MARKS PREDICTOR - PROJECT 1
# STEP 4 & 5: TRAIN MODEL & EVALUATE
# ==========================================

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import pickle
import logging
from pathlib import Path

# Configure logging for real project tracking
LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / '03_train_model.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)
logger = logging.getLogger(__name__)

print("="*60)
print("MODEL TRAINING & EVALUATION")
print("="*60)
logger.info("Started model training script")

# ==========================================
# STEP 1: LOAD PROCESSED DATA
# ==========================================
print("\n[STEP 1] Loading processed data...")

X_train = np.load('data/X_train.npy')
X_test = np.load('data/X_test.npy')
y_train = np.load('data/y_train.npy')
y_test = np.load('data/y_test.npy')

with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print(f"✓ Data loaded!")
print(f"  Training set: {X_train.shape[0]} samples × {X_train.shape[1]} features")
print(f"  Test set: {X_test.shape[0]} samples × {X_test.shape[1]} features")
print(f"  Features: {feature_names}")
logger.info("Loaded processed data: X_train=%s, X_test=%s, features=%s", X_train.shape, X_test.shape, feature_names)

# ==========================================
# STEP 2: CREATE AND TRAIN MODEL
# ==========================================
print("\n[STEP 2] Creating and training Linear Regression model...")

model = LinearRegression()
model.fit(X_train, y_train)

print("✓ Model trained successfully!")
print(f"  Intercept: {model.intercept_:.4f}")
print(f"  Number of features: {len(model.coef_)}")
logger.info("Trained LinearRegression model with %s features", len(model.coef_))

# ==========================================
# STEP 3: EXAMINE LEARNED COEFFICIENTS
# ==========================================
print("\n[STEP 3] Analyzing learned coefficients...")

coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_,
    'Abs_Coefficient': np.abs(model.coef_)
}).sort_values('Abs_Coefficient', ascending=False)

print("\nFeature Importance (by coefficient magnitude):")
print(coef_df[['Feature', 'Coefficient']].to_string(index=False))

# Visualize coefficients
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['green' if x > 0 else 'red' for x in coef_df['Coefficient']]
ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='black', alpha=0.7)
ax.set_xlabel('Coefficient Value', fontsize=12, fontweight='bold')
ax.set_title('Feature Importance in Model', fontsize=14, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('outputs/06_feature_coefficients.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 06_feature_coefficients.png")
logger.info("Saved feature coefficients plot to outputs/06_feature_coefficients.png")
plt.close()

# ==========================================
# STEP 4: MAKE PREDICTIONS
# ==========================================
print("\n[STEP 4] Making predictions...")

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

print("✓ Predictions made!")
print(f"  Training predictions shape: {y_train_pred.shape}")
print(f"  Test predictions shape: {y_test_pred.shape}")

# Show sample predictions
print("\nSample Predictions (First 5 test samples):")
sample_df = pd.DataFrame({
    'Actual': y_test[:5],
    'Predicted': y_test_pred[:5],
    'Error': np.abs(y_test[:5] - y_test_pred[:5]),
    'Error %': (np.abs(y_test[:5] - y_test_pred[:5]) / y_test[:5] * 100)
})
print(sample_df.round(2).to_string())

# ==========================================
# STEP 5: CALCULATE EVALUATION METRICS
# ==========================================
print("\n[STEP 5] Calculating evaluation metrics...")

# Training metrics
mae_train = mean_absolute_error(y_train, y_train_pred)
mse_train = mean_squared_error(y_train, y_train_pred)
rmse_train = np.sqrt(mse_train)
r2_train = r2_score(y_train, y_train_pred)
mape_train = mean_absolute_percentage_error(y_train, y_train_pred)

# Test metrics
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_test_pred)
mape_test = mean_absolute_percentage_error(y_test, y_test_pred)

print("\n" + "="*60)
print("TRAINING SET METRICS")
print("="*60)
print(f"MAE (Mean Absolute Error):      {mae_train:.4f} marks")
print(f"RMSE (Root Mean Squared Error): {rmse_train:.4f} marks")
print(f"R² Score:                       {r2_train:.4f}")
print(f"MAPE (Mean Absolute % Error):   {mape_train:.2f}%")

print("\n" + "="*60)
print("TEST SET METRICS")
print("="*60)
print(f"MAE (Mean Absolute Error):      {mae_test:.4f} marks")
print(f"RMSE (Root Mean Squared Error): {rmse_test:.4f} marks")
print(f"R² Score:                       {r2_test:.4f}")
print(f"MAPE (Mean Absolute % Error):   {mape_test:.2f}%")
logger.info("Calculated metrics: train_r2=%.4f, test_r2=%.4f, train_rmse=%.4f, test_rmse=%.4f", r2_train, r2_test, rmse_train, rmse_test)

# ==========================================
# STEP 6: CHECK FOR OVERFITTING
# ==========================================
print("\n[STEP 6] Checking for overfitting...")

diff_r2 = abs(r2_train - r2_test)
print(f"\nR² Difference (Train - Test): {diff_r2:.4f}")

if diff_r2 < 0.05:
    print("✓ No significant overfitting detected!")
    status = "GOOD"
elif diff_r2 < 0.15:
    print("⚠ Slight overfitting detected (acceptable)")
    status = "ACCEPTABLE"
else:
    print("✗ Significant overfitting detected!")
    status = "NEEDS ATTENTION"
logger.info("Overfitting status: %s, r2_difference=%.4f", status, diff_r2)

# ==========================================
# STEP 7: VISUALIZE PREDICTIONS
# ==========================================
print("\n[STEP 7] Creating prediction visualizations...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Model Predictions: Actual vs Predicted', fontsize=16, fontweight='bold')

# Training set
axes[0].scatter(y_train, y_train_pred, alpha=0.6, s=80, color='blue', edgecolors='black', label='Predictions')
axes[0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Marks', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Predicted Marks', fontsize=11, fontweight='bold')
axes[0].set_title(f'Training Set (R²={r2_train:.4f}, RMSE={rmse_train:.2f})', fontsize=11, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Test set
axes[1].scatter(y_test, y_test_pred, alpha=0.6, s=80, color='green', edgecolors='black', label='Predictions')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Marks', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Predicted Marks', fontsize=11, fontweight='bold')
axes[1].set_title(f'Test Set (R²={r2_test:.4f}, RMSE={rmse_test:.2f})', fontsize=11, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/07_predictions_scatter.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 07_predictions_scatter.png")
logger.info("Saved predictions scatter plot to outputs/07_predictions_scatter.png")
plt.close()

# ==========================================
# STEP 8: VISUALIZE RESIDUALS (ERRORS)
# ==========================================
print("\n[STEP 8] Creating residual plots...")

residuals_train = y_train - y_train_pred
residuals_test = y_test - y_test_pred

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Error Analysis - Residuals', fontsize=16, fontweight='bold')

# Training residuals histogram
axes[0, 0].hist(residuals_train, bins=15, color='blue', alpha=0.7, edgecolor='black')
axes[0, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[0, 0].set_xlabel('Residual Value')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Training Residuals Distribution')
axes[0, 0].grid(True, alpha=0.3)

# Test residuals histogram
axes[0, 1].hist(residuals_test, bins=15, color='green', alpha=0.7, edgecolor='black')
axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2)
axes[0, 1].set_xlabel('Residual Value')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Test Residuals Distribution')
axes[0, 1].grid(True, alpha=0.3)

# Residuals vs predicted (training)
axes[1, 0].scatter(y_train_pred, residuals_train, alpha=0.6, s=80, color='blue', edgecolors='black')
axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[1, 0].set_xlabel('Predicted Marks')
axes[1, 0].set_ylabel('Residuals')
axes[1, 0].set_title('Training: Residuals vs Predicted')
axes[1, 0].grid(True, alpha=0.3)

# Residuals vs predicted (test)
axes[1, 1].scatter(y_test_pred, residuals_test, alpha=0.6, s=80, color='green', edgecolors='black')
axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
axes[1, 1].set_xlabel('Predicted Marks')
axes[1, 1].set_ylabel('Residuals')
axes[1, 1].set_title('Test: Residuals vs Predicted')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/08_residuals_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 08_residuals_analysis.png")
logger.info("Saved residuals analysis plot to outputs/08_residuals_analysis.png")
plt.close()

# ==========================================
# STEP 9: SAVE THE MODEL
# ==========================================
print("\n[STEP 9] Saving trained model...")

with open('models/linear_regression_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✓ Saved: linear_regression_model.pkl")
logger.info("Saved trained model to models/linear_regression_model.pkl")
print("\nLoad the model later with:")
print("  import pickle")
print("  with open('linear_regression_model.pkl', 'rb') as f:")
print("      model = pickle.load(f)")

# ==========================================
# STEP 10: SAVE METRICS
# ==========================================
print("\n[STEP 10] Saving metrics report...")

metrics_report = f"""
{'='*60}
STUDENT MARKS PREDICTOR - MODEL EVALUATION REPORT
{'='*60}

MODEL: Linear Regression
Dataset: {len(X_train) + len(X_test)} students
Features: {len(feature_names)}

{'='*60}
TRAINING METRICS (n={len(X_train)})
{'='*60}
MAE:  {mae_train:.4f} marks
RMSE: {rmse_train:.4f} marks
R²:   {r2_train:.4f}
MAPE: {mape_train:.2f}%

{'='*60}
TEST METRICS (n={len(X_test)})
{'='*60}
MAE:  {mae_test:.4f} marks
RMSE: {rmse_test:.4f} marks
R²:   {r2_test:.4f}
MAPE: {mape_test:.2f}%

{'='*60}
INTERPRETATION
{'='*60}
R² Score Meaning:
  The model explains {r2_test*100:.1f}% of variance in final marks.
  
RMSE Meaning:
  On average, predictions are off by {rmse_test:.2f} marks.
  
MAE Meaning:
  Typical absolute error is {mae_test:.2f} marks.

Overfitting Status: {status}
  R² difference: {diff_r2:.4f}

{'='*60}
TOP 3 IMPORTANT FEATURES
{'='*60}
"""

for idx, row in coef_df.head(3).iterrows():
    metrics_report += f"{idx+1}. {row['Feature']}: {row['Coefficient']:.4f}\n"

metrics_report += f"\n{'='*60}\nMODEL STATUS: READY FOR DEPLOYMENT ✓\n{'='*60}\n"

with open('outputs/model_evaluation_report.txt', 'w',encoding='utf-8') as f:
    f.write(metrics_report)

print("✓ Saved: model_evaluation_report.txt")
logger.info("Saved model evaluation report to outputs/model_evaluation_report.txt")

# ==========================================
# FINAL SUMMARY
# ==========================================
print("\n" + "="*60)
print("MODEL TRAINING COMPLETE!")
print("="*60)

print(f"""
✓ Model trained successfully!
  Type: Linear Regression
  Status: Ready for deployment

✓ Performance Summary:
  Test R² Score: {r2_test:.4f} (explains {r2_test*100:.1f}% of variance)
  Test RMSE: {rmse_test:.2f} marks (typical error)
  Test MAE: {mae_test:.2f} marks
  
✓ Files saved:
  - linear_regression_model.pkl (trained model)
  - model_evaluation_report.txt (detailed report)
  - 06_feature_coefficients.png (feature importance)
  - 07_predictions_scatter.png (predictions visualization)
  - 08_residuals_analysis.png (error analysis)

Next Step: Run 03_make_predictions.py to test on new data!
""")
logger.info("Completed model training script")
