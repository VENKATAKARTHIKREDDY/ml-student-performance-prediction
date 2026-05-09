# ==========================================
# STUDENT MARKS PREDICTOR - PROJECT 1
# STEP 6: MAKE PREDICTIONS ON NEW DATA
# ==========================================

import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path

# Configure logging for real project tracking
LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOG_DIR / '03_make_predictions.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)

logger = logging.getLogger(__name__)

print("="*60)
print("PREDICTION SCRIPT - NEW DATA")
print("="*60)
logger.info("Started prediction script")

# ==========================================
# STEP 1: LOAD MODEL AND SCALER
# ==========================================
print("\n[STEP 1] Loading trained model and scaler...")

with open('models/linear_regression_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('data/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print("✓ Model loaded!")
print("✓ Scaler loaded!")
print(f"✓ Features: {feature_names}")
logger.info("Loaded model, scaler, and feature names")

# ==========================================
# STEP 2: CREATE SAMPLE NEW STUDENTS
# ==========================================
print("\n[STEP 2] Creating sample new student data...")

# Example new students (not seen during training)
new_students_data = {
    'hours_studied': [3.5, 6.0, 8.5, 4.5, 9.0],
    'previous_score': [65, 78, 88, 72, 92],
    'sleep_hours': [6, 8, 9, 7, 8],
    'assignment_completion': [75, 85, 95, 80, 98]
}

new_students = pd.DataFrame(new_students_data)

print(f"\n✓ Created {len(new_students)} new students for prediction")
print("\nNew Student Data:")
print(new_students.to_string(index=True))
logger.info("Created sample prediction data with %s rows", len(new_students))

# ==========================================
# STEP 3: FEATURE ENGINEERING FOR NEW DATA
# ==========================================
print("\n[STEP 3] Applying feature engineering to new data...")

# Apply same transformations as training:
# 1. Scale original features first
# 2. Create engineered features from scaled values
new_students_scaled_original = scaler.transform(new_students)
new_students_processed = pd.DataFrame(new_students_scaled_original, columns=new_students.columns)

new_students_processed['study_to_sleep_ratio'] = (
    new_students_processed['hours_studied'] / (new_students_processed['sleep_hours'] + 0.1)
)
new_students_processed['assignment_study_synergy'] = (
    new_students_processed['assignment_completion'] * 
    new_students_processed['hours_studied']
)

new_students_processed = new_students_processed[feature_names]

print("✓ Data scaled and new features created:")
print(new_students_processed.to_string(index=False))
logger.info("Scaled data and created engineered features for new prediction data")

# ==========================================
# STEP 4: PREPARE THE DATA
# ==========================================
print("\n[STEP 4] Preparing final prediction data...")

new_students_scaled = new_students_processed.to_numpy()

print(f"✓ Data prepared!")
print(f"✓ Final data shape: {new_students_scaled.shape}")
logger.info("Prepared final prediction data with shape %s", new_students_scaled.shape)

# ==========================================
# STEP 5: MAKE PREDICTIONS
# ==========================================
print("\n[STEP 5] Making predictions...")

predicted_marks = model.predict(new_students_scaled)

print("✓ Predictions made!")
logger.info("Generated predictions for %s students", len(predicted_marks))

# ==========================================
# STEP 6: DISPLAY RESULTS
# ==========================================
print("\n" + "="*60)
print("PREDICTION RESULTS")
print("="*60)

results = pd.DataFrame({
    'Student ID': range(1, len(new_students) + 1),
    'Hours Studied': new_students['hours_studied'],
    'Previous Score': new_students['previous_score'],
    'Sleep Hours': new_students['sleep_hours'],
    'Assignment %': new_students['assignment_completion'],
    'Predicted Marks': predicted_marks.round(1),
    'Confidence': ['High' if 0.85 <= mark <= 0.95 else 'Medium' for mark in predicted_marks]
})

print("\n" + results.to_string(index=False))

# ==========================================
# STEP 7: DETAILED ANALYSIS
# ==========================================
print("\n" + "="*60)
print("DETAILED ANALYSIS")
print("="*60)

for idx in range(len(new_students)):
    print(f"\n📊 STUDENT {idx + 1}:")
    print(f"  Hours Studied: {new_students['hours_studied'].iloc[idx]} hours")
    print(f"  Previous Score: {new_students['previous_score'].iloc[idx]}")
    print(f"  Sleep: {new_students['sleep_hours'].iloc[idx]} hours/night")
    print(f"  Assignment Completion: {new_students['assignment_completion'].iloc[idx]}%")
    print(f"  📈 PREDICTED FINAL MARKS: {predicted_marks[idx]:.1f}/100")
    
    # Performance assessment
    if predicted_marks[idx] >= 85:
        performance = "🌟 Excellent! (Grade A)"
    elif predicted_marks[idx] >= 75:
        performance = "✓ Good! (Grade B)"
    elif predicted_marks[idx] >= 65:
        performance = "⚠ Fair! (Grade C)"
    else:
        performance = "✗ Below Average (Grade D)"
    
    print(f"  Assessment: {performance}")

# ==========================================
# STEP 8: INTERACTIVE PREDICTION FUNCTION
# ==========================================
print("\n" + "="*60)
print("INTERACTIVE PREDICTION FUNCTION")
print("="*60)

def predict_student_marks(hours_studied, previous_score, sleep_hours, assignment_completion):
    """
    Predict student marks based on input features.
    
    Args:
        hours_studied: Hours studied per week (2-10)
        previous_score: Previous test score (0-100)
        sleep_hours: Average sleep hours per night (5-9)
        assignment_completion: Assignment completion percentage (0-100)
    
    Returns:
        Predicted marks (float)
    """
    
    # Create dataframe with single student
    student_data = pd.DataFrame({
        'hours_studied': [hours_studied],
        'previous_score': [previous_score],
        'sleep_hours': [sleep_hours],
        'assignment_completion': [assignment_completion]
    })
    
    # Scale original features first
    student_scaled_original = scaler.transform(student_data)
    student_processed = pd.DataFrame(student_scaled_original, columns=student_data.columns)
    
    # Add engineered features from scaled values
    student_processed['study_to_sleep_ratio'] = (
        student_processed['hours_studied'] / 
        (student_processed['sleep_hours'] + 0.1)
    )
    student_processed['assignment_study_synergy'] = (
        student_processed['assignment_completion'] * 
        student_processed['hours_studied']
    )
    student_processed = student_processed[feature_names]
    
    # Predict
    predicted = model.predict(student_processed.to_numpy())[0]
    
    return predicted

# Test the function
print("\nTesting prediction function...")
print("Example: Student who studies 5 hours, had 75 previous score,")
print("         sleeps 8 hours, completes 85% of assignments")

test_prediction = predict_student_marks(
    hours_studied=5,
    previous_score=75,
    sleep_hours=8,
    assignment_completion=85
)

print(f"\n✓ Predicted Marks: {test_prediction:.2f}/100")
logger.info("Tested predict_student_marks function successfully")

# ==========================================
# STEP 9: CUSTOM PREDICTION
# ==========================================
print("\n" + "="*60)
print("CUSTOM PREDICTION EXAMPLES")
print("="*60)

test_cases = [
    ("Hardworking Student", 8, 85, 8, 95),
    ("Struggling Student", 2, 60, 6, 50),
    ("Average Student", 5, 75, 7, 80),
    ("Lazy but Smart", 3, 85, 7, 70),
    ("All-rounder", 7, 80, 8, 90),
]

for name, hours, prev_score, sleep, assignment in test_cases:
    pred = predict_student_marks(hours, prev_score, sleep, assignment)
    print(f"\n{name}:")
    print(f"  Input: {hours}h study, {prev_score} prev score, {sleep}h sleep, {assignment}% assignment")
    print(f"  Predicted: {pred:.1f} marks", end="")
    if pred >= 85:
        print(" 🌟")
    elif pred >= 75:
        print(" ✓")
    elif pred >= 65:
        print(" ⚠")
    else:
        print(" ✗")

# ==========================================
# STEP 10: SAVE FUNCTION FOR FUTURE USE
# ==========================================
print("\n[STEP 10] Saving prediction function...")

# Save the function definition to a file
function_code = '''
import numpy as np
import pandas as pd
import pickle

def load_model_and_predict():
    """Load model and scaler once"""
    with open('linear_regression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

# Load once
_model, _scaler = load_model_and_predict()

def predict_marks(hours_studied, previous_score, sleep_hours, assignment_completion):
    """
    Predict student final marks.
    
    Parameters:
    -----------
    hours_studied : float
        Hours studied per week (recommended: 2-10)
    previous_score : float
        Previous test score (0-100)
    sleep_hours : float
        Average sleep hours per night (5-9)
    assignment_completion : float
        Assignment completion percentage (0-100)
    
    Returns:
    --------
    float : Predicted final marks (0-100)
    """
    
    # Create input dataframe
    student = pd.DataFrame({
        'hours_studied': [hours_studied],
        'previous_score': [previous_score],
        'sleep_hours': [sleep_hours],
        'assignment_completion': [assignment_completion]
    })
    
    # Scale original features first
    student_scaled_original = _scaler.transform(student)
    student_processed = pd.DataFrame(student_scaled_original, columns=student.columns)
    
    # Add engineered features from scaled values
    student_processed['study_to_sleep_ratio'] = (
        student_processed['hours_studied'] / (student_processed['sleep_hours'] + 0.1)
    )
    student_processed['assignment_study_synergy'] = (
        student_processed['assignment_completion'] * student_processed['hours_studied']
    )
    
    # Predict
    prediction = _model.predict(student_processed.to_numpy())[0]
    
    # Ensure prediction is in valid range
    prediction = np.clip(prediction, 0, 100)
    
    return prediction

# Example usage:
if __name__ == "__main__":
    marks = predict_marks(5, 75, 8, 85)
    print(f"Predicted marks: {marks:.1f}")
'''

with open('outputs/prediction_function.py', 'w') as f:
    f.write(function_code)

print("✓ Saved: prediction_function.py")
logger.info("Saved reusable prediction function to outputs/prediction_function.py")
print("\nUse it in your code:")
print("  from prediction_function import predict_marks")
print("  marks = predict_marks(5, 75, 8, 85)")

# ==========================================
# FINAL SUMMARY
# ==========================================
print("\n" + "="*60)
print("PREDICTION COMPLETE!")
print("="*60)

print(f"""
✓ Model deployed successfully!

✓ Files available:
  - linear_regression_model.pkl (model)
  - scaler.pkl (for scaling new data)
  - prediction_function.py (ready-to-use function)

✓ How to use:
  1. From Python: Import and call predict_marks()
  2. From CLI: python 03_make_predictions.py
  3. For new data: Load model → Scale → Predict

✓ Next steps:
  - Try predictions with real student data
  - Create a web interface (optional)
  - Deploy to production (advanced)
  - Build next ML project!

Happy Predicting! 🎓
""")
logger.info("Completed prediction script")
