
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
