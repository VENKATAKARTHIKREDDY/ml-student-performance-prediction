from fastapi import FastAPI


from pydantic import BaseModel
import pickle
import pandas as pd


app = FastAPI(title="Student Marks Prediction API")

@app.get("/")
def home():
    return {"message": "API is running"}



with open("models/linear_regression_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("data/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("models/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)




class StudentInput(BaseModel):
    hours_studied: float
    previous_score: float
    sleep_hours: float
    assignment_completion: float




@app.post("/predict")
def predict(data: StudentInput):

    # convert input to dataframe
    input_df = pd.DataFrame([data.dict()])

    # feature engineering (SAME AS TRAINING)
    input_df["study_to_sleep_ratio"] = (
        input_df["hours_studied"] / (input_df["sleep_hours"] + 0.1)
    )

    input_df["assignment_study_synergy"] = (
        input_df["assignment_completion"] * input_df["hours_studied"]
    )

    # align feature order (IMPORTANT FIX)
    input_df = input_df[feature_names]

    # scale
    scaled = scaler.transform(input_df)

    # predict
    prediction = model.predict(scaled)

    return {
        "predicted_final_marks": round(float(prediction[0]), 2)
    }