import os
import joblib
import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="Student Performance Prediction API")

# Determine project base directory dynamically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.txt")
RF_MODEL_PATH = os.path.join(MODEL_DIR, "rf_model.pkl")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")

# Lazy load models
rf_model = None
xgb_model = None

def load_models():
    global rf_model, xgb_model
    if rf_model is None:
        rf_model = joblib.load(RF_MODEL_PATH)
    if xgb_model is None:
        xgb_model = joblib.load(XGB_MODEL_PATH)

# Load feature columns once
with open(FEATURE_COLS_PATH) as f:
    feature_columns = f.read().splitlines()

@app.get("/")
def root():
    return {"message": "Student Performance Prediction API Running"}

@app.post("/predict")
def predict(data: dict):
    load_models()

    df = pd.DataFrame([data])
    df = df.reindex(columns=feature_columns, fill_value=0)

    rf_pred = rf_model.predict(df)[0]
    xgb_pred = xgb_model.predict(df)[0]

    final_prediction = (rf_pred + xgb_pred) / 2

    return {"predicted_final_grade": float(final_prediction)}
