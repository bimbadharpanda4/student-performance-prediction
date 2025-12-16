import joblib
import pandas as pd
import numpy as np
from api.main import feature_columns

def test_prediction_output():
    model = joblib.load("models/rf_model.pkl")

    sample_data = pd.DataFrame([{
        "age": 17,
        "studytime": 2,
        "failures": 0,
        "absences": 3,
        "G1": 12,
        "G2": 13,
        "schoolsup": 0,
        "famsup": 1,
        "higher": 1,
        "internet": 1
    }])

    # Reindex to match training features
    sample_data = sample_data.reindex(columns=feature_columns, fill_value=0)

    pred = model.predict(sample_data)[0]

    assert isinstance(pred, (int, float, np.integer, np.floating))
