from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict_endpoint():
    response = client.post("/predict", json={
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
    })
    assert response.status_code == 200
    assert "predicted_final_grade" in response.json()
