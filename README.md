# **Student Performance Prediction End-to-End Machine Learning System**

Predict student academic performance using ML models, an API (FastAPI), and an interactive Streamlit dashboard.

## ***Project Overview***
This project builds a complete Machine Learning System to predict whether a student will pass or fail based on academic, behavioral, social, and demographic factors.

## ***Features***
1. Data Preprocessing & Feature Engineering
2. Model Training (Random Forest + XGBoost Ensemble)
3. Streamlit Dashboard
    - Upload data
    - Visualizations
    - SHAP explainability
    - Single & batch predictions
4. FastAPI Backend for model serving
5. Modular folder structure (industry-standard)
6. Docker-ready architecture
7. Complete end-to-end workflow

## ***Project Structure***

```bash
student-performance-prediction/
├── .dockerignore
├── .gitignore
├── docker-compose.yml
├── README.md
├── requirements.txt
│
├───.pytest_cache
│   ├── .gitignore
│   ├── CACHEDIR.TAG
│   ├── README.md
│   └───v
│       └───cache
│           ├── lastfailed
│           └── nodeids
│
├───api
│   ├── Dockerfile
│   ├── main.py
│   └───__pycache__
│       └── main.cpython-313.pyc
│
├───dashboard
│   ├── app.py
│   └── Dockerfile
│
├───data
│   ├── raw/                   
│   │   ├── all_students.csv
│   │   ├── student-mat.csv
│   │   └── student-por.csv
│   │
│   └── processed/
│       ├── test.csv
│       └── train.csv
│
├───models
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│   └── feature_columns.txt
│
├───notebooks
│   ├── 01_EDA.ipynb
│   ├── 02_Preprocessing_Feature_Engineering.ipynb
│   └── 03_Model_Training_Evaluation.ipynb
│
├───reports
│   └── metrics.json
│
├───screenshots
│   ├── dashboard_home.png
│   ├── model_metrics.png
│   ├── single_prediction.png
│   └── upload_data.png
│
├───src
│   └── save_feature_columns.py
│
└───tests
    ├── test_api.py
    ├── test_model.py
    └───__pycache__
            test_api.cpython-313-pytest-9.0.1.pyc
            test_model.cpython-313-pytest-9.0.1.pyc
```

## ***Machine Learning Pipeline***

The ML workflow includes:

### 1. EDA
- Student demographics
- Grade distribution (G1, G2 → G3)
- Correlation heatmaps

### 2. Preprocessing
- Missing value handling
- Label encoding
- One-hot encoding
- Train-test split

### 3. Modeling
- RandomForestClassifier
- XGBoostClassifier
- Ensemble averaging

### 4. Evaluation

- Accuracy, F1-score, ROC-AUC
- Confusion matrix
### 5. Explainability (SHAP)
- Feature importance
- Global SHAP summary
- Per-record SHAP force plot

## ***How to Run the Project***

### **1. Install dependencies**
```bash
pip install -r requirements.txt
```
### **2. Run the FastAPI Backend**

Move into the API directory and start the FastAPI server:

```
cd api
uvicorn main:app --reload 
```
The API will be available at:
```
http://127.0.0.1:8000

```
### **3. Run the Streamlit Dashboard**
```
streamlit run dashboard/app.py
```
Then Open
```
http://localhost:8501
```
This launches the complete interactive dashboard.

## ***Streamlit Dashboard Features***

### Upload CSV Files
Upload any dataset (e.g., test.csv or train.csv) to explore:
- Preview first rows
- Target distribution
- Automatic feature alignment
### Model Evaluation
If the uploaded file contains a "target" column, the dashboard automatically computes:
- Accuracy
- F1-score
- ROC-AUC
- Predictions vs actuals
### Feature Importance
The dashboard visualizes global feature importance using:
- Random Forest feature importances
- SHAP summary plots (on-demand computation)
### Single Prediction
You can manually enter values for individual students:
- Input common fields (age, G1, G2, studytime, etc.)
- Provide extra fields via JSON
- Get probability + class (pass/fail)
### Batch Prediction
Upload a CSV to generate predictions for many students at once.
- Choose model: RF / XGB / Ensemble
- Download predictions as a CSV

## ***FastAPI Endpoints***
GET /
```
Returns API health status.
```
Example Response:
```
{
  "message": "Student Performance Prediction API Running"
}
```
POST /predict
```
Submit a JSON body with student information.
```
Example Request
```
{
  "age": 18,
  "studytime": 2,
  "failures": 0,
  "absences": 4,
  "G1": 12,
  "G2": 14
}
```
Example Response
```
{
  "prediction": 1,
  "probability": 0.92
}
```
## ***Model Artifacts***
All trained models are stored in the models/ directory:
```
models/
│── rf_model.pkl
│── xgb_model.pkl
│── feature_columns.txt
```
These are automatically loaded by both:
- FastAPI backend
- Streamlit dashboard
The file feature_columns.txt ensures consistent column order.

## ***Screenshots***
![Dashboard Home](screenshots/dashboard_home.png)
![Upload Data](screenshots/upload_data.png)
![Model Metrics](screenshots/model_metrics.png)
![Single Prediction](screenshots/single_prediction.png)

## ***Requirements***

Below are the main dependencies:
```
pandas
numpy
matplotlib
scikit-learn
xgboost
shap
streamlit
fastapi
uvicorn
joblib
pytest
```
Install everything using:
```
pip install -r requirements.txt
```
## ***Author***
**Bimbadhar Panda**<br>
4th Year B.Tech – Computer Science & Engineering<br>
Machine Learning & AI Enthusiast 