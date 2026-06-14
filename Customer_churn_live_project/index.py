from fastapi import FastAPI
from mangum import Mangum
from pydantic import BaseModel
import joblib
import numpy as np
import os
import pandas as pd

app = FastAPI()
handler = Mangum(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    preprocessor = joblib.load(os.path.join(BASE_DIR, 'preprocessor.pkl'))
    model = joblib.load(os.path.join(BASE_DIR, 'random_forest_churn_prediction_model.pkl'))
except Exception as e:
    preprocessor = None
    model = None
    print(f"Model loading error: {e}")

# Numeric columns (in order used during training)
NUM_COLS = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
            'ChargePerTenureMonth', 'ServiceCount', 'IsHighValue']

# Categorical columns (in order used during training)
CAT_COLS = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract',
            'PaperlessBilling', 'PaymentMethod', 'TenureBucket']

ALL_COLS = NUM_COLS + CAT_COLS


class PredictRequest(BaseModel):
    SeniorCitizen: int          # 0 or 1
    tenure: int                 # e.g. 12
    MonthlyCharges: float       # e.g. 65.5
    TotalCharges: float         # e.g. 786.0
    ChargePerTenureMonth: float # MonthlyCharges / (tenure + 1)
    ServiceCount: int           # 0-6
    IsHighValue: int            # 0 or 1
    gender: str                 # "Male" or "Female"
    Partner: str                # "Yes" or "No"
    Dependents: str             # "Yes" or "No"
    PhoneService: str           # "Yes" or "No"
    MultipleLines: str          # "Yes", "No", "No phone service"
    InternetService: str        # "DSL", "Fiber optic", "No"
    OnlineSecurity: str         # "Yes", "No", "No internet service"
    OnlineBackup: str           # "Yes", "No", "No internet service"
    DeviceProtection: str       # "Yes", "No", "No internet service"
    TechSupport: str            # "Yes", "No", "No internet service"
    StreamingTV: str            # "Yes", "No", "No internet service"
    StreamingMovies: str        # "Yes", "No", "No internet service"
    Contract: str               # "Month-to-month", "One year", "Two year"
    PaperlessBilling: str       # "Yes" or "No"
    PaymentMethod: str          # "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    TenureBucket: str           # "New", "Growing", "Established", "Loyal"


@app.get("/")
def read_root():
    return {"message": "ML Model API is Live!", "model_loaded": model is not None}


@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        return {"error": "Model not loaded"}
    try:
        input_dict = request.dict()
        input_df = pd.DataFrame([input_dict])[ALL_COLS]

        transformed = preprocessor.transform(input_df)
        transformed_df = pd.DataFrame(transformed.astype(np.float64), columns=ALL_COLS)

        prediction = model.predict(transformed_df)
        probability = model.predict_proba(transformed_df)[0][1]

        return {
            "prediction": int(prediction[0]),
            "churn": "Yes" if prediction[0] == 1 else "No",
            "churn_probability": round(float(probability), 4)
        }
    except Exception as e:
        return {"error": str(e)}