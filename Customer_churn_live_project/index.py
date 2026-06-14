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

NUM_COLS = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges',
            'ChargePerTenureMonth', 'ServiceCount', 'IsHighValue']

CAT_COLS = ['Partner', 'Dependents', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'TenureBucket']

ALL_COLS = NUM_COLS + CAT_COLS


class PredictRequest(BaseModel):
    SeniorCitizen: int
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    ChargePerTenureMonth: float
    ServiceCount: int
    IsHighValue: int
    Partner: str
    Dependents: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    TenureBucket: str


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