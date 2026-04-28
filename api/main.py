from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pickle
import uvicorn

# Load model
with open('../models/final_pipeline.pkl', 'rb') as f:
    model = pickle.load(f)

app = FastAPI(title="Return Risk Predictor API")

# Input schema
class PredictionInput(BaseModel):
    size:                 float
    age:                  float
    weight:               float
    bust_size:            float
    customer_return_rate: float
    category_return_rate: float
    item_return_rate:     float
    size_deviation:       float
    size_risk:            float
    body_type_encoded:    float
    rented_for_encoded:   float

@app.get("/")
def home():
    return {"message": "Return Risk Predictor API is running!"}

@app.post("/predict")
def predict(data: PredictionInput):

    # Create feature array
    features = np.array([[
        data.size,
        data.age,
        data.weight,
        data.bust_size,
        data.customer_return_rate,
        data.category_return_rate,
        data.item_return_rate,
        data.size_deviation,
        data.size_risk,
        data.body_type_encoded,
        data.rented_for_encoded
    ]])

    # Predict
    prob      = model.predict_proba(features)[0][1]
    predicted = int(prob >= 0.5)

    # Risk level
    if prob >= 0.7:
        risk_level = "HIGH"
    elif prob >= 0.4:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "return_probability": round(float(prob), 3),
        "prediction":         predicted,
        "risk_level":         risk_level,
        "message":            f"Return risk is {risk_level} ({prob*100:.1f}%)"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)