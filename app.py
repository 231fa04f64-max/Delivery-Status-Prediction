
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Delivery Status Prediction API")

model = joblib.load("delivery_model.pkl")

class Delivery(BaseModel):
    delivery_distance: float
    number_of_items: int
    warehouse_region: str
    weather_condition: str
    shipping_priority: str
    dispatch_hour: int

@app.get("/")
def home():
    return {"message": "Delivery Prediction API is running"}

@app.post("/predict")
def predict(data: Delivery):

    df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(df)[0]

    status = "delayed" if prediction == 1 else "on_time"

    return {
        "prediction": status
    }
