from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import pickle


app = FastAPI()

model_path = Path("/app/models/model.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)


class Apartment(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(apartment: Apartment):
    data = pd.DataFrame([apartment.model_dump()])
    prediction = model.predict(data)

    return {"prediction": float(prediction[0])}