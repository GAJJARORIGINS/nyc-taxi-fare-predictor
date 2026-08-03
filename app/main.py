from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ---------- Load model once at startup ----------
MODEL_DIR = Path(__file__).parent.parent / "models"
model = joblib.load(MODEL_DIR / "xgb_fare_model.pkl")
feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")

app = FastAPI(title="NYC Taxi Fare Predictor")


# ---------- What a request must look like ----------
class TripRequest(BaseModel):
    pickup_datetime: datetime
    trip_distance: float = Field(gt=0, le=100)
    trip_duration_min: float = Field(gt=0, le=240)
    PULocationID: int = Field(ge=1, le=265)
    DOLocationID: int = Field(ge=1, le=265)
    passenger_count: int = Field(ge=1, le=9)
    rate_code: int = Field(ge=1, le=3)      # 1=standard, 2=JFK, 3=Newark
    payment_type: int = Field(ge=0, le=4)


class FareResponse(BaseModel):
    predicted_fare: float
    currency: str = "USD"


# ---------- Feature engineering: must match training exactly ----------
def build_features(trip: TripRequest) -> pd.DataFrame:
    dt = trip.pickup_datetime
    hour = dt.hour
    dow = dt.weekday()          # Monday=0 ... Sunday=6

    row = {
        "passenger_count": float(trip.passenger_count),
        "trip_distance": trip.trip_distance,
        "trip_duration_min": trip.trip_duration_min,
        "PULocationID": trip.PULocationID,
        "DOLocationID": trip.DOLocationID,
        "pickup_hour": hour,
        "pickup_dayofweek": dow,
        "pickup_month": dt.month,
        "is_weekend": int(dow in (5, 6)),
        "is_rush_hour": int(hour in (7, 8, 9, 16, 17, 18, 19) and dow < 5),
        "is_late_night": int(hour in (0, 1, 2, 3, 4, 5)),
        "is_airport_trip": int(trip.rate_code in (2, 3)),
    }

    # One-hot: rate code
    for code in (1, 2, 3):
        row[f"RatecodeID_{code}.0"] = int(trip.rate_code == code)

    # One-hot: payment type
    for pt in range(5):
        row[f"payment_type_{pt}"] = int(trip.payment_type == pt)

    # Build a single-row DataFrame in the EXACT training column order
    return pd.DataFrame([row])[feature_names]


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"status": "ok", "message": "NYC Taxi Fare Predictor API"}


@app.get("/health")
def health():
    return {"status": "healthy", "n_features": len(feature_names)}


@app.post("/predict", response_model=FareResponse)
def predict(trip: TripRequest):
    X = build_features(trip)
    fare = float(model.predict(X)[0])
    return FareResponse(predicted_fare=round(fare, 2))