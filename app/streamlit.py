import os
import datetime

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
import openrouteservice

# ---------- Section 1: Setup ----------
load_dotenv()
ORS_KEY = os.getenv("ORS_API_KEY")

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="NYC Taxi Fare Predictor", page_icon="🚕")
st.title("🚕 NYC Taxi Fare Predictor")
st.write("Pick your trip and get an estimated yellow-cab fare.")


# ---------- Section 2: Load zone data (cached) ----------
@st.cache_data
def load_zones():
    lookup = pd.read_csv("data/raw/taxi_zone_lookup.csv")
    cent = pd.read_csv("data/processed/taxi_zone_centroids.csv")
    # Merge names with coordinates on LocationID
    zones = lookup.merge(
        cent[["LocationID", "latitude", "longitude"]],
        on="LocationID", how="inner"
    )
    # A friendly label for the dropdown
    zones["label"] = zones["Borough"] + " — " + zones["Zone"]
    zones = zones.sort_values("label").reset_index(drop=True)
    return zones

zones = load_zones()
labels = zones["label"].tolist()


# ---------- Section 3: Inputs ----------
st.subheader("Where to?")

col1, col2 = st.columns(2)
with col1:
    pu_label = st.selectbox("Pickup location", labels,
                            index=labels.index("Manhattan — Midtown Center") if "Manhattan — Midtown Center" in labels else 0)
with col2:
    do_label = st.selectbox("Dropoff location", labels,
                            index=labels.index("Manhattan — Upper East Side North") if "Manhattan — Upper East Side North" in labels else 1)

st.subheader("When?")
col3, col4 = st.columns(2)
with col3:
    trip_date = st.date_input("Date", value=datetime.date(2025, 1, 15))
with col4:
    trip_time = st.time_input("Time", value=datetime.time(17, 30))

st.subheader("Trip type")
airport_choice = st.selectbox(
    "Is this an airport trip?",
    ["Standard trip (no airport)", "To/from JFK Airport", "To/from Newark Airport"],
)

col5, col6 = st.columns(2)
with col5:
    passengers = st.number_input("Passengers", min_value=1, max_value=6, value=1)
with col6:
    payment_label = st.selectbox("Payment", ["Credit card", "Cash"])


# ---------- Section 4: Helpers ----------
def get_route(pu_row, do_row):
    """Call OpenRouteService for driving distance (miles) and duration (minutes)."""
    client = openrouteservice.Client(key=ORS_KEY)
    coords = [
        [pu_row["longitude"], pu_row["latitude"]],
        [do_row["longitude"], do_row["latitude"]],
    ]
    route = client.directions(coords, profile="driving-car", format="json")
    summary = route["routes"][0]["summary"]
    distance_miles = summary["distance"] / 1609.34   # meters -> miles
    duration_min = summary["duration"] / 60          # seconds -> minutes
    return round(distance_miles, 2), round(duration_min, 1)


# ---------- Section 5: Predict button ----------
if st.button("Predict fare", type="primary"):
    pu_row = zones[zones["label"] == pu_label].iloc[0]
    do_row = zones[zones["label"] == do_label].iloc[0]

    if pu_label == do_label:
        st.warning("Pickup and dropoff are the same place. Pick different locations.")
    else:
        with st.spinner("Calculating route..."):
            try:
                distance, duration = get_route(pu_row, do_row)
            except Exception as e:
                st.error(f"Routing failed: {e}")
                st.stop()

        # Map choices to model inputs
        rate_code = {"Standard trip (no airport)": 1,
                     "To/from JFK Airport": 2,
                     "To/from Newark Airport": 3}[airport_choice]
        payment_type = 1 if payment_label == "Credit card" else 2

        pickup_dt = datetime.datetime.combine(trip_date, trip_time)

        payload = {
            "pickup_datetime": pickup_dt.isoformat(),
            "trip_distance": distance,
            "trip_duration_min": duration,
            "PULocationID": int(pu_row["LocationID"]),
            "DOLocationID": int(do_row["LocationID"]),
            "passenger_count": int(passengers),
            "rate_code": rate_code,
            "payment_type": payment_type,
        }

        try:
            resp = requests.post(API_URL, json=payload, timeout=10)
            resp.raise_for_status()
            fare = resp.json()["predicted_fare"]
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # Show results
        st.success(f"### Estimated fare: ${fare:.2f}")
        c1, c2 = st.columns(2)
        c1.metric("Distance", f"{distance} mi")
        c2.metric("Duration", f"{duration} min")
        st.caption("Estimate for a NYC yellow taxi. Actual fare varies with traffic, tolls, and surcharges.")