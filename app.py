from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "artifacts" / "model_data.joblib"
ZONES = ["CBD", "Commercial", "Industrial", "Residential", "Suburban"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PEAK_HOURS = [12, 13, 14, 19, 20, 21]

st.set_page_config(page_title="Delivery Time Predictor", page_icon="🛵", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict(inputs: dict) -> float:
    data = load_model()
    encoder = data["encoder"]
    row = pd.DataFrame([inputs])
    # The encoder was fitted with the target column present, so give it a dummy value
    row["Time_taken_min"] = 0
    x = encoder.transform(row[list(encoder.feature_names_in_)])
    # Same engineered features as in the notebook
    x["Is_Peak_Hour"] = x["Order_Hour"].isin(PEAK_HOURS).astype(int)
    x["Distance_x_Traffic"] = x["Road_Distance_km"] * (x["Traffic_Level"] + 1)
    return float(data["model"].predict(x[data["features"]])[0])


st.title("🛵 Delivery Time Predictor")
st.caption("Enter the order details to estimate delivery time with the trained XGBoost model.")

with st.form("order"):
    order, route, rider = st.columns(3)

    with order:
        st.subheader("Order")
        cuisine = st.selectbox("Cuisine", ["Bakery", "Biryani", "Burger", "Cafe", "Chinese",
                                           "Desserts", "North Indian", "Pizza", "South Indian"])
        items = st.number_input("Items", 1, 7, 2)
        prep = st.slider("Preparation time (min)", 5, 51, 20)
        load = st.select_slider("Restaurant load", ["Low", "Medium", "High"], "Medium")
        rest_rating = st.slider("Restaurant rating", 3.3, 5.0, 4.2, 0.1)
        priority = st.selectbox("Delivery priority", ["Normal", "Priority", "VIP"])

    with route:
        st.subheader("Route and conditions")
        pickup = st.selectbox("Pickup zone", ZONES)
        dropoff = st.selectbox("Drop-off zone", ZONES, index=3)
        distance = st.number_input("Road distance (km)", 0.1, 70.0, 5.0, 0.5)
        signals = st.slider("Traffic signals", 2, 18, 8)
        traffic = st.select_slider("Traffic level", ["Low", "Moderate", "High", "Severe"], "Moderate")
        weather = st.selectbox("Weather", ["Clear", "Cloudy", "Fog", "Rain", "Storm"])

    with rider:
        st.subheader("Rider and timing")
        vehicle = st.selectbox("Vehicle", ["Bicycle", "Bike", "Electric Scooter", "Scooter"], index=1)
        experience = st.slider("Rider experience (years)", 0.1, 15.0, 3.0, 0.1)
        rider_rating = st.slider("Rider rating", 3.2, 5.0, 4.3, 0.1)
        day = st.selectbox("Day of week", DAYS)
        hour = st.slider("Order hour (0–23)", 0, 23, 13)
        festival = st.checkbox("Festival day")

    submitted = st.form_submit_button("Predict delivery time", type="primary", use_container_width=True)

if submitted:
    minutes = predict({
        "Order_Hour": hour,
        "Day_of_Week": day,
        "Is_Weekend": int(day in ("Saturday", "Sunday")),
        "Is_Festival": int(festival),
        "Weather": weather,
        "Pickup_Zone": pickup,
        "Dropoff_Zone": dropoff,
        "Vehicle_Type": vehicle,
        "Rider_Experience_Years": experience,
        "Rider_Rating": rider_rating,
        "Restaurant_Rating": rest_rating,
        "Cuisine_Type": cuisine,
        "Order_Items": items,
        "Restaurant_Load": load,
        "Preparation_Time_Min": prep,
        "Road_Distance_km": distance,
        "Traffic_Level": traffic,
        "Number_of_Signals": signals,
        "Delivery_Priority": priority,
    })
    left, right = st.columns(2)
    left.metric("Estimated delivery time", f"{minutes:.0f} min")
    right.metric("Peak hour", "Yes" if hour in PEAK_HOURS else "No")