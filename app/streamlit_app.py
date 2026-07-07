"""
Streamlit app: enter a hypothetical NYC Airbnb listing's features and get
a predicted price plus a SHAP explanation of what drove that prediction.

Run with:  streamlit run app/streamlit_app.py   (from the project root)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import features  # noqa: E402

ARTIFACT_DIR = Path(__file__).parent / "model_artifacts"

st.set_page_config(page_title="NYC Airbnb Price Predictor", page_icon="🏙️", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(ARTIFACT_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(ARTIFACT_DIR / "category_maps.json") as f:
        category_maps = json.load(f)
    with open(ARTIFACT_DIR / "feature_cols.json") as f:
        meta = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, category_maps, meta, explainer


model, category_maps, meta, explainer = load_artifacts()
feature_cols = meta["feature_cols"]
cat_cols = meta["categorical_cols"]

st.title("🏙️ NYC Airbnb Price Predictor")
st.caption(
    "Estimate a nightly price for a hypothetical NYC listing and see exactly "
    "which features drove the model's prediction, via SHAP."
)

# Sidebar: listing inputs
st.sidebar.header("Listing details")

borough_options = category_maps.get("neighbourhood_group_cleansed", ["Manhattan"])
borough_options = [b for b in borough_options if b != "Unknown"]
borough = st.sidebar.selectbox("Borough", borough_options)

neigh_options = category_maps.get("neighbourhood_cleansed", ["Unknown"])
neigh_options = [n for n in neigh_options if n != "Unknown"]
neighbourhood = st.sidebar.selectbox("Neighbourhood", sorted(neigh_options))

room_type_options = [r for r in category_maps.get("room_type", []) if r != "Unknown"]
room_type = st.sidebar.selectbox("Room type", room_type_options)

property_type_options = [p for p in category_maps.get("property_type", []) if p != "Unknown"]
property_type = st.sidebar.selectbox("Property type", sorted(property_type_options))

accommodates = st.sidebar.slider("Accommodates (guests)", 1, 16, 2)
bedrooms = st.sidebar.slider("Bedrooms", 0, 8, 1)
beds = st.sidebar.slider("Beds", 1, 10, 1)
bathrooms = st.sidebar.slider("Bathrooms", 0.5, 5.0, 1.0, step=0.5)

min_nights = st.sidebar.number_input("Minimum nights", min_value=1, max_value=365, value=2)
max_nights = st.sidebar.number_input("Maximum nights", min_value=1, max_value=1125, value=365)

instant_bookable = st.sidebar.selectbox("Instant bookable?", ["t", "f"], format_func=lambda x: "Yes" if x == "t" else "No")

st.sidebar.subheader("Host details")
host_response_time_options = category_maps.get("host_response_time", ["Unknown"])
host_response_time = st.sidebar.selectbox("Host response time", host_response_time_options)
host_response_rate = st.sidebar.slider("Host response rate (%)", 0, 100, 90)
host_is_superhost = st.sidebar.checkbox("Superhost?", value=False)
host_listings_count = st.sidebar.number_input("Host's total listings count", min_value=1, max_value=500, value=1)

st.sidebar.subheader("Latitude / Longitude")
st.sidebar.caption("Defaults to the selected borough's approximate center; adjust if you know the exact spot.")
BOROUGH_DEFAULTS = {
    "Manhattan": (40.7831, -73.9712), "Brooklyn": (40.6782, -73.9442),
    "Queens": (40.7282, -73.7949), "Bronx": (40.8448, -73.8648),
    "Staten Island": (40.5795, -74.1502),
}
default_lat, default_lon = BOROUGH_DEFAULTS.get(borough, (40.7580, -73.9855))
lat = st.sidebar.number_input("Latitude", value=default_lat, format="%.4f")
lon = st.sidebar.number_input("Longitude", value=default_lon, format="%.4f")

st.sidebar.subheader("Description text")
description = st.sidebar.text_area(
    "Listing description",
    value="Spacious, modern apartment close to downtown with a private entrance.",
    height=100,
)

st.sidebar.subheader("Amenities")
amenity_choices = st.sidebar.multiselect(
    "Select amenities available",
    features.KEY_AMENITIES,
    default=["Wifi", "Kitchen", "Heating", "Air conditioning"],
)

predict_clicked = st.sidebar.button("Predict price", type="primary", use_container_width=True)


# Build a single-row DataFrame matching the training schema, then engineer
# features using the exact same src/features.py functions used at train time.


def build_input_row():
    row = {
        "neighbourhood_group_cleansed": borough,
        "neighbourhood_cleansed": neighbourhood,
        "room_type": room_type,
        "property_type": property_type,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "beds": beds,
        "bathrooms": bathrooms,
        "minimum_nights": min_nights,
        "maximum_nights": max_nights,
        "instant_bookable": instant_bookable,
        "host_response_time": host_response_time,
        "host_response_rate": host_response_rate,
        "host_is_superhost": 1 if host_is_superhost else 0,
        "host_listings_count": host_listings_count,
        "latitude": lat,
        "longitude": lon,
        "description": description,
        "amenities": str(amenity_choices),
    }
    df = pd.DataFrame([row])
    df = features.add_distance_feature(df)
    df = features.add_text_features(df)
    df = features.add_amenity_features(df)
    X, _ = features.build_model_matrix(df, category_maps)
    # Align column order exactly to training-time feature_cols.
    X = X[feature_cols]
    return X


# Main panel
col_left, col_right = st.columns([1, 1.4])

if predict_clicked:
    X_input = build_input_row()
    pred_price = model.predict(X_input)[0]

    with col_left:
        st.metric("Predicted nightly price", f"${pred_price:,.0f}")
        st.write(
            f"**Distance to city center:** {X_input['distance_to_center_km'].iloc[0]:.2f} km  \n"
            f"**Amenity count:** {int(X_input['amenity_count'].iloc[0])}"
        )
        with st.expander("Model inputs used for this prediction"):
            st.dataframe(X_input.T.rename(columns={0: "value"}))

    with col_right:
        st.subheader("Why this price? (SHAP explanation)")
        shap_exp = explainer(X_input)[0]
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.plots.waterfall(shap_exp, show=False, max_display=12)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(
            "Each bar shows how much a feature pushed the prediction above "
            "(red) or below (blue) the model's average predicted price "
            "across the training data, ending at the final predicted price."
        )
else:
    with col_left:
        st.info("Set listing details in the sidebar, then click **Predict price**.")
    with col_right:
        st.subheader("Global feature importance (reference)")
        st.caption(
            "This shows what matters most across all listings on average. "
            "Click **Predict price** to see the explanation for *your* "
            "specific listing."
        )

st.divider()
st.caption(
    "Model: LightGBM (tuned via Optuna). Trained on Inside Airbnb NYC "
    "listings data. Post-booking fields (reviews, ratings) were excluded "
    "to avoid leakage, so this app is designed for pricing a **new** or "
    "**hypothetical** listing, not re-pricing an established one with "
    "review history."
)