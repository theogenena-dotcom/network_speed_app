"""
GENML801 CAT - LTE Download Speed Prediction (Streamlit app)
Registration number: 26RP01313 | Class: Y4 ETT
Run locally:  streamlit run speed.py
"""
import os

import joblib
import pandas as pd
import streamlit as st

MODEL_FILE = "speed_model_26RP01313.joblib"

st.set_page_config(page_title="LTE Download Speed Predictor", page_icon="📶", layout="centered")


@st.cache_resource
def load_package(path: str):
    """Load the saved dictionary: model, scaler and X_test_head."""
    return joblib.load(path)


st.title("📶 LTE Download Speed Predictor")
st.caption("GENML801 CAT | Reg. No: 26RP01313 | Y4 ETT")

# ---------- Load the model ----------
here = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(here, MODEL_FILE)

if not os.path.exists(model_path):
    st.error(
        f"Model file '{MODEL_FILE}' was not found. "
        "Put it in the same folder as speed.py (and upload it to GitHub too)."
    )
    st.stop()

package = load_package(model_path)
model = package["model"]
scaler = package["scaler"]
feature_columns = list(package["X_test_head"].columns)  # same order used in training

st.write(
    "Enter the LTE drive-test measurements below, then click **Predict** "
    "to estimate the download speed in Mbps."
)

# ---------- Inputs (ranges come from the dataset summary) ----------
col1, col2 = st.columns(2)

with col1:
    environment = st.selectbox("Environment", ["Rural", "Suburban", "Urban"], index=1)
    distance_km = st.number_input("Distance from cell site (km)", 0.05, 6.0, 1.0, 0.05)
    rsrp_dbm = st.number_input("RSRP (dBm)", -130.0, -50.0, -93.0, 0.5)

with col2:
    rsrq_db = st.number_input("RSRQ (dB)", -20.0, -3.0, -12.0, 0.1)
    sinr_db = st.number_input("SINR (dB)", -5.0, 30.0, 7.0, 0.1)
    cell_load_pct = st.slider("Cell load (%)", 0, 100, 50)

# ---------- Build the input row exactly like the training data ----------
row = {
    "distance_km": distance_km,
    "rsrp_dbm": rsrp_dbm,
    "rsrq_db": rsrq_db,
    "sinr_db": sinr_db,
    "cell_load_pct": float(cell_load_pct),
    "environment_Rural": int(environment == "Rural"),
    "environment_Suburban": int(environment == "Suburban"),
    "environment_Urban": int(environment == "Urban"),
}
input_df = pd.DataFrame([row])[feature_columns]

# ---------- Predict ----------
if st.button("Predict download speed", type="primary"):
    scaled = scaler.transform(input_df)
    prediction = float(model.predict(scaled)[0])
    prediction = max(prediction, 0.0)  # speed cannot be negative

    st.success(f"Predicted download speed: **{prediction:.2f} Mbps**")

    if prediction < 5:
        st.warning("Poor quality: very slow, video streaming will struggle.")
    elif prediction < 20:
        st.info("Fair quality: fine for browsing and standard video.")
    else:
        st.success("Good quality: suitable for HD streaming and fast downloads.")

    with st.expander("Show the input values used"):
        st.dataframe(input_df)

st.markdown("---")
st.caption(f"Model used: {type(model).__name__} (best model from the notebook).")
