import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Crop Yield Prediction", layout="centered")
st.title("🌾 Crop Yield Prediction")
st.write("Upload your input CSV file to predict crop yield and visualize SHAP explanations.")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)

    # Keep only the trained model's expected columns
    required_columns = [
        'Rain Fall (mm)', 'Fertilizer (kg)','Temperature (C)',
        'Nitrogen (N)', 'Phosphorous (P)', 'Potassium (K)'
    ]
    input_df = input_df[required_columns]

    st.write("### Input Data", input_df)

    # Make predictions
    predictions = model.predict(input_df)
    input_df["Predicted Yield (Q/acres)"] = predictions
    st.write("### Predictions", input_df)

    # SHAP Explanation
    st.write("### SHAP Explanation (First Prediction Only)")
    explainer = shap.Explainer(model)
    shap_values = explainer(input_df)

    fig, ax = plt.subplots(figsize=(10, 4))
    shap.plots.waterfall(shap_values[0], max_display=6, show=False)
    st.pyplot(fig)
else:
    st.info("Please upload a CSV file to proceed.")
