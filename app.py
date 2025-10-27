import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import dice_ml

from dice_ml import Dice

st.set_page_config(page_title="Explainable AI - Indian Liver Disease", layout="wide")

# --- Load model and data ---
@st.cache_resource
def load_model():
    model = pickle.load(open("problem_model.pkl", "rb"))
    data = pd.read_csv("data_numeric.csv")
    return model, data

model, data = load_model()

st.title("🩺 Explainable AI for Indian Liver Disease Prediction")

# --- User input ---
st.sidebar.header("Input Patient Details")

features = ['Age','Total_Bilirubin','Direct_Bilirubin','Alkaline_Phosphotase',
            'Alamine_Aminotransferase','Aspartate_Aminotransferase',
            'Total_Protiens','Albumin','Albumin_and_Globulin_Ratio']

user_data = {}
for col in features:
    user_data[col] = st.sidebar.slider(
        col,
        float(data[col].min()), float(data[col].max()),
        float(data[col].mean())
    )

input_df = pd.DataFrame([user_data])

# --- Prediction ---
prediction = model.predict(input_df)[0]
st.subheader("🧠 Prediction Result:")
st.write("**Liver Disease Present**" if prediction == 1 else "**No Liver Disease**")

# --- SHAP Explanation ---
st.subheader("📊 SHAP Feature Importance")

explainer = shap.Explainer(model, input_df)
shap_values = explainer(input_df)
st.set_option('deprecation.showPyplotGlobalUse', False)
shap.plots.waterfall(shap_values[0], show=False)
st.pyplot(bbox_inches='tight')

# --- DiCE Counterfactuals ---
st.subheader("🧩 Counterfactual Explanations")

data_dice = dice_ml.Data(
    dataframe=data,
    continuous_features=features,
    outcome_name='Target'
)
model_dice = dice_ml.Model(model=model, backend="sklearn")
exp = Dice(data_dice, model_dice, method="random")

with st.spinner("Generating counterfactuals..."):
    dice_exp = exp.generate_counterfactuals(input_df, total_CFs=2, desired_class="opposite")

st.write("### Possible Changes to Flip Prediction:")
try:
    st.dataframe(dice_exp.visualize_as_dataframe(show_only_changes=True))
except Exception:
    st.warning("Could not generate counterfactuals for this input.")
