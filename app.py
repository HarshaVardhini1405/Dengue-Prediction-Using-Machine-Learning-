from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/dengue_model.joblib")

st.set_page_config(page_title="Dengue Prediction Demo", page_icon="🧪")
st.title("Dengue Prediction – ML Demo")
st.warning(
    "Academic demonstration only. This tool is not a medical diagnostic device "
    "and must not be used for clinical decisions. Consult a qualified healthcare professional."
)

if not MODEL_PATH.exists():
    st.error(
        "No trained model found. First place your dataset in data/ and run "
        "`python train.py --data data/your_dataset.xlsx --target YOUR_TARGET_COLUMN`."
    )
    st.stop()

artifact = joblib.load(MODEL_PATH)
pipeline = artifact["pipeline"]
feature_columns = artifact["feature_columns"]
feature_dtypes = artifact["feature_dtypes"]
class_labels = artifact["class_labels"]

st.caption(f"Loaded model: {artifact['model_name']}")
st.write("Enter feature values below. Input fields are based on the training dataset.")

with st.form("prediction_form"):
    values = {}
    cols = st.columns(2)
    for i, feature in enumerate(feature_columns):
        dtype = feature_dtypes.get(feature, "object")
        with cols[i % 2]:
            if dtype in ("object", "category", "bool", "boolean"):
                values[feature] = st.text_input(feature, value="")
            else:
                values[feature] = st.number_input(feature, value=0.0)
    submitted = st.form_submit_button("Run demo prediction")

if submitted:
    input_df = pd.DataFrame([values], columns=feature_columns)
    try:
        prediction = int(pipeline.predict(input_df)[0])
        label = class_labels[prediction] if prediction < len(class_labels) else str(prediction)
        st.subheader("Model output")
        st.write(f"Predicted dataset class: **{label}**")
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(input_df)[0]
            st.write("Model class scores (not clinical probabilities):")
            score_df = pd.DataFrame({
                "Class": class_labels,
                "Model score": probabilities
            })
            st.dataframe(score_df, use_container_width=True)
    except Exception as exc:
        st.error(f"Could not generate a prediction: {exc}")
