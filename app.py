from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Alzheimer's prediction", layout="wide")

FOLDER = Path(__file__).parent
MODEL_FILES = ["alzheimers_gb_final_model.joblib", "alzheimers_final_model.joblib"]


@st.cache_resource
def load_model():
    for name in MODEL_FILES:
        if (FOLDER / name).exists():
            return joblib.load(FOLDER / name)
    return None


artifact = load_model()
if artifact is None:
    st.error("Model file not found. Copy your .joblib file into the same folder as app.py.")
    st.stop()

st.title("Alzheimer's disease prediction")
st.warning("Student learning project. This is not a medical diagnosis.")


def number(col, label, low, high, default):
    return col.number_input(label, min_value=low, max_value=high, value=default)


def choose(col, label, options):
    return col.selectbox(label, range(len(options)), format_func=lambda i: options[i])


def yes_no(col, label):
    return choose(col, label, ["No", "Yes"])


v = {}
with st.form("patient"):
    st.subheader("Personal details and lifestyle")
    a, b, c = st.columns(3)
    v["Age"] = number(a, "Age", 60, 90, 75)
    v["Gender"] = choose(b, "Gender", ["Male", "Female"])
    v["Ethnicity"] = choose(c, "Ethnicity", ["Caucasian", "African American", "Asian", "Other"])
    v["EducationLevel"] = choose(a, "Education", ["None", "High school", "Bachelor's", "Higher"])
    v["BMI"] = number(b, "BMI", 15.0, 40.0, 25.0)
    v["Smoking"] = yes_no(c, "Smoking")
    v["AlcoholConsumption"] = number(a, "Alcohol (units per week)", 0.0, 20.0, 5.0)
    v["PhysicalActivity"] = number(b, "Physical activity (hours per week)", 0.0, 10.0, 5.0)
    v["DietQuality"] = number(c, "Diet quality (0-10)", 0.0, 10.0, 5.0)
    v["SleepQuality"] = number(a, "Sleep quality (4-10)", 4.0, 10.0, 7.0)

    st.subheader("Medical history")
    a, b, c = st.columns(3)
    history = {
        "FamilyHistoryAlzheimers": "Family history of Alzheimer's",
        "CardiovascularDisease": "Cardiovascular disease",
        "Diabetes": "Diabetes",
        "Depression": "Depression",
        "HeadInjury": "Head injury",
        "Hypertension": "Hypertension",
    }
    for i, (key, label) in enumerate(history.items()):
        v[key] = yes_no([a, b, c][i % 3], label)

    st.subheader("Clinical measurements")
    a, b, c = st.columns(3)
    v["SystolicBP"] = number(a, "Systolic BP", 90, 180, 120)
    v["DiastolicBP"] = number(b, "Diastolic BP", 60, 120, 80)
    v["CholesterolTotal"] = number(c, "Total cholesterol", 150.0, 300.0, 200.0)
    v["CholesterolLDL"] = number(a, "LDL cholesterol", 50.0, 200.0, 120.0)
    v["CholesterolHDL"] = number(b, "HDL cholesterol", 20.0, 100.0, 60.0)
    v["CholesterolTriglycerides"] = number(c, "Triglycerides", 50.0, 400.0, 200.0)

    st.subheader("Cognitive assessment and symptoms")
    a, b, c = st.columns(3)
    v["MMSE"] = number(a, "MMSE score (0-30)", 0.0, 30.0, 20.0)
    v["FunctionalAssessment"] = number(b, "Functional assessment (0-10)", 0.0, 10.0, 5.0)
    v["ADL"] = number(c, "Daily living score, ADL (0-10)", 0.0, 10.0, 5.0)
    symptoms = {
        "MemoryComplaints": "Memory complaints",
        "BehavioralProblems": "Behavioural problems",
        "Confusion": "Confusion",
        "Disorientation": "Disorientation",
        "PersonalityChanges": "Personality changes",
        "DifficultyCompletingTasks": "Difficulty completing tasks",
        "Forgetfulness": "Forgetfulness",
    }
    for i, (key, label) in enumerate(symptoms.items()):
        v[key] = yes_no([a, b, c][i % 3], label)

    submitted = st.form_submit_button("Predict")

if submitted:
    try:
        # Build one row in the exact column order used in training
        row = {}
        for feature in artifact["features"]:
            if feature.startswith(("Gender_", "Ethnicity_")):
                column, code = feature.split("_")
                row[feature] = int(v[column] == int(code))
            else:
                row[feature] = v[feature]
        data = pd.DataFrame([row], columns=artifact["features"])

        probability = artifact["model"].predict_proba(data)[0, 1]
        threshold = artifact["threshold"]

        st.metric("Model probability", f"{probability:.1%}")
        if probability >= threshold:
            st.error("Prediction: Alzheimer's likely")
        else:
            st.success("Prediction: Alzheimer's not likely")
        st.caption(f"Decision threshold: {threshold:.2f}")
    except Exception as error:
        st.exception(error)
