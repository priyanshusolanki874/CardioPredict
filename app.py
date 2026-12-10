
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# 1. Load Saved Models
# --------------------------------

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

# --------------------------------
# 2. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="CardioPredict",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ CardioPredict")
st.subheader("Heart Disease Prediction System")

st.write(
    "Enter patient health information to predict "
    "the likelihood of heart disease using Machine Learning."
)

st.divider()

# --------------------------------
# 3. Patient Information
# --------------------------------

st.header("🩺 Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.slider("Age", 18, 100, 45)

    resting_bp = st.slider(
        "Resting Blood Pressure (mmHg)",
        0, 250, 120
    )

    cholesterol = st.slider(
        "Cholesterol (mg/dL)",
        0, 600, 200
    )

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar",
        [0, 1],
        format_func=lambda x: "High (1)" if x == 1 else "Normal (0)"
    )

with col2:
    max_hr = st.slider(
        "Maximum Heart Rate",
        0, 250, 150
    )

    oldpeak = st.slider(
        "Oldpeak",
        -3.0, 10.0, 0.0, 0.1
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"]
    )

with col3:
    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )

    exercise_angina = st.selectbox(
        "Exercise Angina",
        ["Yes", "No"]
    )

    st_slope = st.selectbox(
        "ST Slope",
        ["Flat", "Up", "Down"]
    )

st.divider()

# --------------------------------
# 4. Prediction
# --------------------------------

if st.button(
    "🔍 Predict Heart Disease Risk",
    use_container_width=True
):

    input_data = {

        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,

        'Sex_M': int(sex == "Male"),

        'ChestPainType_ATA': int(chest_pain == "ATA"),
        'ChestPainType_NAP': int(chest_pain == "NAP"),
        'ChestPainType_TA': int(chest_pain == "TA"),

        'RestingECG_Normal': int(resting_ecg == "Normal"),
        'RestingECG_ST': int(resting_ecg == "ST"),

        'ExerciseAngina_Y': int(exercise_angina == "Yes"),

        'ST_Slope_Flat': int(st_slope == "Flat"),
        'ST_Slope_Up': int(st_slope == "Up")
    }

    # Create DataFrame
    input_df = pd.DataFrame([input_data])

    # Match training feature names and order
    input_df = input_df.reindex(
        columns=columns,
        fill_value=0
    )

    # Scale only the columns used when fitting the scaler
    if hasattr(scaler, "feature_names_in_"):

        scaled_columns = scaler.feature_names_in_.tolist()

    else:
        # Fallback if scaler was fitted without DataFrame names
        scaled_columns = [
            'Age',
            'RestingBP',
            'Cholesterol',
            'MaxHR',
            'Oldpeak'
        ]

    # Check that all scaler features exist
    missing_columns = [
        col for col in scaled_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        st.error(f"Missing scaler columns: {missing_columns}")

    else:

        # Apply scaling
        input_df[scaled_columns] = scaler.transform(
            input_df[scaled_columns]
        )

        # Prediction
        prediction = model.predict(input_df)

        st.subheader("📊 Prediction Result")

        if prediction[0] == 1:

            st.error(
                "⚠️ Model predicts a higher likelihood "
                "of heart disease."
            )

        else:

            st.success(
                "✅ Model predicts a lower likelihood "
                "of heart disease."
            )

        st.warning(
            "This is an experimental machine learning prediction, "
            "not a medical diagnosis. Please consult a qualified "
            "healthcare professional."
        )
