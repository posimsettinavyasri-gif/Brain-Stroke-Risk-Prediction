import streamlit as st
import joblib
from utils import preprocess_input

model = joblib.load("saved_model/stroke_risk_model.pkl")

st.title("Stroke Risk Prediction System")
st.write("Predict the risk of stroke using patient historical data")

st.sidebar.header("Patient Details")
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
age = st.sidebar.number_input("Age", min_value=5, max_value=120)
hypertension = st.sidebar.selectbox("Hypertension", [0, 1])
heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1])
ever_married = st.sidebar.selectbox("Ever Married", ["Yes", "No"])
work_type = st.sidebar.selectbox("Work Type", ["Private","Self-employed","Govt_job","Never_worked"])
residence_type = st.sidebar.selectbox("Residence Type", ["Urban","Rural"])
avg_glucose_level = st.sidebar.number_input("Average Glucose Level", min_value=50.0, max_value=300.0)
bmi = st.sidebar.number_input("BMI", min_value=10.0, max_value=60.0)
smoking_status = st.sidebar.selectbox("Smoking Status", ["smokes","never smoked","formerly smoked"])

if st.sidebar.button("Predict Stroke Risk"):
    patient_data = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status
    }

    processed = preprocess_input(patient_data)
    risk = model.predict(processed)[0]
    prob = model.predict_proba(processed)[0][1] * 100

    st.subheader("Prediction Result")
    rule_triggered = None

    # --- Rule 1: Smoking overrides ---
    if smoking_status == "smokes":
        st.error("⚠️ High Stroke Risk (Smoking)")
        rule_triggered = "Medical rule: Smoker"
    elif smoking_status == "formerly smoked":
        st.warning("✅ Moderate Stroke Risk (Former Smoker)")
        rule_triggered = "Medical rule: Former smoker"
    elif smoking_status == "never smoked":
        st.success("✅ Low Stroke Risk (Never Smoked)")
        rule_triggered = "Medical rule: Never smoked"
    else:
        # --- Rule 2: Hypertension/Heart Disease ---
        if hypertension == 1 or heart_disease == 1:
            if avg_glucose_level >= 225 or bmi >= 25:
                st.error("⚠️ High Stroke Risk (Chronic condition + high glucose/BMI)")
                rule_triggered = "Medical rule: Hypertension/Heart disease + high glucose/BMI"
            else:
                st.warning("⚠️ Moderate Stroke Risk (Chronic condition present)")
                rule_triggered = "Medical rule: Hypertension/Heart disease"
        else:
            # --- Rule 3: Age consideration ---
            if age < 40 and avg_glucose_level < 200 and bmi < 25:
                st.success("✅ Low Stroke Risk (Young + no risk factors)")
                rule_triggered = "Age-based override"
            else:
                # fallback to model
                if risk == 1:
                    st.error("⚠️ High Stroke Risk (Model Prediction)")
                    rule_triggered = "Machine learning model"
                else:
                    st.success("✅ Low Stroke Risk (Model Prediction)")
                    rule_triggered = "Machine learning model"

    st.write(f"**Probability of Stroke (model):** {prob:.2f}%")
    st.info(f"**Decision Explanation:** {rule_triggered}")

    summary_data = {
        "Gender": [gender],
        "Age": [age],
        "Hypertension": [hypertension],
        "Heart Disease": [heart_disease],
        "Glucose Level": [avg_glucose_level],
        "BMI": [bmi],
        "Smoking Status": [smoking_status]
    }
    st.table(summary_data)
    st.error("**Note: This prediction is based on machine learning model analysis and should not replace medical advice.**")
