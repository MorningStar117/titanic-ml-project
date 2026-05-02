import os
import streamlit as st
import joblib
import pandas as pd

# Get project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Correct folder name: models
model_path = os.path.join(BASE_DIR, "models", "titanic_model.pkl")

# Load trained model
model = joblib.load(model_path)

st.title("Titanic Survival Predictor")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Gender", ["male", "female"])
age = st.slider("Age", 1, 80)
fare = st.number_input("Fare")
sibsp = st.number_input("Siblings/Spouse", min_value=0)
parch = st.number_input("Parents/Children", min_value=0)

# Feature engineering
sex_value = 1 if sex == "female" else 0
family_size = sibsp + parch
is_alone = 1 if family_size == 0 else 0

# Prediction
if st.button("Predict"):
    input_data = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex_value,
        "Age": age,
        "Fare": fare,
        "SibSp": sibsp,
        "Parch": parch,
        "FamilySize": family_size,
        "IsAlone": is_alone,
        "Embarked_Q": 0,
        "Embarked_S": 1
    }])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Passenger likely survived!")
    else:
        st.error("Passenger likely did not survive.")