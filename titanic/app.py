import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model.pkl")

st.set_page_config(page_title="Titanic App", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction")

# Inputs
pclass = st.selectbox("Pclass", [1,2,3])
sex = st.selectbox("Sex", ["Male","Female"])
age = st.slider("Age", 1, 80, 25)
sibsp = st.slider("SibSp", 0, 5, 0)
parch = st.slider("Parch", 0, 5, 0)
fare = st.slider("Fare", 0, 500, 50)
embarked = st.selectbox("Embarked", ["S","C","Q"])

# Encoding
sex = 1 if sex == "Male" else 0
embarked = {"S":0,"C":1,"Q":2}[embarked]

# Input
input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])

if st.button("Predict"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("🎉 Survived")
    else:
        st.error("❌ Not Survived")