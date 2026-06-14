import pandas as pd
import joblib

# Load dataset
df = pd.read_csv(r"C:\Users\91702\Desktop\New folder\titanic\Titanic-Dataset.csv")

# Fill missing values
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop unnecessary columns
df = df.drop(columns=['PassengerId','Name','Ticket','Cabin'])

# Encode categorical data
df['Sex'] = df['Sex'].map({'male':1,'female':0})
df['Embarked'] = df['Embarked'].map({'S':0,'C':1,'Q':2})

# Split data
from sklearn.model_selection import train_test_split

X = df.drop(columns='Survived')
y = df['Survived']

print("Feature order:", X.columns.tolist())

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)


# Accuracy
from sklearn.metrics import accuracy_score

y_pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
joblib.dump(model, "model.pkl")

print("Model saved successfully!")

prediction = model.predict([[3, 1, 22.0, 1, 0, 7.25, 0]])
print(prediction)
import streamlit as st
import numpy as np
import joblib   # ✅ ADD THIS

# सही model loading
model = joblib.load("model.pkl")

st.title("Titanic Prediction")

pclass = st.selectbox("Pclass", [1,2,3])
sex = st.selectbox("Sex", ["Male","Female"])
age = st.slider("Age", 1, 80, 25)
sibsp = st.slider("SibSp", 0, 5, 0)
parch = st.slider("Parch", 0, 5, 0)
fare = st.slider("Fare", 0, 500, 50)
embarked = st.selectbox("Embarked", ["S","C","Q"])

# encoding
sex = 1 if sex == "Male" else 0
embarked = {"S":0,"C":1,"Q":2}[embarked]

input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])

if st.button("Predict"):
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Survived")
    else:
        st.error("Not Survived")
import joblib
model = joblib.load("model.pkl")


