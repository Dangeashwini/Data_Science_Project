import streamlit as st
import numpy as np
import pickle

# Load trained models

model = pickle.load(open('knn_model.pkl','rb'))
le_dept = pickle.load(open('le_dept.pkl','rb'))
le_gender = pickle.load(open('le_gender.pkl','rb'))


# Streamlit UI

st.title("Student Depression Prediction")
st.write("Enter the student details to predict the depression.")

# User Inputs
age = st.number_input("Age", min_value=10, max_value=100, value=20)
gender = st.selectbox("Gender", ["Male", "Female"])
dept = st.selectbox("Department", ["Medical", "Arts", "Engineering", "Science"])
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=8.0, step=0.01)
sleep_dur = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.1)
study_hr = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=4.0, step=0.1)
social_media_hr = st.number_input("Social Media Hours", min_value=0.0, max_value=24.0, value=2.0, step=0.1)
physical_activity = st.number_input("Physical Activity (hrs/week)", min_value=0, max_value=50, value=3)
stress_level = st.number_input("Stress Level (1-10)", min_value=1, max_value=10, value=5)

# ------------------------
# Predict Button
# ------------------------
if st.button("Predict"):
    # Encode categorical data
    dept = le_dept.transform([dept])[0]
    gender = le_gender.transform([gender])[0]

    # Create input array
    sample = np.array([[age, gender, dept, cgpa, sleep_dur, study_hr, social_media_hr, physical_activity, stress_level]])

    # Predict
    pred = model.predict(sample)[0]

    # Show result
    if pred == 1:
        st.warning("Student may be Depressed")
    else:
        st.success("Student is Not Depressed")