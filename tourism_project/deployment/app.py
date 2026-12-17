import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Wellness Tourism Package Purchase Prediction
st.title("Wellness Tourism Purchase Prediction App")
st.write("This app predicts whether a customer is likely to purchase the newly introduced Wellness Tourism Package.")
st.write("Please enter the customer details below to run the prediction.")

# Collect user input matching training columns
Age = st.number_input("Age (customer's age in years)", min_value=18, max_value=100, value=35)
CityTier = st.selectbox("City Tier (1: Highly developed, 3: Less developed)", [1, 2, 3], index=0)
DurationOfPitch = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=120, value=15)
NumberOfPersonVisiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
NumberOfFollowups = st.number_input("Number of Follow-ups", min_value=0, max_value=20, value=3)
PreferredPropertyStar = st.selectbox("Preferred Property Star rating", [3.0, 4.0, 5.0], index=0)
NumberOfTrips = st.number_input("Number of Trips annually", min_value=1, max_value=30, value=2)
Passport = st.selectbox("Does the customer hold a valid Passport?", ["Yes", "No"])
PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
OwnCar = st.selectbox("Does the customer own a car?", ["Yes", "No"])
NumberOfChildrenVisiting = st.number_input("Number of Children Visiting (under age 5)", min_value=0, max_value=5, value=0)
MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=20000)

TypeofContact = st.selectbox("Type of Contact", ["Self Inquiry", "Company Invited"])
Occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
Gender = st.selectbox("Gender", ["Male", "Female"])
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
Designation = st.selectbox("Designation", ["Executive", "Senior Manager", "Manager", "AVP", "VP"])

# Map yes/no to 1/0
passport_val = 1 if Passport == "Yes" else 0
own_car_val = 1 if OwnCar == "Yes" else 0

# Create DataFrame
input_data = pd.DataFrame([{
    "Age": Age,
    "CityTier": CityTier,
    "DurationOfPitch": DurationOfPitch,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "PreferredPropertyStar": PreferredPropertyStar,
    "NumberOfTrips": NumberOfTrips,
    "Passport": passport_val,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "OwnCar": own_car_val,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "MonthlyIncome": MonthlyIncome,
    "TypeofContact": TypeofContact,
    "Occupation": Occupation,
    "Gender": Gender,
    "ProductPitched": ProductPitched,
    "MaritalStatus": MaritalStatus,
    "Designation": Designation
}])

# Set the classification threshold
classification_threshold = 0.45

# Predict button
if st.button("Predict"):
    try:
        prediction_proba = model.predict_proba(input_data)[0, 1]
        prediction = (prediction_proba >= classification_threshold).astype(int)
        result = "purchase the Wellness Tourism Package" if prediction == 1 else "NOT purchase the Wellness Tourism Package"
        st.success(f"Based on the information provided, the customer is likely to {result} (Probability: {prediction_proba:.2f}).")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
