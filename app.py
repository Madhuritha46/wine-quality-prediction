import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f5f5;
}

h1 {
    color: #8B0000;
}
</style>
""", unsafe_allow_html=True)

# Load model
model = joblib.load("model.pkl")

# Title
st.title("🍷 Wine Quality Prediction System")

st.write("Predict wine quality using Machine Learning.")

# Sidebar
st.sidebar.header("Wine Parameters")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 0.0, 20.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.0, 2.0, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar", 0.0, 15.0, 1.9)
chlorides = st.sidebar.slider("Chlorides", 0.0, 1.0, 0.07)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 0.0, 100.0, 11.0)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 0.0, 300.0, 34.0)
density = st.sidebar.slider("Density", 0.9900, 1.0050, 0.9978)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.51)
sulphates = st.sidebar.slider("Sulphates", 0.0, 2.0, 0.56)
alcohol = st.sidebar.slider("Alcohol", 0.0, 20.0, 9.4)

# Input dataframe
features = pd.DataFrame({
    'fixed acidity': [fixed_acidity],
    'volatile acidity': [volatile_acidity],
    'citric acid': [citric_acid],
    'residual sugar': [residual_sugar],
    'chlorides': [chlorides],
    'free sulfur dioxide': [free_sulfur_dioxide],
    'total sulfur dioxide': [total_sulfur_dioxide],
    'density': [density],
    'pH': [pH],
    'sulphates': [sulphates],
    'alcohol': [alcohol]
})

# Show inputs
st.subheader("Input Parameters")
st.write(features)

# Prediction
if st.button("Predict Wine Quality"):

    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("✅ Good Quality Wine")
    else:
        st.error("❌ Bad Quality Wine")