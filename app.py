import streamlit as st
import numpy as np
import joblib

@st.cache_resource
def load_assets():
    model = joblib.load("fraud_detection_model.pkl")
    return model

model = load_assets()

#App UI
st.set_page_config(page_title="Fraud Guard", page_icon="💳")
st.title("💳 Credit Card Fraud Detection")
