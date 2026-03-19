import streamlit as st
import numpy as np
import joblib

@st.cache_resource
def load_assets():
    model = joblib.load("fraud_detection_model.pkl")
    return model

model = load_assets()
