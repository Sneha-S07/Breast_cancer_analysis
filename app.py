import streamlit as st
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(page_title="Breast Cancer Classifier", layout="wide")

# Title and Description
st.title("🩺 Breast Cancer Diagnostic Tool")
st.markdown("""
This app predicts if a tumor is **Malignant** or **Benign** using a Random Forest Classifier trained on the Wisconsin Breast Cancer Dataset.
""")

# Load and prepare data
@st.cache_resource
def load_and_train_model():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, data.feature_names, data.target_names, acc

model, feature_names, target_names, accuracy = load_and_train_model()

# Sidebar for User Inputs
st.sidebar.header("Patient Feature Inputs")
def user_input_features():
    inputs = {}
    # Creating sliders for the first 5 most important features for simplicity
    for feature in feature_names[:5]:
        inputs[feature] = st.sidebar.slider(f"Input {feature}", 0.0, 30.0, 15.0)
    
    # Fill the rest with mean values for a valid prediction
    for feature in feature_names[5:]:
        inputs[feature] = 10.0 
    
    return pd.DataFrame([inputs])

input_df = user_input_features()

# Display Main Interface
col1, col2 = st.columns(2)

with col1:
    st.subheader("Model Information")
    st.write(f"**Algorithm:** Random Forest Classifier")
    st.write(f"**Test Accuracy:** {accuracy * 100:.2f}%")
    st.write("Current Input Values:")
    st.dataframe(input_df.iloc[:, :5]) # Show only first 5 for neatness

with col2:
    st.subheader("Prediction Result")
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)
    
    result = target_names[prediction[0]].upper()
    
    if result == "MALIGNANT":
        st.error(f"Prediction: **{result}**")
    else:
        st.success(f"Prediction: **{result}**")
        
    st.write(f"Confidence: **{prediction_proba[0][prediction[0]] * 100:.2f}%**")

st.info("**Disclaimer:** This is a machine learning tool for educational purposes only and should not be used for actual medical diagnosis.")