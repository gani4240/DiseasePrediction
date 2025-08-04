import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

clf = joblib.load("disease_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
symptom_columns = joblib.load("symptom_columns.pkl")

df = pd.read_csv("dataset.csv")
df.columns = df.columns.str.strip()  
df['Disease'] = df['Disease'].astype(str).str.lower() 

medicine_column = df.columns[-1]  
df['Medicine'] = df[medicine_column] 

st.set_page_config(page_title="AI Disease Assistant", layout="centered")
st.title("AI-Based Disease Prediction System")

def generate_bar_chart(labels, values):
    fig, ax = plt.subplots()
    bars = ax.barh(labels, values, color='lightblue')
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Confidence (%)")
    ax.set_title("Predicted Disease Confidence")
    
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height()/2, f"{value:.1f}%", va='center')

    plt.tight_layout()
    return fig

def predict_disease(selected_symptoms):
    if len(selected_symptoms) < 3:
        return []

    selected_set = set(selected_symptoms)
    exact_matches = []

    for _, row in df.iterrows():
        disease_symptoms = set()
        for col in symptom_columns:
            if row[col] == 1:
                disease_symptoms.add(col)
        match_count = len(selected_set.intersection(disease_symptoms))

        if len(disease_symptoms) == 4:
            if match_count == 4:
                disease = row['Disease']
                medicine = row['Medicine']  
                exact_matches.append((disease.capitalize(), medicine, 1.0))
            elif match_count == 3:
                disease = row['Disease']
                medicine = row['Medicine'] 
                exact_matches.append((disease.capitalize(), medicine, 0.75))

    if exact_matches:
        return exact_matches[:5]

    selected_vector = [1 if s in selected_symptoms else 0 for s in symptom_columns]
    probs = clf.predict_proba([selected_vector])[0]
    top_indices = np.argsort(probs)[::-1][:5]
    predicted = []
    for idx in top_indices:
        disease = label_encoder.inverse_transform([idx])[0]
        prob = probs[idx]
        medicine = df[df['Disease'] == disease.lower()]['Medicine'].values[0] 
        predicted.append((disease.capitalize(), medicine, prob * 100)) 
    return predicted

def heart_test(bp, chol):
    if bp > 140 and chol > 240:
        return "High Risk"
    elif bp > 130:
        return "Moderate Risk"
    else:
        return "Low Risk"

def diabetes_test(glucose, bmi):
    if glucose > 140 and bmi > 30:
        return "High Risk"
    elif glucose > 120:
        return "Moderate Risk"
    else:
        return "Low Risk"

def hypertension_test(bp, weight):
    if bp > 140 or weight > 90:
        return "High Risk"
    elif bp > 130:
        return "Moderate Risk"
    else:
        return "Low Risk"

tabs = st.tabs(["Disease from Symptoms", "Heart Disease Test", "Diabetes Test", "Hypertension Test"])

with tabs[0]:
    st.subheader("Predict Disease Based on Symptoms")
    selected_symptoms = st.multiselect("Select your symptoms:", symptom_columns)

    if st.button("Predict Disease"):
        results = predict_disease(selected_symptoms)
        if results:
            st.success("Possible Diseases Detected:")
            labels, values = [], []
            for disease, medicine, prob in results:
                st.write(f"**{disease}**")
                st.write(f"Recommended Medicines: {medicine}")
                st.markdown("---")
                labels.append(disease)
                values.append(prob) 
            st.pyplot(fig=generate_bar_chart(labels, values))
        else:
            st.warning("Please select at least 3 symptoms.")

with tabs[1]:
    st.subheader("Heart Disease Test")
    bp = st.slider("Blood Pressure (mm Hg)", 90, 200, 120)
    chol = st.slider("Cholesterol (mg/dL)", 100, 400, 200)
    if st.button("Check Heart Risk"):
        result = heart_test(bp, chol)
        st.info(f"Heart Disease Risk Level: **{result}**")

with tabs[2]:
    st.subheader("Diabetes Test")
    glucose = st.slider("Glucose Level (mg/dL)", 70, 200, 100)
    bmi = st.slider("BMI", 10.0, 45.0, 25.0)
    if st.button("Check Diabetes Risk"):
        result = diabetes_test(glucose, bmi)
        st.info(f"Diabetes Risk Level: **{result}**")

with tabs[3]:
    st.subheader("Hypertension Test")
    bp = st.slider("Systolic BP (mm Hg)", 90, 200, 120)
    weight = st.slider("Weight (kg)", 30, 150, 70)
    if st.button("Check Hypertension Risk"):
        result = hypertension_test(bp, weight)
        st.info(f"Hypertension Risk Level: **{result}**")
