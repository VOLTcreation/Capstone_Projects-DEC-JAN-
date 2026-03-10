import streamlit as st
import PyPDF2
import pandas as pd
import numpy as np
import joblib
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. SETUP & PATHS ---
st.set_page_config(page_title="AI Capstone Portfolio", layout="wide", page_icon="🚀")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- 2. ASSET LOADING ---
@st.cache_resource
def load_assets():
    try:
        # These must be in your project folder on E: drive
        model = joblib.load(os.path.join(BASE_DIR, "flight_delay_model.pkl"))
        model_columns = joblib.load(os.path.join(BASE_DIR, "model_columns.pkl"))
        return model, model_columns
    except Exception as e:
        st.sidebar.error(f"Error loading model files: {e}")
        return None, None

model, model_columns = load_assets()

# --- 3. UTILITIES ---
def extract_text_from_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = " ".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
        return text
    except Exception as e:
        st.error(f"PDF Error: {e}")
        return ""

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\W+', ' ', text.lower())
    return text.strip()

# --- 4. RESUME MATCHER PAGE ---
def resume_matcher_page():
    st.title("📄 AI Resume Matcher & Optimizer")
    col1, col2 = st.columns(2)
    with col1:
        jd_text = st.text_area("Paste Job Description:", height=300)
    with col2:
        uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

    if st.button("🚀 Run AI Analysis") and jd_text and uploaded_file:
        with st.spinner("Analyzing..."):
            resume_raw = extract_text_from_pdf(uploaded_file)
            resume_clean = clean_text(resume_raw)
            jd_clean = clean_text(jd_text)
            
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf = vectorizer.fit_transform([jd_clean, resume_clean])
            score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            
            jd_words = set(jd_clean.split())
            res_words = set(resume_clean.split())
            missing = [w for w in jd_words if w not in res_words and len(w) > 3]

            st.metric("ATS Match Score", f"{round(score * 100, 2)}%")
            if missing:
                st.subheader("💡 Missing Keywords")
                st.write(", ".join(missing[:15]))
            if score > 0.75: st.balloons()

# --- 5. FLIGHT PREDICTOR PAGE (WITH SENSITIVITY FIX) ---
def flight_predictor_page():
    st.title("✈️ Flight Delay Risk Predictor")
    
    if model is None or model_columns is None:
        st.error("Model or Column files missing. Please check your E: drive folder.")
        return

    # Debugging tool for the sidebar to see exact feature names
    with st.expander("🛠️ Debug: View Model Features"):
        st.write("First 10 columns in Brain:", model_columns[:10])

    with st.form("flight_form"):
        col1, col2 = st.columns(2)
        with col1:
            month = st.selectbox("Month", range(1, 13))
            day = st.selectbox("Day of Week (1=Mon)", range(1, 8))
            hour = st.slider("Departure Hour", 0, 23, 12)
        with col2:
            airline = st.text_input("Airline Code (DL, UA, etc.)", "DL").upper().strip()
            origin = st.text_input("Origin (JFK, ATL, etc.)", "ATL").upper().strip()
            dest = st.text_input("Dest (LAX, ORD, etc.)", "LAX").upper().strip()
            distance = st.number_input("Distance", value=500)
        
        predict_btn = st.form_submit_button("Analyze Delay Risk")

    if predict_btn:
        # Create a blank slate of 754 columns
        input_df = pd.DataFrame(0, index=[0], columns=model_columns)
        
        # Map numerical inputs
        if 'Month' in model_columns: input_df['Month'] = month
        if 'DayOfWeek' in model_columns: input_df['DayOfWeek'] = day
        if 'CRSDepHour' in model_columns: input_df['CRSDepHour'] = hour
        if 'Distance' in model_columns: input_df['Distance'] = distance
        
        # Map Categorical inputs with prefixes
        airline_col = f"Marketing_Airline_Network_{airline}"
        origin_col = f"Origin_{origin}"
        dest_col = f"Dest_{dest}"
        
        active_features = []
        for col in [airline_col, origin_col, dest_col]:
            if col in model_columns:
                input_df[col] = 1
                active_features.append(col)
        
        # SENSITIVITY CHECK: Show the user if the inputs were actually recognized
        if not active_features:
            st.warning(f"⚠️ Model does not recognize {airline}, {origin}, or {dest}. Results will stay static.")
        else:
            st.success(f"✅ Active Features: {', '.join(active_features)}")

        # Execute Prediction
        with st.spinner("Calculating probability..."):
            prob = model.predict_proba(input_df)[0][1]
            
        st.subheader(f"Calculated Delay Risk: {prob:.4%}") # Use 4 decimals to see tiny shifts

# --- 6. NAVIGATION ---
st.sidebar.title("Capstone Portfolio")
selection = st.sidebar.radio("Navigate:", ["Resume Matcher (NLP)", "Flight Predictor (ML)"])

if selection == "Resume Matcher (NLP)":
    resume_matcher_page()
else:
    flight_predictor_page()