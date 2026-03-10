# 🚀 AI Duo: Career Optimizer & Flight Risk Predictor

Welcome to **AI Duo**, a user-friendly Streamlit dashboard that demonstrates how two distinct data science pipelines can work together to solve real-world problems. Whether youre matching resumes to job descriptions or estimating flight delay risks, this project bundles advanced NLP and machine learning into a single, interactive application.

---

## 📊 High-Level Overview
This repository contains two main modules:

1. **Resume Matcher** – An NLP-driven tool that compares applicant resumes to job descriptions and highlights skill gaps.
2. **Flight Delay Predictor** – An XGBoost-based classifier that predicts whether a scheduled flight is likely to be late.

Both modules run under one Streamlit interface (`app.py`), making it easy to experiment with different inputs and see results instantly.

---

## 🧠 Whats Under the Hood
### 🔍 Resume Matcher (NLP)
* **Input Format:** Accepts PDF resumes and plain text job descriptions.
* **PDF Parsing:** Extracts text using `PyPDF2`, with fallbacks for corrupted documents.
* **Feature Extraction:** Uses `TfidfVectorizer` with 1- and 2-gram tokens to surface technical terms and phrases.
* **Similarity Calculation:** Computes cosine similarity between the resume and job description vectors.
* **Skill Gap Report:** Lists keywords present in the JD but missing in the resume, giving candidates actionable feedback.

### ✈️ Flight Delay Predictor (Machine Learning)
* **Source Data:** 582,425 rows from the Kaggle flight delay dataset (20181923).
* **Model:** XGBoost classifier trained on 754 engineered features.
* **Input Mapping:** Converts 5 user-selected attributes (e.g. airline, origin airport) into the 754-dimensional feature space via `model_columns.pkl`.
* **Prediction Output:** Probability and binary verdict (On-time vs. Delayed) with confidence score.

---

## 📈 Challenges & Solutions
* **Feature Alignment:** Handled mismatches between Colab training data and local machine columns by preserving column metadata in `model_columns.pkl`.
* **Environment Portability:** Adjusted file paths and serialization logic for the E: drive environment used in deployment.
* **NLP Noise Reduction:** Tuned stop-word lists to minimize the impact of common words on similarity scores.

---

## 🛠️ Getting Started
1. **Clone or download** this repository to your local machine.
2. **Install dependencies** via pip:
```bash
pip install streamlit xgboost scikit-learn pypdf2 joblib pandas numpy
```
3. **Verify required files** are in the project root:
   * `app.py` – main dashboard script
   * `flight_delay_model.pkl` – serialized XGBoost model
   * `model_columns.pkl` – column mapping for the flight predictor
4. **Run the dashboard**:
```bash
streamlit run app.py
```
5. **Interact with the UI** in your browser and try both modules.

---

## 📂 Repository Structure
```
.
├─ app.py                  # Streamlit dashboard logic
├─ requirements.txt        # Python dependencies
├─ 01_Resume_Matcher/      # NLP pipeline and data
├─ 02_Flight_Delay_Predictor/ # ML pipeline and data
└─ readme.md              # This file
```

---

## � Research & Model Training
The machine learning portion of this project was developed and cross‑validated in a cloud environment to take advantage of GPU acceleration.

* **Training Notebook:** [View my Google Colab Notebook](https://colab.research.google.com/drive/1XuBMX12cbewgiVOz2dHJJ2gMw1WCEv_4?usp=sharing)
* **Dataset:** [Flight Delay Dataset 2018-2024](https://www.kaggle.com/datasets/shubhamsingh42/flight-delay-dataset-2018-2024)

Within the notebook you can explore the end-to-end pipeline, including:

* Handling 580,000+ rows of flight data.
* One‑hot encoding for 754 unique features.
* Model evaluation using confusion matrices and feature‑importance plots.

---

## �🙋‍♂️ Author & Contact
**Nikunj Vivek Garg** – Capstone 2026
