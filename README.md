# Telco Customer Churn Risk Predictor

An end-to-end machine learning web application built with **Python**, **Scikit-Learn**, **Plotly**, and **Streamlit** to predict telecom customer churn probability and explain key risk drivers in real time.

## Key Highlights
- **Model Performance:** Trained a `GradientBoostingClassifier` pipeline achieving **80% accuracy** and **0.837 ROC-AUC** on the Telco Customer Churn dataset (7,043 customer records).
- **Real-Time Explainability:** Computes per-customer feature contributions against baseline median/mode profiles to highlight exact retention risk factors (month-to-month contracts, short tenure, monthly/total charges).
- **Interactive Dashboard:** Built a responsive Streamlit interface with instant what-if simulation across billing, contract, and service tiers.

## Tech Stack
- **ML & Data:** Python, Pandas, NumPy, Scikit-Learn, Joblib
- **Frontend & Visualization:** Streamlit, Plotly