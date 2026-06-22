import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Churn Predictor", layout="wide")

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset
df = pd.read_csv("data/customers.csv")

# Title
st.title("📊 Salesforce Customer Churn Predictor")

# =========================
# 📈 ANALYTICS SECTION
# =========================
st.subheader("📊 Dataset Overview")

col1, col2 = st.columns(2)

with col1:
    st.write("Total Customers:", len(df))

with col2:
    st.write("Churn Count:", int(df["churn"].sum()))

st.subheader("📉 Churn Distribution")

fig, ax = plt.subplots()
df["churn"].value_counts().plot(kind="bar", ax=ax)

ax.set_xticklabels(["Not Churn", "Churn"], rotation=0)

st.pyplot(fig)

# =========================
# 🎯 PREDICTION SECTION
# =========================
st.subheader("🧾 Customer Prediction")

col1, col2 = st.columns(2)

with col1:
    st.header("Customer Inputs")

    tenure = st.number_input("Tenure (months)", 0, 100)
    support_tickets = st.number_input("Support Tickets", 0, 50)
    monthly_charges = st.number_input("Monthly Charges", 0, 500)

    predict_btn = st.button("Predict Churn")

with col2:
    st.header("Result Panel")

    if predict_btn:

        input_data = np.array([[tenure, support_tickets, monthly_charges]])

        prediction = model.predict(input_data)
        prediction_proba = model.predict_proba(input_data)

        churn_prob = prediction_proba[0][1] * 100
        no_churn_prob = prediction_proba[0][0] * 100

        # Result
        if prediction[0] == 1:
            st.error("⚠️ Customer WILL churn")
        else:
            st.success("✅ Customer will NOT churn")

        # Risk Level
        if churn_prob < 40:
            risk = "🟢 LOW RISK"
        elif churn_prob < 70:
            risk = "🟡 MEDIUM RISK"
        else:
            risk = "🔴 HIGH RISK"

        st.write("## ⚠️ Risk Level")
        st.subheader(risk)

        # Confidence
        st.write("## 📊 Confidence Score")
        st.write(f"🔥 Churn Probability: {churn_prob:.2f}%")
        st.write(f"🟢 Not Churn Probability: {no_churn_prob:.2f}%")

        # =========================
        # 🧠 AI INSIGHTS
        # =========================
        st.write("## 🧠 AI Insights")

        insights = []

        if support_tickets > 5:
            insights.append("⚠️ High support tickets increase churn risk")

        if monthly_charges > 300:
            insights.append("💰 High monthly charges may lead to churn")

        if tenure < 12:
            insights.append("⏳ New customers are more likely to churn")

        if len(insights) == 0:
            st.success("👍 No major risk factors detected")
        else:
            for i in insights:
                st.write(i)

    else:
        st.info("Enter customer details and click Predict")