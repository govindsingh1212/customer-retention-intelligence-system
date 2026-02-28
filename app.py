import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Customer Retention Intelligence System", layout="wide")

st.title("🏦 Customer Retention Intelligence System")

# Load Data
import os

file_path = os.path.join(os.getcwd(), "European_Bank.csv.xlsx")
df = pd.read_excel(file_path)

# Sidebar Filters
st.sidebar.header("🔎 Strategic Filters")

geo_filter = st.sidebar.multiselect(
    "Geography",
    df['Geography'].unique(),
    default=df['Geography'].unique()
)

min_balance = st.sidebar.slider(
    "Minimum Balance",
    0,
    int(df['Balance'].max()),
    0
)

df = df[(df['Geography'].isin(geo_filter)) & (df['Balance'] >= min_balance)]

# =======================
# SECTION 1: KPI OVERVIEW
# =======================

st.header("📊 Strategic KPI Overview")

overall_churn = df['Exited'].mean() * 100
active_churn = df[df['IsActiveMember']==1]['Exited'].mean() * 100
inactive_churn = df[df['IsActiveMember']==0]['Exited'].mean() * 100

product_impact = (
    df[df['NumOfProducts']==1]['Exited'].mean() -
    df[df['NumOfProducts']==2]['Exited'].mean()
) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Overall Churn", f"{overall_churn:.2f}%")
col2.metric("Active Churn", f"{active_churn:.2f}%")
col3.metric("Inactive Churn", f"{inactive_churn:.2f}%")
col4.metric("Product Depth Impact", f"{product_impact:.2f}%")

st.divider()

# ==========================
# SECTION 2: ENGAGEMENT VIEW
# ==========================

st.header("🔵 Engagement Intelligence")

engagement_data = df.groupby('IsActiveMember')['Exited'].mean() * 100
st.bar_chart(engagement_data)

st.write("Insight: Engagement reduces churn by nearly 50%.")

st.divider()

# ==========================
# SECTION 3: PRODUCT VIEW
# ==========================

st.header("🟢 Product Utilization Analysis")

product_data = df.groupby('NumOfProducts')['Exited'].mean() * 100
st.bar_chart(product_data)

st.write("Insight: Customers with 2 products show strongest retention.")

st.divider()

# ==========================
# SECTION 4: PREMIUM RISK
# ==========================

st.header("💰 Premium Risk Monitor")

threshold = df['Balance'].quantile(0.75)

premium_risk = df[
    (df['Balance'] > threshold) &
    (df['IsActiveMember']==0)
]

st.write("Premium Balance Threshold:", round(threshold,2))
st.write("Premium Inactive Customers:", premium_risk.shape[0])
st.write("Churn Rate in Premium Inactive Segment:",
         round(premium_risk['Exited'].mean()*100,2), "%")

st.divider()

# ==========================
# SECTION 5: PREDICTIVE MODEL
# ==========================

st.header("🤖 Predictive Churn Model")

features = df[['CreditScore','Age','Tenure','Balance',
               'NumOfProducts','HasCrCard','IsActiveMember']]

target = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.3, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test) * 100

st.write("Model Accuracy:", round(accuracy,2), "%")

importance = pd.Series(model.coef_[0], index=features.columns)
st.bar_chart(importance.sort_values())

st.write("Insight: Variables with larger coefficients drive churn risk.")

st.divider()

# ==========================
# SECTION 6: EXECUTIVE SUMMARY
# ==========================

st.header("📌 Executive Decision Panel")

if overall_churn > 25:
    st.error("Critical churn detected. Immediate intervention required.")
elif overall_churn > 20:
    st.warning("Churn above strategic threshold. Engagement campaign recommended.")
else:
    st.success("Churn under control. Focus on premium optimization.")

st.write("""
Recommended Actions:
• Target inactive single-product customers
• Cross-sell second product aggressively
• Monitor high-balance inactive accounts
• Deploy predictive risk scoring
""")