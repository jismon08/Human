import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)

# -----------------------------
# APP HEADER
# -----------------------------
st.markdown("""
<div style="text-align:center;">
<h1>🎓 Student Performance AI</h1>
<h4>Explainable, Human-Centered Prediction System</h4>
<p>Enter student details → Get prediction → Understand why → Improve performance</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("student_exam_data.csv")

data = load_data()

# -----------------------------
# TRAIN MODEL
# -----------------------------
X = data.drop("final_score", axis=1)
y = data["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# SIDEBAR — INPUT PANEL
# -----------------------------
st.sidebar.title("📥 Student Profile")
st.sidebar.write("Move the sliders and see real-time predictions!")

study_hours = st.sidebar.slider("📘 Study Hours / Day", 0, 12, 5)
attendance = st.sidebar.slider("🏫 Attendance (%)", 0, 100, 80)
assignments = st.sidebar.slider("📝 Assignment Score (%)", 0, 100, 70)
previous_score = st.sidebar.slider("📊 Previous Exam Score", 0, 100, 65)
sleep_hours = st.sidebar.slider("😴 Sleep Hours", 0, 10, 7)

input_data = pd.DataFrame({
    "study_hours": [study_hours],
    "attendance": [attendance],
    "assignments": [assignments],
    "previous_score": [previous_score],
    "sleep_hours": [sleep_hours]
})

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "🧠 Explanation", "📊 Insights"])

# =============================
# TAB 1 — PREDICTION
# =============================
with tab1:
    st.subheader("🎯 Predicted Final Exam Score")

    prediction = model.predict(input_data)[0]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.metric("📈 Score Prediction", f"{prediction:.1f} / 100")

        if prediction >= 80:
            st.success("🌟 High Performer — Keep it up!")
        elif prediction >= 60:
            st.warning("⚠️ Medium Performer — Needs improvement")
        else:
            st.error("🚨 At Risk — Immediate academic support needed")

    with col2:
        st.write("📋 Student Inputs")
        st.dataframe(input_data, use_container_width=True)

# =============================
# TAB 2 — SHAP EXPLANATION
# =============================
with tab2:
    st.subheader("🧠 Why did the AI give this score?")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots()
    shap.plots.waterfall(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_data.iloc[0],
            feature_names=input_data.columns.tolist()
        ),
        show=False
    )

    st.pyplot(fig)

    st.info("""
    🔹 Positive bars → Increase the score  
    🔹 Negative bars → Reduce the score  
    🔹 Longer bars → Stronger influence  
    """)

# =============================
# TAB 3 — DATA INSIGHTS
# =============================
with tab3:
    st.subheader("🌍 Global Feature Importance")

    importance = model.feature_importances_
    fig2, ax2 = plt.subplots()
    ax2.bar(X.columns, importance)
    plt.xticks(rotation=45)
    st.pyplot(fig2)

    st.subheader("📄 Dataset Preview")
    st.dataframe(data.head(), use_container_width=True)

    st.subheader("📈 Final Score Distribution")
    fig3, ax3 = plt.subplots()
    ax3.hist(data["final_score"], bins=10)
    st.pyplot(fig3)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.caption("🎓 Explainable AI for Education | Human-Centered Design Project")