import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.5rem;
}
.hero h1 { margin: 0; font-size: 2.2rem; color: white; }
.hero p { margin: 0.4rem 0 0 0; opacity: 0.9; font-size: 1.05rem; }

.result-card {
    padding: 1.8rem;
    border-radius: 16px;
    text-align: center;
    color: white;
    margin-top: 1rem;
}
.result-low  { background: linear-gradient(135deg, #059669, #10B981); }
.result-high { background: linear-gradient(135deg, #DC2626, #F87171); }
.result-card h2 { margin: 0; color: white; font-size: 2rem; }
.result-card p  { margin: 0.3rem 0 0 0; font-size: 1.1rem; opacity: 0.95; }

.bar-bg {
    background: #E2E8F0;
    border-radius: 999px;
    height: 16px;
    position: relative;
    margin: 1rem 0 0.4rem 0;
}
.bar-fill {
    height: 16px;
    border-radius: 999px;
    background: linear-gradient(90deg, #10B981, #FBBF24, #EF4444);
}
.bar-marker {
    position: absolute;
    top: -4px;
    width: 3px;
    height: 24px;
    background: #0F172A;
}

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.7rem 2rem;
    font-weight: 600;
    width: 100%;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    opacity: 0.9;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------- Load model ----------
@st.cache_resource
def load_files():
    model = joblib.load("credit_risk_model.pkl")
    threshold = joblib.load("best_threshold.pkl")
    return model, threshold

model, threshold = load_files()

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>💳 Credit Risk Predictor</h1>
    <p>Enter the applicant's details to estimate the probability of loan default.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Form ----------
with st.form("loan_form"):
    col1, col2 = st.columns(2, gap="large")

    with col1:
        with st.container(border=True):
            st.subheader("👤 Applicant")
            person_age = st.number_input("Age", 18, 100, 30)
            person_income = st.number_input("Annual income", 0.0, value=50000.0, step=1000.0)
            person_home_ownership = st.selectbox("Home ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
            person_emp_length = st.number_input("Employment length (years)", 0.0, value=5.0)
            cb_person_default_on_file = st.selectbox("Previous default on file?", ["N", "Y"])
            cb_person_cred_hist_length = st.number_input("Credit history length (years)", 0, 60, 4)

    with col2:
        with st.container(border=True):
            st.subheader("🏦 Loan")
            loan_intent = st.selectbox(
                "Loan purpose",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
            )
            loan_grade = st.selectbox("Loan grade", ["A", "B", "C", "D", "E", "F", "G"])
            loan_amnt = st.number_input("Loan amount", 0.0, value=10000.0, step=500.0)
            loan_int_rate = st.number_input("Interest rate (%)", 0.0, value=11.5)
            loan_percent_income = st.number_input("Loan as fraction of income", 0.0, 1.0, 0.2)

    submitted = st.form_submit_button("🔍 Predict risk")

# ---------- Result ----------
if submitted:
    input_df = pd.DataFrame([{
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }])

    probability = float(model.predict_proba(input_df)[:, 1][0])
    thr = 0.5
    is_high = probability >= thr

    css_class = "result-high" if is_high else "result-low"
    label = "🔴 High Risk" if is_high else "🟢 Low Risk"

    st.markdown(f"""
    <div class="result-card {css_class}">
        <h2>{label}</h2>
        <p>Default probability: <b>{probability:.1%}</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="bar-bg">
        <div class="bar-fill" style="width:{probability*100:.1f}%"></div>
        <div class="bar-marker" style="left:{thr*100:.1f}%"></div>
    </div>
    <small>The black line marks the decision threshold ({thr:.1%}).</small>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Default probability", f"{probability:.1%}")
    m2.metric("Threshold", f"{thr:.1%}")
    m3.metric("Loan amount", f"{loan_amnt:,.0f}")