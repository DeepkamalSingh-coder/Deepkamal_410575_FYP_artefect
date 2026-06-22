# ============================================================
# Customer Churn Prediction Streamlit App
# Student Name: Deep
# MSc Final Year Project
# Project: Predictive Modelling of Customer Churn Using ML
# ============================================================

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction | Deep",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# Paths and File Finder
# ============================================================

BASE_DIR = Path(__file__).parent

DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def find_file(*relative_paths):
    for relative_path in relative_paths:
        path = BASE_DIR / relative_path
        if path.exists():
            return path
    return None


MODEL_PATH = find_file(
    "outputs/model/churn_model.pkl",
    "model/churn_model.pkl",
    "churn_model.pkl"
)

METADATA_PATH = find_file(
    "outputs/model/model_metadata.json",
    "model/model_metadata.json",
    "model_metadata.json"
)

FINAL_METRICS_PATH = find_file(
    "outputs/final_test_metrics.csv",
    "final_test_metrics.csv"
)

CV_RESULTS_PATH = find_file(
    "outputs/cross_validation_results.csv",
    "cross_validation_results.csv"
)

FEATURE_IMPORTANCE_PATH = find_file(
    "outputs/feature_importance.csv",
    "feature_importance.csv"
)

THRESHOLD_PATH = find_file(
    "outputs/threshold_analysis.csv",
    "threshold_analysis.csv"
)

TUNED_RESULTS_PATH = find_file(
    "outputs/tuned_model_results.csv",
    "tuned_model_results.csv"
)


# ============================================================
# Load Data Functions
# ============================================================

@st.cache_resource
def load_model(path):
    if path is not None and Path(path).exists():
        return joblib.load(path)
    return None


@st.cache_data
def load_metadata(path):
    if path is not None and Path(path).exists():
        with open(path, "r") as file:
            return json.load(file)
    return {}


@st.cache_data
def load_csv(path):
    if path is not None and Path(path).exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_dataset():
    data = pd.read_csv(DATASET_URL)

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

    if "Churn" in data.columns:
        data["ChurnBinary"] = data["Churn"].map({"Yes": 1, "No": 0})

    return data


model = load_model(MODEL_PATH)
metadata = load_metadata(METADATA_PATH)
df = load_dataset()

best_model_name = metadata.get("best_model", "Gradient Boosting")
best_threshold = metadata.get("best_threshold", 0.50)


# ============================================================
# CSS Styling - Premium Charcoal, Ivory and Copper Theme
# ============================================================

st.markdown(
    """
    <style>

    /* -------------------------------------------------------
       Global layout
    ------------------------------------------------------- */

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(196, 139, 87, 0.16), transparent 34%),
            radial-gradient(circle at bottom right, rgba(120, 113, 88, 0.14), transparent 34%),
            linear-gradient(135deg, #f8f4ec 0%, #fffdf8 45%, #f3efe6 100%);
        color: #1f2328;
    }

    header[data-testid="stHeader"] {
        background: rgba(255,255,255,0);
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    h1, h2, h3, h4, h5, h6 {
        color: #1f2328 !important;
        font-weight: 900 !important;
        letter-spacing: -0.4px;
    }

    p, li, span {
        color: #42454a;
        font-size: 15.8px;
    }

    /* -------------------------------------------------------
       Sidebar
    ------------------------------------------------------- */

    section[data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, #1f2328 0%, #2c2b28 48%, #4a3a2a 100%);
        border-right: 1px solid rgba(196, 139, 87, 0.45);
        box-shadow: 8px 0 40px rgba(31, 35, 40, 0.18);
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {
        color: #fffaf2 !important;
    }

    .sidebar-brand {
        background:
            linear-gradient(135deg, #c48b57 0%, #9a6b45 58%, #6f5138 100%);
        padding: 24px;
        border-radius: 26px;
        margin-bottom: 24px;
        box-shadow: 0 18px 38px rgba(0,0,0,0.28);
        border: 1px solid rgba(255,255,255,0.28);
    }

    .sidebar-brand .side-title {
        color: #ffffff !important;
        font-size: 24px;
        font-weight: 950;
        line-height: 1.12;
        margin-bottom: 12px;
    }

    .sidebar-brand .side-sub {
        color: #fff7ed !important;
        font-size: 14px;
        line-height: 1.55;
        font-weight: 650;
    }

    div[role="radiogroup"] label {
        padding: 10px 12px;
        border-radius: 14px;
        margin-bottom: 5px;
        transition: 0.25s ease;
        font-weight: 700;
    }

    div[role="radiogroup"] label:hover {
        background: rgba(255,255,255,0.12);
        transform: translateX(2px);
    }

    /* -------------------------------------------------------
       Hero
    ------------------------------------------------------- */

    .hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at right top, rgba(255,255,255,0.16), transparent 30%),
            linear-gradient(135deg, #1f2328 0%, #3b342d 45%, #c48b57 100%);
        border-radius: 34px;
        padding: 54px 56px;
        box-shadow: 0 30px 74px rgba(31, 35, 40, 0.24);
        border: 1px solid rgba(255,255,255,0.45);
        margin-bottom: 30px;
    }

    .hero::after {
        content: "";
        position: absolute;
        right: -90px;
        top: -90px;
        width: 300px;
        height: 300px;
        border-radius: 50%;
        background: rgba(255,255,255,0.12);
    }

    .hero-kicker {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.32);
        color: #fff4e8 !important;
        font-size: 14px;
        font-weight: 850;
        margin-bottom: 16px;
        position: relative;
        z-index: 2;
    }

    .hero-title {
        color: #ffffff !important;
        font-size: 60px;
        line-height: 1.02;
        font-weight: 1000;
        letter-spacing: -1.6px;
        max-width: 1050px;
        margin-bottom: 18px;
        position: relative;
        z-index: 2;
        text-shadow: 0 5px 18px rgba(0,0,0,0.20);
    }

    .hero-text {
        color: #fffaf2 !important;
        font-size: 19px;
        line-height: 1.78;
        max-width: 1050px;
        position: relative;
        z-index: 2;
        font-weight: 520;
    }

    .badge {
        display: inline-block;
        padding: 10px 16px;
        border-radius: 999px;
        background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.38);
        color: #ffffff !important;
        font-weight: 850;
        margin-right: 9px;
        margin-top: 18px;
        box-shadow: 0 12px 28px rgba(0,0,0,0.16);
        position: relative;
        z-index: 2;
    }

    /* -------------------------------------------------------
       Cards
    ------------------------------------------------------- */

    .card {
        background: rgba(255,255,255,0.98);
        border-radius: 28px;
        padding: 27px;
        box-shadow: 0 18px 42px rgba(31,35,40,0.07);
        border: 1px solid rgba(196,139,87,0.18);
        margin-bottom: 22px;
        transition: 0.25s ease;
        min-height: 210px;
    }

    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 26px 58px rgba(31,35,40,0.12);
        border-color: rgba(196,139,87,0.55);
    }

    .card h3 {
        font-size: 23px;
        color: #1f2328 !important;
        margin-bottom: 12px;
        font-weight: 950 !important;
    }

    .card p {
        color: #4b4f56 !important;
        line-height: 1.7;
        font-size: 16px;
    }

    .icon-box {
        width: 58px;
        height: 58px;
        border-radius: 19px;
        background:
            linear-gradient(135deg, #1f2328 0%, #786f58 48%, #c48b57 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 29px;
        margin-bottom: 16px;
        color: white;
        box-shadow: 0 15px 32px rgba(196,139,87,0.26);
    }

    .section-title {
        font-size: 38px;
        font-weight: 1000;
        color: #1f2328 !important;
        margin: 18px 0 8px 0;
        letter-spacing: -0.8px;
    }

    .section-subtitle {
        color: #4b4f56 !important;
        font-size: 16.5px;
        line-height: 1.78;
        margin-bottom: 25px;
        max-width: 1120px;
    }

    .panel {
        background: #ffffff;
        border-radius: 26px;
        padding: 27px;
        border: 1px solid rgba(196,139,87,0.16);
        box-shadow: 0 16px 38px rgba(31,35,40,0.06);
        margin-bottom: 20px;
    }

    .panel h3 {
        color: #1f2328 !important;
        margin-bottom: 10px;
        font-weight: 950 !important;
    }

    .panel p {
        color: #4b4f56 !important;
        line-height: 1.72;
        font-size: 16px;
    }

    .accent-panel {
        background:
            linear-gradient(135deg, #ffffff 0%, #fff5e8 52%, #f6f1e8 100%);
        border-left: 7px solid #c48b57;
    }

    /* -------------------------------------------------------
       Buttons and inputs
    ------------------------------------------------------- */

    div.stButton > button {
        background:
            linear-gradient(135deg, #1f2328 0%, #6f5138 54%, #c48b57 100%);
        color: #ffffff;
        border: none;
        border-radius: 18px;
        padding: 15px 23px;
        font-size: 18px;
        font-weight: 950;
        width: 100%;
        box-shadow: 0 16px 36px rgba(196,139,87,0.25);
        transition: 0.25s ease;
    }

    div.stButton > button:hover {
        background:
            linear-gradient(135deg, #111827 0%, #4a3a2a 55%, #9a6b45 100%);
        transform: translateY(-3px);
        color: #ffffff;
        box-shadow: 0 22px 50px rgba(31,35,40,0.26);
    }

    .stSelectbox div[data-baseweb="select"] > div,
    .stNumberInput input {
        background: #ffffff !important;
        border: 1px solid rgba(196,139,87,0.32) !important;
        color: #1f2328 !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 18px rgba(31,35,40,0.04);
    }

    label {
        font-weight: 800 !important;
        color: #1f2328 !important;
    }

    div[data-testid="stSlider"] div[role="slider"] {
        background-color: #c48b57 !important;
        border: 2px solid #ffffff !important;
    }

    /* -------------------------------------------------------
       Metrics and results
    ------------------------------------------------------- */

    div[data-testid="metric-container"] {
        background: #ffffff;
        border-radius: 23px;
        padding: 22px;
        border: 1px solid rgba(196,139,87,0.16);
        box-shadow: 0 14px 32px rgba(31,35,40,0.06);
    }

    div[data-testid="metric-container"] label {
        color: #595d64 !important;
        font-weight: 850 !important;
    }

    div[data-testid="metric-container"] div {
        color: #1f2328 !important;
        font-weight: 1000 !important;
    }

    .result-low {
        background: linear-gradient(135deg, #f2f7ed, #ffffff);
        border-left: 9px solid #7c8c4a;
    }

    .result-medium {
        background: linear-gradient(135deg, #fff4e5, #ffffff);
        border-left: 9px solid #c48b57;
    }

    .result-high {
        background: linear-gradient(135deg, #fff1f2, #ffffff);
        border-left: 9px solid #dc2626;
    }

    .progress-track {
        width: 100%;
        height: 18px;
        border-radius: 999px;
        background: #e5e7eb;
        overflow: hidden;
        margin-top: 18px;
    }

    .progress-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #1f2328, #786f58, #c48b57);
    }

    /* -------------------------------------------------------
       Tables and charts
    ------------------------------------------------------- */

    div[data-testid="stDataFrame"] {
        border-radius: 18px;
        overflow: hidden;
        border: 1px solid rgba(196,139,87,0.16);
        box-shadow: 0 12px 30px rgba(31,35,40,0.04);
    }

    .chart-card {
        background: #ffffff;
        border-radius: 28px;
        padding: 26px;
        border: 1px solid rgba(196,139,87,0.16);
        box-shadow: 0 18px 42px rgba(31,35,40,0.06);
        margin-bottom: 22px;
    }

    /* -------------------------------------------------------
       About page
    ------------------------------------------------------- */

    .about-title {
        background:
            linear-gradient(135deg, #1f2328 0%, #4a3a2a 50%, #c48b57 100%);
        color: #ffffff !important;
        padding: 34px;
        border-radius: 30px;
        box-shadow: 0 24px 60px rgba(31,35,40,0.20);
        margin-bottom: 26px;
    }

    .about-title .about-heading {
        color: #ffffff !important;
        font-size: 44px;
        font-weight: 1000;
        margin-bottom: 12px;
        letter-spacing: -1px;
    }

    .about-title .about-text {
        color: #fffaf2 !important;
        margin: 0;
        line-height: 1.72;
        font-size: 17px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Chart Helper Functions
# ============================================================

def make_churn_distribution():
    counts = df["Churn"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Number of Customers")
    fig.tight_layout()
    return fig


def make_monthly_charges_chart():
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[df["Churn"] == "No"]["MonthlyCharges"], bins=30, alpha=0.72, label="No Churn")
    ax.hist(df[df["Churn"] == "Yes"]["MonthlyCharges"], bins=30, alpha=0.72, label="Churn")
    ax.set_title("Monthly Charges Distribution by Churn")
    ax.set_xlabel("Monthly Charges")
    ax.set_ylabel("Customer Count")
    ax.legend()
    fig.tight_layout()
    return fig


def make_tenure_chart():
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[df["Churn"] == "No"]["tenure"], bins=30, alpha=0.72, label="No Churn")
    ax.hist(df[df["Churn"] == "Yes"]["tenure"], bins=30, alpha=0.72, label="Churn")
    ax.set_title("Tenure Distribution by Churn")
    ax.set_xlabel("Tenure in Months")
    ax.set_ylabel("Customer Count")
    ax.legend()
    fig.tight_layout()
    return fig


def make_contract_chart():
    grouped = pd.crosstab(df["Contract"], df["Churn"])
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Contract Type and Churn")
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Customer Count")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def make_payment_chart():
    grouped = pd.crosstab(df["PaymentMethod"], df["Churn"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    grouped.plot(kind="bar", ax=ax)
    ax.set_title("Payment Method and Churn")
    ax.set_xlabel("Payment Method")
    ax.set_ylabel("Customer Count")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


def make_model_comparison_chart():
    cv_df = load_csv(CV_RESULTS_PATH)
    if cv_df.empty or "Model" not in cv_df.columns:
        return None

    score_col = "CV ROC-AUC" if "CV ROC-AUC" in cv_df.columns else cv_df.columns[-1]
    plot_df = cv_df.sort_values(score_col, ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(plot_df["Model"], plot_df[score_col])
    ax.set_title("Cross-Validation Model Comparison")
    ax.set_xlabel(score_col)
    ax.set_xlim(0, 1)
    fig.tight_layout()
    return fig


def make_feature_importance_chart():
    importance_df = load_csv(FEATURE_IMPORTANCE_PATH)
    if importance_df.empty or "Feature" not in importance_df.columns or "Importance" not in importance_df.columns:
        return None

    plot_df = importance_df.head(12).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(plot_df["Feature"], plot_df["Importance"])
    ax.set_title("Top Important Features")
    ax.set_xlabel("Importance Score")
    fig.tight_layout()
    return fig


def make_threshold_chart():
    threshold_df = load_csv(THRESHOLD_PATH)
    required_cols = {"Threshold", "Precision", "Recall", "F1-Score"}

    if threshold_df.empty or not required_cols.issubset(set(threshold_df.columns)):
        return None

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(threshold_df["Threshold"], threshold_df["Precision"], marker="o", label="Precision")
    ax.plot(threshold_df["Threshold"], threshold_df["Recall"], marker="o", label="Recall")
    ax.plot(threshold_df["Threshold"], threshold_df["F1-Score"], marker="o", label="F1-Score")
    ax.set_title("Threshold Analysis")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ============================================================
# Sidebar Navigation
# ============================================================

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="side-title">Customer Churn Prediction</div>
        <div class="side-sub">
            MSc Final Year Project<br>
            Presented by: <b>Deep</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "🔍 Customer Prediction",
        "📊 Model Evaluation",
        "📈 Visual Analytics",
        "🎓 Methodology",
        "ℹ️ About Project",
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Machine Learning Decision-Support Prototype")


# ============================================================
# Page 1: Home
# ============================================================

if page == "🏠 Home":

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">MSc Final Year Project | Presented by Deep</div>
            <div class="hero-title">Customer Churn Prediction System</div>
            <div class="hero-text">
                A professional machine-learning decision-support prototype for predicting customer churn probability,
                identifying at-risk customers, and supporting customer retention strategies. The system combines
                model training, evaluation evidence, visual analytics and an interactive prediction interface.
            </div>
            <span class="badge">Best Model: {best_model_name}</span>
            <span class="badge">Churn Risk Probability</span>
            <span class="badge">Model Evaluation Dashboard</span>
            <span class="badge">Business Decision Support</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">🎯</div>
                <h3>Project Aim</h3>
                <p>
                Predict customer churn using supervised machine learning and support early identification
                of customers who may leave the service.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">🧠</div>
                <h3>Machine Learning Pipeline</h3>
                <p>
                Includes data cleaning, preprocessing, model comparison, cross-validation,
                hyperparameter tuning and final testing.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">📊</div>
                <h3>Evaluation Evidence</h3>
                <p>
                Uses accuracy, precision, recall, F1-score, ROC-AUC, threshold analysis
                and feature importance.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">💼</div>
                <h3>Business Value</h3>
                <p>
                Provides churn probability, customer risk category and practical retention
                recommendations for decision support.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    final_metrics_df = load_csv(FINAL_METRICS_PATH)

    st.markdown('<div class="section-title">Dashboard Summary</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-subtitle">
        The system is organised into separate pages so that prediction, evaluation, visual analytics,
        methodology and project information can be presented clearly during the MSc final project demonstration.
        </div>
        """,
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Dataset Records", f"{df.shape[0]:,}")

    with m2:
        st.metric("Dataset Columns", f"{df.shape[1]}")

    with m3:
        if not final_metrics_df.empty and "ROC-AUC" in final_metrics_df.columns:
            st.metric("Final ROC-AUC", f"{final_metrics_df['ROC-AUC'].iloc[0]:.3f}")
        else:
            st.metric("Final Model", best_model_name)

    with m4:
        st.metric("Prediction Output", "Risk + Probability")

    st.markdown(
        """
        <div class="panel accent-panel">
            <h3>How to Use This Dashboard</h3>
            <p>
            Use the left navigation menu to access the prediction module, model evaluation results,
            visual analytics, methodology and about project sections. The application is designed
            as a professional MSc project demonstration and machine-learning decision-support prototype.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Page 2: Customer Prediction
# ============================================================

elif page == "🔍 Customer Prediction":

    st.markdown('<div class="section-title">Customer Prediction Module</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-subtitle">
        Enter customer details to generate a churn prediction, churn probability, risk category
        and recommended business action.
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
            Partner = st.selectbox("Has Partner?", ["Yes", "No"])
            Dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
            tenure = st.slider("Tenure in Months", 0, 72, 12)

        with col2:
            PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
            MultipleLines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

        with col3:
            TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            Contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
            PaymentMethod = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        col4, col5 = st.columns(2)

        with col4:
            MonthlyCharges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0
            )

        with col5:
            TotalCharges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=10000.0,
                value=1010.0,
                step=10.0
            )

        submitted = st.form_submit_button("Predict Customer Churn")

    input_data = pd.DataFrame(
        {
            "gender": [gender],
            "SeniorCitizen": [SeniorCitizen],
            "Partner": [Partner],
            "Dependents": [Dependents],
            "tenure": [tenure],
            "PhoneService": [PhoneService],
            "MultipleLines": [MultipleLines],
            "InternetService": [InternetService],
            "OnlineSecurity": [OnlineSecurity],
            "OnlineBackup": [OnlineBackup],
            "DeviceProtection": [DeviceProtection],
            "TechSupport": [TechSupport],
            "StreamingTV": [StreamingTV],
            "StreamingMovies": [StreamingMovies],
            "Contract": [Contract],
            "PaperlessBilling": [PaperlessBilling],
            "PaymentMethod": [PaymentMethod],
            "MonthlyCharges": [MonthlyCharges],
            "TotalCharges": [TotalCharges],
        }
    )

    st.markdown(
        """
        <div class="panel accent-panel">
            <h3>Selected Customer Profile</h3>
            <p>The selected customer attributes are displayed below before the prediction is generated.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(input_data, use_container_width=True)

    if submitted:
        if model is None:
            st.error("Model not loaded. Please check that churn_model.pkl exists in the project folder.")
        else:
            probability = model.predict_proba(input_data)[0][1]
            prediction = int(probability >= best_threshold)
            probability_percent = probability * 100

            if probability < 0.35:
                risk_level = "Low Risk"
                result_class = "result-low"
                recommendation = (
                    "The customer is unlikely to churn. Continue standard engagement, maintain service quality, "
                    "and monitor satisfaction over time."
                )
            elif probability < 0.65:
                risk_level = "Medium Risk"
                result_class = "result-medium"
                recommendation = (
                    "The customer shows moderate churn risk. Consider personalised communication, loyalty benefits, "
                    "service review and satisfaction follow-up."
                )
            else:
                risk_level = "High Risk"
                result_class = "result-high"
                recommendation = (
                    "The customer is at high churn risk. Prioritise retention action, targeted offers, contract review, "
                    "technical support and direct outreach."
                )

            result_text = "Churn" if prediction == 1 else "No Churn"

            r1, r2, r3 = st.columns(3)

            with r1:
                st.metric("Predicted Status", result_text)

            with r2:
                st.metric("Churn Probability", f"{probability_percent:.2f}%")

            with r3:
                st.metric("Risk Category", risk_level)

            st.markdown(
                f"""
                <div class="card {result_class}">
                    <h3>Final Churn Risk Interpretation</h3>
                    <p><b>Prediction:</b> {result_text}</p>
                    <p><b>Churn Probability:</b> {probability_percent:.2f}%</p>
                    <p><b>Decision Threshold:</b> {best_threshold:.2f}</p>
                    <p><b>Risk Category:</b> {risk_level}</p>
                    <p><b>Recommended Business Action:</b> {recommendation}</p>
                    <div class="progress-track">
                        <div class="progress-fill" style="width: {min(probability_percent, 100):.2f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# Page 3: Model Evaluation
# ============================================================

elif page == "📊 Model Evaluation":

    st.markdown('<div class="section-title">Model Evaluation Evidence</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-subtitle">
        This page presents the performance evidence generated during model training, including final metrics,
        cross-validation results, feature importance and threshold analysis.
        </div>
        """,
        unsafe_allow_html=True
    )

    final_metrics_df = load_csv(FINAL_METRICS_PATH)
    cv_df = load_csv(CV_RESULTS_PATH)
    importance_df = load_csv(FEATURE_IMPORTANCE_PATH)
    threshold_df = load_csv(THRESHOLD_PATH)

    st.markdown(
        """
        <div class="panel accent-panel">
            <h3>Final Test Performance</h3>
            <p>Performance of the selected final model on unseen testing data.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not final_metrics_df.empty:
        st.dataframe(final_metrics_df, use_container_width=True)

        cols = st.columns(5)
        for idx, metric in enumerate(["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
            if metric in final_metrics_df.columns:
                cols[idx].metric(metric, f"{final_metrics_df[metric].iloc[0]:.3f}")
    else:
        st.warning("Final metrics file not found. Place final_test_metrics.csv in the root folder or outputs folder.")

    left, right = st.columns(2)

    with left:
        st.markdown(
            """
            <div class="panel">
                <h3>Cross-Validation Comparison</h3>
                <p>Comparison of supervised learning models using cross-validation.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if not cv_df.empty:
            st.dataframe(cv_df, use_container_width=True)
            fig = make_model_comparison_chart()
            if fig is not None:
                st.pyplot(fig)
        else:
            st.warning("Cross-validation results file not found.")

    with right:
        st.markdown(
            """
            <div class="panel">
                <h3>Threshold Analysis</h3>
                <p>Precision, recall and F1-score under different probability thresholds.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if not threshold_df.empty:
            st.dataframe(threshold_df, use_container_width=True)
            fig = make_threshold_chart()
            if fig is not None:
                st.pyplot(fig)
        else:
            st.warning("Threshold analysis file not found.")

    st.markdown(
        """
        <div class="panel">
            <h3>Feature Importance</h3>
            <p>Important features identified by the model for churn prediction.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not importance_df.empty:
        st.dataframe(importance_df.head(15), use_container_width=True)
        fig = make_feature_importance_chart()
        if fig is not None:
            st.pyplot(fig)
    else:
        st.warning("Feature importance file not found.")


# ============================================================
# Page 4: Visual Analytics
# ============================================================

elif page == "📈 Visual Analytics":

    st.markdown('<div class="section-title">Visual Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-subtitle">
        Select and view churn-related graphs. These graphs are generated directly from the dataset and result files.
        </div>
        """,
        unsafe_allow_html=True
    )

    chart_options = [
        "Customer Churn Distribution",
        "Monthly Charges by Churn",
        "Tenure by Churn",
        "Contract Type and Churn",
        "Payment Method and Churn",
        "Model Comparison",
        "Feature Importance",
        "Threshold Analysis",
    ]

    selected_chart = st.selectbox("Select chart to display", chart_options)

    st.markdown('<div class="chart-card">', unsafe_allow_html=True)

    if selected_chart == "Customer Churn Distribution":
        st.pyplot(make_churn_distribution())

    elif selected_chart == "Monthly Charges by Churn":
        st.pyplot(make_monthly_charges_chart())

    elif selected_chart == "Tenure by Churn":
        st.pyplot(make_tenure_chart())

    elif selected_chart == "Contract Type and Churn":
        st.pyplot(make_contract_chart())

    elif selected_chart == "Payment Method and Churn":
        st.pyplot(make_payment_chart())

    elif selected_chart == "Model Comparison":
        fig = make_model_comparison_chart()
        if fig is not None:
            st.pyplot(fig)
        else:
            st.warning("Model comparison file not found.")

    elif selected_chart == "Feature Importance":
        fig = make_feature_importance_chart()
        if fig is not None:
            st.pyplot(fig)
        else:
            st.warning("Feature importance file not found.")

    elif selected_chart == "Threshold Analysis":
        fig = make_threshold_chart()
        if fig is not None:
            st.pyplot(fig)
        else:
            st.warning("Threshold analysis file not found.")

    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Dataset Preview", expanded=False):
        st.dataframe(df.head(25), use_container_width=True)


# ============================================================
# Page 5: Methodology
# ============================================================

elif page == "🎓 Methodology":

    st.markdown('<div class="section-title">Methodology and Academic Workflow</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="section-subtitle">
        This section explains the technical process followed in the project from dataset preparation to the final prediction prototype.
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">🧹</div>
                <h3>Data Preparation</h3>
                <p>
                The dataset is cleaned, missing values are handled, categorical features are encoded
                and numerical features are scaled.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">⚙️</div>
                <h3>Model Development</h3>
                <p>
                Multiple supervised models are compared using cross-validation and selected models
                are tuned using GridSearchCV.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">🧾</div>
                <h3>Evaluation</h3>
                <p>
                Final performance is assessed using accuracy, precision, recall, F1-score, ROC-AUC,
                threshold analysis and feature importance.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div class="panel accent-panel">
            <h3>Implementation Workflow</h3>
            <p>
            The machine learning workflow was developed in Google Colab. After model selection and evaluation,
            the final trained pipeline was saved using Joblib. The Streamlit application loads the saved pipeline
            and applies it to new customer inputs. This separates experimental training from practical prediction
            and makes the project easier to demonstrate as a working decision-support system.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# Page 6: About Project
# ============================================================

elif page == "ℹ️ About Project":

    st.markdown(
        """
        <div class="about-title">
            <div class="about-heading">About This Project</div>
            <div class="about-text">
            This page summarises the academic purpose, system scope, student information and responsible use of the
            customer churn prediction prototype.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    a1, a2 = st.columns(2)

    with a1:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">🎓</div>
                <h3>Project Information</h3>
                <p><b>Project Title:</b> Predictive Modelling of Customer Churn Using Machine Learning Techniques</p>
                <p><b>Student:</b> Deep</p>
                <p><b>Level:</b> MSc Final Year Project</p>
                <p><b>Area:</b> Machine Learning, Data Analytics and Decision Support</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with a2:
        st.markdown(
            """
            <div class="card">
                <div class="icon-box">💡</div>
                <h3>System Purpose</h3>
                <p>
                The system estimates whether a customer is likely to churn based on customer service,
                billing and contract-related attributes. The output includes churn probability,
                risk category and recommended business action.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div class="panel accent-panel">
            <h3>Responsible and Ethical Use</h3>
            <p>
            This prototype should be treated as a decision-support tool, not as an automatic decision-maker.
            In a real business environment, customer churn prediction should include data protection,
            fairness assessment, transparency, customer consent and human oversight. This academic prototype
            uses a public dataset and does not process personally identifiable customer information.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="panel">
            <h3>How This Supports the MSc Final Year Project</h3>
            <p>
            The application demonstrates that the project is not limited to model training in a notebook.
            It connects the full machine learning workflow with a working dashboard that can be shown during
            assessment or viva demonstration. The separate pages for prediction, evaluation, visual analytics
            and methodology make the project more complete and easier to present professionally.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )