import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

# ----------------------------------
# Page Config
# ----------------------------------
st.set_page_config(page_title="Loan Prediction – Ensemble Learning", layout="wide")

st.title("🏦 Loan Approval Prediction System")
st.markdown("**Ensemble Learning Demo with Simple User Inputs**")

# ----------------------------------
# Upload Dataset
# ----------------------------------
st.subheader("📂 Upload Loan Dataset (CSV)")

uploaded_file = st.file_uploader("Upload Loan Dataset", type=["csv"])

if uploaded_file is None:
    st.info("👆 Please upload a loan dataset CSV file.")
    st.stop()

df = pd.read_csv(uploaded_file)

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ----------------------------------
# Preprocessing
# ----------------------------------
df.fillna(df.mode().iloc[0], inplace=True)

# Drop ID column if present (VERY IMPORTANT)
if "Loan_ID" in df.columns:
    df.drop("Loan_ID", axis=1, inplace=True)

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])

# ----------------------------------
# Split Features & Target
# ----------------------------------
target_column = "Loan_Status"

feature_columns = [c for c in df.columns if c != target_column]

X = df[feature_columns]
y = df[target_column]

# Save feature order (CRITICAL)
feature_order = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# Train Models
# ----------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest (Bagging)": RandomForestClassifier(n_estimators=100, random_state=42),
    "AdaBoost (Boosting)": AdaBoostClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

accuracy_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    accuracy_results[name] = accuracy_score(y_test, preds)

# ----------------------------------
# Accuracy Comparison Chart
# ----------------------------------
st.subheader("📊 Accuracy Comparison of Models")

acc_df = pd.DataFrame({
    "Model": accuracy_results.keys(),
    "Accuracy": accuracy_results.values()
})

fig, ax = plt.subplots()
ax.bar(acc_df["Model"], acc_df["Accuracy"])
ax.set_ylim(0, 1)
ax.set_ylabel("Accuracy")
ax.set_title("Model Accuracy Comparison")
plt.xticks(rotation=20)

st.pyplot(fig)
st.dataframe(acc_df)

# ----------------------------------
# Select & Train Best Model
# ----------------------------------
best_model_name = acc_df.sort_values(
    "Accuracy", ascending=False
).iloc[0]["Model"]

best_model = models[best_model_name]
best_model.fit(X_train, y_train)

st.success(f"🏆 Best Model: **{best_model_name}**")

# ----------------------------------
# User-Friendly Prediction Form
# ----------------------------------
st.subheader("🧑‍💼 Loan Application (Simple Form)")
st.markdown("Fill this form like a **normal loan application**")
with st.form("loan_form"):
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married?", ["Yes", "No"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    dependents = st.selectbox("Number of Dependents", ["0", "1", "2", "3+"])
    property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
    credit_history = st.selectbox("Credit History Available?", ["Yes", "No"])
    self_employed = st.selectbox("Self Employed?", ["Yes", "No"])

    applicant_income = st.number_input("Applicant Monthly Income", min_value=1000, value=5000)
    coapplicant_income = st.number_input("Co-Applicant Monthly Income", min_value=0, value=0)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=10, value=100)
    loan_term = st.selectbox("Loan Term (months)", [360, 180, 240, 120])

    submit = st.form_submit_button("🔮 Check Loan Approval")

# ----------------------------------
# Prediction (FIXED)
# ----------------------------------
if submit:

    user_data = pd.DataFrame([{
        "Gender": 1 if gender == "Male" else 0,
        "Married": 1 if married == "Yes" else 0,
        "Dependents": 3 if dependents == "3+" else int(dependents),
        "Education": 1 if education == "Graduate" else 0,
        "Self_Employed": 1 if self_employed == "Yes" else 0,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": 1 if credit_history == "Yes" else 0,
        "Property_Area": {"Urban": 2, "Semiurban": 1, "Rural": 0}[property_area]
    }])

    # 🔑 Align columns with training data
    user_data = user_data.reindex(columns=feature_order, fill_value=0)

    prediction = best_model.predict(user_data)[0]

    if prediction == 1:
        st.success("✅ **Loan Approved**")
    else:
        st.error("❌ **Loan Not Approved**")