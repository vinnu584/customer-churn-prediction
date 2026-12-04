"""Streamlit dashboard: churn risk overview, retention target list and a what-if customer simulator.

Run:  streamlit run app/dashboard.py   (trains the model on first start if needed)
"""

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import FEATURES, prepare  # noqa: E402

st.set_page_config(page_title="Customer Churn Dashboard", page_icon="📉", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(ROOT / "models" / "churn_model.pkl", "rb") as f:
        art = pickle.load(f)
    scored = pd.read_csv(ROOT / "reports" / "test_scored_customers.csv")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    return art, scored, metrics


if not (ROOT / "models" / "churn_model.pkl").exists() or not (ROOT / "reports" / "test_scored_customers.csv").exists():
    # First start (e.g. on Streamlit Community Cloud): train the model once, then cache it.
    with st.spinner("Training the model for the first time (about a minute)..."):
        import train

        train.main()

art, scored, metrics = load_artifacts()
test = metrics["test"]

st.title("📉 Customer Churn Dashboard")
st.caption(
    f"Model: {art['model_name']} · decision threshold {art['threshold']:.2f} · "
    f"evaluated on {test['n_test']:,} held-out customers"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("ROC-AUC", f"{test['roc_auc']:.3f}")
c2.metric(
    "Churners reached",
    f"{test['churners_reached']} / {test['churners_reached'] + test['churners_missed']}",
    f"recall {test['recall']:.0%}",
)
c3.metric("Customers to contact", f"{test['customers_contacted']}", f"precision {test['precision']:.0%}")
c4.metric(
    "Est. campaign profit",
    f"€{test['campaign_profit_eur']:,}",
    f"vs €{test['profit_if_contacting_everyone_eur']:,} contacting everyone",
)

tab1, tab2, tab3 = st.tabs(["Risk overview", "Retention target list", "What-if simulator"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Average churn risk by contract")
        st.bar_chart(scored.groupby("Contract")["churn_probability"].mean().sort_values())
    with right:
        st.subheader("Average churn risk by tenure")
        st.bar_chart(scored.groupby("tenure_group")["churn_probability"].mean().sort_index())
    st.image(
        str(ROOT / "reports" / "figures" / "shap_summary.png"), caption="Global drivers of churn risk (SHAP)", width=650
    )

with tab2:
    st.subheader("Customers to contact, highest risk first")
    contract = st.multiselect(
        "Contract type", sorted(scored["Contract"].unique()), default=sorted(scored["Contract"].unique())
    )
    min_p = st.slider("Minimum churn probability", 0.0, 1.0, float(art["threshold"]), 0.05)
    view = scored[(scored["Contract"].isin(contract)) & (scored["churn_probability"] >= min_p)]
    st.write(
        f"{len(view)} customers · expected monthly revenue at risk: "
        f"€{(view['churn_probability'] * view['MonthlyCharges']).sum():,.0f}"
    )
    st.dataframe(
        view[
            [
                "customerID",
                "churn_probability",
                "tenure",
                "Contract",
                "MonthlyCharges",
                "InternetService",
                "PaymentMethod",
            ]
        ].style.format({"churn_probability": "{:.0%}", "MonthlyCharges": "€{:.2f}"}),
        use_container_width=True,
        height=420,
    )
    st.download_button("Download list (CSV)", view.to_csv(index=False), "retention_targets.csv")

with tab3:
    st.subheader("Simulate a customer")
    a, b, c = st.columns(3)
    with a:
        tenure = st.slider("Tenure (months)", 0, 72, 5)
        monthly = st.slider("Monthly charges (€)", 18.0, 120.0, 80.0)
        contract_in = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
    with b:
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        paperless = st.checkbox("Paperless billing", True)
    with c:
        senior = st.checkbox("Senior citizen", False)
        partner = st.checkbox("Has partner", False)
        dependents = st.checkbox("Has dependents", False)
        streaming = st.selectbox("Streaming TV / movies", ["No", "Yes", "No internet service"])

    raw = pd.DataFrame(
        [
            {
                "customerID": "sim",
                "gender": "Male",
                "SeniorCitizen": int(senior),
                "Partner": "Yes" if partner else "No",
                "Dependents": "Yes" if dependents else "No",
                "tenure": tenure,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": internet,
                "OnlineSecurity": security,
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": support,
                "StreamingTV": streaming,
                "StreamingMovies": streaming,
                "Contract": contract_in,
                "PaperlessBilling": "Yes" if paperless else "No",
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": str(monthly * max(tenure, 1)),
            }
        ]
    )
    p = float(art["model"].predict_proba(prepare(raw)[FEATURES])[0, 1])
    st.metric(
        "Predicted churn probability",
        f"{p:.0%}",
        "contact with retention offer" if p >= art["threshold"] else "no action needed",
        delta_color="inverse" if p >= art["threshold"] else "normal",
    )
    st.progress(min(p, 1.0))
