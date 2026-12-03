# 📉 Customer Churn Prediction & Retention Dashboard

![CI](https://github.com/vinnu584/customer-churn-prediction/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.11-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-informational) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Predicts which telecom customers are likely to cancel. It then decides **who should get a retention offer** by maximising campaign profit, not just accuracy, and shows the results in an interactive **Streamlit dashboard** with explainable AI (SHAP).

![Dashboard](reports/figures/dashboard.png)

## Business question

Retention offers cost money. If we contact everyone, we waste offers on customers who would have stayed anyway. If we contact too few, we lose customers. **Which customers should we contact to maximise profit?**

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), IBM's widely used sample data set of a fictional telecom provider: 7,043 customers and 20 attributes (contract, services, charges, tenure, payment method). **26.5% churned.**

Preparation: fixed 11 blank `TotalCharges` values (new customers with tenure 0), encoded yes/no fields, and added business features: average monthly spend, number of subscribed services, and tenure bands.

## Approach

1. **Models compared** with stratified 5-fold cross-validation on the training set (80%):
   - **Logistic Regression** (scaled, class-balanced), an interpretable baseline
   - **Random Forest** (class-balanced)
   - **XGBoost** (gradient boosting, weighted for class imbalance)
2. **Metrics:** ROC-AUC (overall ranking quality) and **PR-AUC**, which is more informative when the positive class is the minority.
3. **Profit-based decision threshold.** Instead of the default 0.5, I chose the probability cut-off that maximises campaign profit on out-of-fold training predictions. The test set is never used for tuning. Assumptions, all configurable in `src/train.py`:
   - Retention offer cost: **€50** per contacted customer
   - Offer success rate: **30%** of contacted churners stay
   - Value of a saved customer: **12 months** of their monthly charges
4. **Explainability:** SHAP values show which features push each customer's risk up or down.

## Results

**Cross-validation (training set)**

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| **Logistic Regression** | **0.847** | 0.659 |
| Random Forest | 0.845 | 0.655 |
| XGBoost | 0.845 | 0.661 |

**Held-out test set (1,409 customers), Logistic Regression at threshold 0.45**

| Metric | Value |
|---|---|
| ROC-AUC | 0.845 |
| Recall (churners reached) | 83% (309 of 374) |
| Precision (contacted customers who were churners) | 49% |
| **Estimated campaign profit** | **€51,953** |
| Profit if we contacted everyone | €27,524 |

Under these assumptions, targeting with the model **almost doubles campaign profit** compared with contacting every customer.

| Choosing the threshold by business value | What drives churn (SHAP) |
|---|---|
| ![Profit curve](reports/figures/profit_curve.png) | ![SHAP](reports/figures/shap_summary.png) |

### What I learned

- **A simple model can win.** Logistic regression matched XGBoost and Random Forest, and it's easier to explain to a retention team. The signal in this data is mostly linear (contract type, tenure, internet type), so complex models had little to add.
- **The threshold is a business decision.** The profit-optimal cut-off (0.45) trades lower precision for much higher recall, because missing a churner costs more than an unnecessary €50 offer.
- **Key churn drivers:** short tenure, month-to-month contracts, fibre-optic internet, electronic-check payment and paperless billing raise risk. Two-year contracts and long tenure lower it strongly.
- **Watch for correlated features.** In the linear model, `MonthlyCharges` appears to *reduce* risk once fibre internet and tenure are in the model, because these features overlap heavily. SHAP made this visible, and it's a reminder not to read single coefficients as causal effects.

## Dashboard features

- **Risk overview:** KPIs, risk by contract and tenure, global SHAP drivers
- **Retention target list:** filterable list of high-risk customers, revenue at risk, CSV export
- **What-if simulator:** change a customer's contract, tenure or services and see the churn probability update live

## Project structure

```
├── src/
│   ├── data.py          # loading, cleaning, feature engineering
│   └── train.py         # CV model comparison, profit threshold, test evaluation, SHAP
├── app/dashboard.py     # Streamlit dashboard
├── data/telco_churn.csv
├── reports/             # metrics.json, scored test customers, figures/
├── tests/
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
python src/train.py                 # ~15 s, writes models/ and reports/
streamlit run app/dashboard.py      # http://localhost:8501
pytest
```

## Next steps

- Use uplift modelling to target customers who would *respond* to an offer, not just those at risk
- Calibrate probabilities and run a sensitivity analysis on the cost assumptions
- Survival analysis to predict *when* a customer will churn

## Licence

MIT. See [`LICENSE`](LICENSE). Data sources and their licences are listed in [`data/README.md`](data/README.md).

---

**Vinay Kumar Dachepalli** · M.Sc. Data Science & Business Intelligence, ISM Munich · [LinkedIn](https://linkedin.com/in/vinay-kumar-dachepalli-653278287)
