# Data

| | |
|---|---|
| **Dataset** | Telco Customer Churn (IBM sample data set) |
| **Source** | [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) |
| **Licence** | Apache 2.0 |
| **Content** | 7,043 customers of a fictional telecom provider, created by IBM as a realistic sample data set |
| **File** | `telco_churn.csv` (~1 MB, committed) |

## Columns

| Group | Columns |
|---|---|
| Target | `Churn`: customer left within the last month (Yes/No) |
| Demographics | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure` (months), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |

## Known data issues

- `TotalCharges` is blank for 11 customers with `tenure = 0`, because they haven't been billed yet. These are set to 0 in `src/data.py`.
