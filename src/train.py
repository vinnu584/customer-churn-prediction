"""Train, compare and explain churn models, and pick a profit-maximising decision threshold.

Steps:
    1. Stratified train/test split (80/20).
    2. Compare Logistic Regression, Random Forest and XGBoost with 5-fold CV (ROC-AUC, PR-AUC).
    3. Choose the decision threshold that maximises retention-campaign profit, using
       out-of-fold predictions on the training set (the test set is never used for tuning).
    4. Evaluate the chosen model once on the test set; explain it with SHAP.

Usage:
    python src/train.py
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import BINARY, CATEGORICAL, FEATURES, NUMERIC, TARGET, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIGS, MODELS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "models"
RANDOM_STATE = 42

# ---- Business assumptions for the retention campaign (stated openly in the README) ----
OFFER_COST = 50  # € cost of a retention offer (e.g. discount) per contacted customer
SUCCESS_RATE = 0.30  # share of contacted churners who stay because of the offer
VALUE_MONTHS = 12  # value of a saved customer = 12 months of their monthly charges


def preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num, NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def make_models(scale_pos_weight: float):
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", preprocessor(scale=True)),
                ("clf", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=400,
                        learning_rate=0.03,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=2,
                    ),
                ),
            ]
        ),
    }


def campaign_profit(y_true, proba, monthly_charges, threshold):
    """Profit of contacting every customer whose churn probability >= threshold."""
    target = proba >= threshold
    saved_value = SUCCESS_RATE * VALUE_MONTHS * monthly_charges
    gain = np.where(y_true == 1, saved_value, 0.0)
    return float(np.sum(target * (gain - OFFER_COST)))


def best_threshold(y_true, proba, monthly_charges):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    profits = [campaign_profit(y_true, proba, monthly_charges, t) for t in grid]
    i = int(np.argmax(profits))
    return float(grid[i]), grid, profits


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test, mc_train, mc_test, id_train, id_test = train_test_split(
        X, y, df["MonthlyCharges"], df["customerID"], test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Customers: {len(df):,} | churn rate {y.mean():.1%}")

    spw = (y_train == 0).sum() / (y_train == 1).sum()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results, oof = {}, {}
    for name, model in make_models(spw).items():
        oof[name] = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_results[name] = {
            "cv_roc_auc": round(roc_auc_score(y_train, oof[name]), 4),
            "cv_pr_auc": round(average_precision_score(y_train, oof[name]), 4),
        }
        print(
            f"{name:20s} CV ROC-AUC {cv_results[name]['cv_roc_auc']:.3f} | PR-AUC {cv_results[name]['cv_pr_auc']:.3f}"
        )

    best_name = max(cv_results, key=lambda n: cv_results[n]["cv_roc_auc"])
    threshold, grid, profits = best_threshold(y_train.values, oof[best_name], mc_train.values)
    print(f"Selected model: {best_name} | profit-optimal threshold {threshold:.2f}")

    model = make_models(spw)[best_name].fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    profit_model = campaign_profit(y_test.values, proba, mc_test.values, threshold)
    profit_all = campaign_profit(y_test.values, np.ones_like(proba), mc_test.values, 0.5)
    test = {
        "model": best_name,
        "threshold": threshold,
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "customers_contacted": int(tp + fp),
        "churners_reached": int(tp),
        "churners_missed": int(fn),
        "campaign_profit_eur": round(profit_model),
        "profit_if_contacting_everyone_eur": round(profit_all),
        "n_test": int(len(y_test)),
    }
    print(json.dumps(test, indent=2))
    (REPORTS / "metrics.json").write_text(
        json.dumps(
            {
                "assumptions": {
                    "offer_cost_eur": OFFER_COST,
                    "success_rate": SUCCESS_RATE,
                    "value_months": VALUE_MONTHS,
                },
                "cross_validation": cv_results,
                "test": test,
            },
            indent=2,
        )
    )

    # ---- figures ----
    fig, ax = plt.subplots(figsize=(6, 5))
    for name in cv_results:
        m = make_models(spw)[name].fit(X_train, y_train)
        RocCurveDisplay.from_estimator(m, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves on the test set")
    plt.tight_layout()
    plt.savefig(FIGS / "roc_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(grid, np.array(profits) / 1000, color="#2a6f97")
    plt.axvline(threshold, color="#c0392b", linestyle="--", label=f"chosen threshold = {threshold:.2f}")
    plt.xlabel("Contact customers with churn probability ≥ threshold")
    plt.ylabel("Campaign profit (k€, training CV)")
    plt.title("Choosing the decision threshold by business value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGS / "profit_curve.png", dpi=150)
    plt.close()

    # ---- SHAP explanations ----
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    X_test_t = pd.DataFrame(prep.transform(X_test), columns=prep.get_feature_names_out())
    X_test_t.columns = [c.split("__", 1)[1] for c in X_test_t.columns]
    if best_name == "Logistic Regression":
        X_train_t = pd.DataFrame(prep.transform(X_train), columns=X_test_t.columns)
        explainer = shap.LinearExplainer(clf, X_train_t)
    else:
        explainer = shap.TreeExplainer(clf)
    sv = explainer(X_test_t)
    if sv.values.ndim == 3:  # random forest returns one set per class
        sv = sv[:, :, 1]
    plt.figure()
    shap.plots.beeswarm(sv, max_display=12, show=False)
    plt.title("What drives churn risk (SHAP)")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- save artifacts for the dashboard ----
    scored = X_test.copy()
    scored.insert(0, "customerID", id_test.values)
    scored["churn_actual"] = y_test.values
    scored["churn_probability"] = proba
    scored["contact"] = pred
    scored.sort_values("churn_probability", ascending=False).to_csv(REPORTS / "test_scored_customers.csv", index=False)
    with open(MODELS / "churn_model.pkl", "wb") as f:
        pickle.dump({"model": model, "features": FEATURES, "threshold": threshold, "model_name": best_name}, f)
    print("Saved model, metrics, figures and scored customers.")


if __name__ == "__main__":
    main()
