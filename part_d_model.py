"""Part D: Leakage scan, 16-model CV comparison, imbalance handling, cost-optimal threshold, OOF scoring."""
import json
import os

from imblearn.over_sampling import SMOTE
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]


def load_dataset():
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    candidates = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES
    X = pd.get_dummies(df[candidates], columns=CATEGORICAL_CANDIDATES, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Task 1: Split and lazy baseline
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_info = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    # Task 2: Leakage scan (9 numeric candidates + 2 leak candidates = 11 rows)
    leak_rows = []
    scan_cols = list(NUMERIC_CANDIDATES) + ["retention_offer_declined", "cancellation_reason"]
    for col in scan_cols:
        if col == "cancellation_reason":
            vals = df[col].fillna("").astype(str).str.strip().ne("").astype(float).to_numpy()
        else:
            s = pd.to_numeric(df[col], errors="coerce")
            vals = s.fillna(s.median()).to_numpy(dtype=float)
        auc = float(roc_auc_score(y, vals))
        dir_free_auc = max(auc, 1.0 - auc)
        leak_rows.append({
            "feature": col,
            "single_feature_auc": round(dir_free_auc, 4),
            "flagged": bool(dir_free_auc >= 0.90),
        })
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Compare clean LR vs LR with leaks on the same train/test split
    X_with_leaks = X.copy()
    X_with_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_with_leaks["cancellation_reason"] = (
        df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
    )
    Xl_train, Xl_test = X_with_leaks.loc[X_train.index], X_with_leaks.loc[X_test.index]

    leak_comp = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", Xl_train, Xl_test)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        other_coefs = np.delete(abs_coefs, max_idx)
        leak_comp.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "largest_abs_coefficient": round(float(abs_coefs[max_idx]), 4),
            "median_abs_other_coefficients": round(float(np.median(other_coefs)), 4),
        })
    pd.DataFrame(leak_comp).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: Compare 16 model families via 5-fold Stratified CV on training rows
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]
    comp_rows = []
    for name, est in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_m = float(np.mean(res["test_f1"]))
        f1_s = float(np.std(res["test_f1"], ddof=1))
        auc_m = float(np.mean(res["test_roc_auc"]))
        auc_s = float(np.std(res["test_roc_auc"], ddof=1))
        comp_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_m, 4),
            "cv_f1_std": round(f1_s, 4),
            "cv_auc_mean": round(auc_m, 4),
            "cv_auc_std": round(auc_s, 4),
            "cv_auc_low": round(auc_m - 2.0 * auc_s, 4),
            "cv_auc_high": round(auc_m + 2.0 * auc_s, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: Imbalance strategies on scaled training rows
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    lr_none = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr_scaled, y_train)
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_tr_scaled, y_train)
    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_tr_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=42).fit(X_smote, y_smote)

    split_info["smote_train_rows"] = int(len(X_smote))
    split_info["smote_train_churners"] = int(y_smote.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    imb_rows = []
    for strat, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_smote)]:
        preds = clf.predict(X_te_scaled)
        probs = clf.predict_proba(X_te_scaled)[:, 1]
        imb_rows.append({
            "strategy": strat,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # Task 5: Cost-based threshold optimization on test rows using plain LR
    test_probs = lr_none.predict_proba(X_te_scaled)[:, 1]
    y_test_arr = y_test.to_numpy()
    thresh_rows = []
    for i in range(13):
        thr = round(0.10 + 0.05 * i, 2)
        contacted = test_probs >= thr
        tp = int(np.sum(contacted & (y_test_arr == 1)))
        fp = int(np.sum(contacted & (y_test_arr == 0)))
        fn = int(np.sum((~contacted) & (y_test_arr == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_val = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * 0.35 * 4800.0 - (tp + fp) * 500.0
        thresh_rows.append({
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1_val, 4),
            "net_value_inr": round(net_val, 2),
        })
    t_df = pd.DataFrame(thresh_rows)
    t_df.to_csv("outputs/threshold_table.csv", index=False)

    best_val_row = t_df.loc[t_df["net_value_inr"].idxmax()]
    max_f1 = t_df["f1"].max()
    best_f1_row = t_df.loc[t_df["f1"] == max_f1].sort_values("threshold").iloc[0]
    chosen_T = float(best_val_row["threshold"])
    chosen_out = {
        "threshold": chosen_T,
        "net_value_inr": float(best_val_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    # Task 6: LR coefficients + OOF scoring across all 2,388 subscribers
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": np.round(lr_none.coef_[0], 4),
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    rounded_probs = np.round(oof_probs, 4)
    bands = np.where(
        rounded_probs >= chosen_T,
        "High",
        np.where(rounded_probs >= chosen_T / 2.0, "Medium", "Low"),
    )
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": rounded_probs,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    scores_with_y = scores_df.assign(churned=y)
    rows_per_band = {}
    churn_rate_per_band = {}
    for b in ["High", "Medium", "Low"]:
        sub_b = scores_with_y.loc[scores_with_y["risk_band"] == b]
        rows_per_band[b] = int(len(sub_b))
        churn_rate_per_band[b] = round(float(sub_b["churned"].mean()), 4) if len(sub_b) > 0 else 0.0

    summary_out = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": chosen_T,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"Part D complete: OOF AUC={summary_out['oof_roc_auc']}, T={chosen_T}, net_value=INR {chosen_out['net_value_inr']:.0f}")


if __name__ == "__main__":
    main()
