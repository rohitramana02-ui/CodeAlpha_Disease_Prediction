from __future__ import annotations

import argparse
from pathlib import Path
from urllib.error import URLError

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DATASET_URLS: dict[str, list[str]] = {
    "diabetes": [
        "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
    ],
    "heart": [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    ],
}

HEART_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]


def _clean_binary_target(series: pd.Series) -> pd.Series:
    if series.dtype == object or str(series.dtype).startswith("string"):
        cleaned = series.astype(str).str.strip().str.lower()
        return cleaned.isin({"1", "m", "malignant", "yes", "true", "positive", "disease"}).astype(int)
    vals = pd.to_numeric(series, errors="coerce").fillna(0)
    return (vals > 0).astype(int)


def _find_local_match(data_dir: Path, keywords: tuple[str, ...]) -> Path | None:
    if not data_dir.exists():
        return None
    for path in sorted(data_dir.rglob("*.csv")):
        lower = path.name.lower()
        if any(k in lower for k in keywords):
            return path
    return None


def _synthetic_cohort(name: str, seed: int) -> tuple[pd.DataFrame, pd.Series, str]:
    rng = np.random.default_rng(seed)
    X_arr, y_arr = make_classification(
        n_samples=900,
        n_features=9,
        n_informative=6,
        n_redundant=2,
        weights=[0.55, 0.45],
        class_sep=0.85,
        random_state=seed,
    )
    cols = [
        "age_years",
        "resting_bp",
        "cholesterol_or_glucose",
        "bmi",
        "biomarker_1",
        "biomarker_2",
        "biomarker_3",
        "symptom_index_1",
        "symptom_index_2",
    ]
    X = pd.DataFrame(X_arr, columns=cols)
    X["age_years"] = np.clip(X["age_years"] * 12 + 54, 22, 88).round(1)
    X["bmi"] = np.clip(X["bmi"] * 4.5 + 27, 16, 48).round(1)
    X["sex"] = np.where(rng.random(len(X)) < 0.5, "F", "M")
    return X, pd.Series(y_arr, name="target"), f"{name} (Synthetic Fallback, n=900)"


def load_cohort(name: str, data_dir: Path) -> tuple[pd.DataFrame, pd.Series, str]:
    if name == "breast_cancer":
        local_bc = _find_local_match(data_dir, ("cancer", "breast", "wdbc"))
        if local_bc is not None:
            df = pd.read_csv(local_bc, na_values=["?", "NA", "N/A", ""])
            target_col = next(
                (c for c in ["diagnosis", "target", "Outcome", "class", "label"] if c in df.columns),
                df.columns[-1],
            )
            y = _clean_binary_target(df[target_col])
            X = df.drop(columns=[c for c in [target_col, "id", "ID"] if c in df.columns])
            return X, y, f"Breast Cancer (Local CSV: {local_bc.name}, n={len(df)})"
        bunch = load_breast_cancer(as_frame=True)
        return bunch.data, bunch.target.astype(int), f"Breast Cancer (sklearn, n={len(bunch.target)})"

    if name == "diabetes":
        local_diab = _find_local_match(data_dir, ("diab", "pima", "outcome"))
        df: pd.DataFrame | None = None
        source = ""
        if local_diab is not None:
            df = pd.read_csv(local_diab, na_values=["?", "NA", "N/A", ""])
            source = f"Diabetes (Local CSV: {local_diab.name}, n={len(df)})"
        else:
            for url in DATASET_URLS["diabetes"]:
                try:
                    df = pd.read_csv(url, na_values=["?", "NA", "N/A", ""])
                    source = f"Diabetes (Public CSV, n={len(df)})"
                    break
                except (URLError, OSError, ValueError):
                    df = None
        if df is None:
            return _synthetic_cohort("Diabetes", seed=404)

        target_col = next(
            (c for c in ["Outcome", "outcome", "target", "class", "label"] if c in df.columns),
            df.columns[-1],
        )
        y = _clean_binary_target(df[target_col])
        X = df.drop(columns=[target_col]).copy()
        zero_as_na = [
            c for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"] if c in X.columns
        ]
        if zero_as_na:
            X[zero_as_na] = X[zero_as_na].replace(0, np.nan)
        return X, y, source

    if name == "heart":
        local_heart = _find_local_match(data_dir, ("heart", "cleveland", "hd"))
        df = None
        source = ""
        if local_heart is not None:
            df = pd.read_csv(local_heart, na_values=["?", "NA", "N/A", ""])
            if "target" not in df.columns and "num" not in df.columns and len(df.columns) == 14:
                df = pd.read_csv(local_heart, header=None, names=HEART_COLUMNS, na_values=["?", "NA", "N/A", ""])
            source = f"Heart Disease (Local CSV: {local_heart.name}, n={len(df)})"
        else:
            for url in DATASET_URLS["heart"]:
                try:
                    df = pd.read_csv(url, header=None, names=HEART_COLUMNS, na_values=["?", "NA", "N/A", ""])
                    source = f"Heart Disease (UCI Cleveland, n={len(df)})"
                    break
                except (URLError, OSError, ValueError):
                    df = None
        if df is None:
            return _synthetic_cohort("Heart Disease", seed=405)

        target_col = next(
            (c for c in ["target", "num", "Outcome", "class", "label"] if c in df.columns),
            df.columns[-1],
        )
        y = _clean_binary_target(df[target_col])
        X = df.drop(columns=[target_col]).copy()
        return X, y, source

    return _synthetic_cohort("Clinical", seed=42)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = [
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        )
    ]
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def run_single_cohort(
    cohort_name: str,
    data_dir: Path,
    out_dir: Path,
    save_charts: bool,
) -> tuple[list[dict], list[dict], list[dict]]:
    X, y, source_label = load_cohort(cohort_name, data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2500, class_weight="balanced"),
        "SVM_RBF": SVC(C=1.5, kernel="rbf", probability=True, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=350, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=260,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    rng = np.random.default_rng(42)
    y_perm = pd.Series(rng.permutation(y_train.to_numpy()), index=y_train.index)

    metrics_rows: list[dict] = []
    threshold_rows: list[dict] = []
    sanity_rows: list[dict] = []
    fitted: dict[str, Pipeline] = {}
    probs_map: dict[str, np.ndarray] = {}

    for name, clf in models.items():
        pipe_cv = Pipeline([("prep", build_preprocessor(X_train)), ("clf", clf)])
        cv_scores = cross_val_score(pipe_cv, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        perm_scores = cross_val_score(pipe_cv, X_train, y_perm, cv=cv, scoring="roc_auc", n_jobs=-1)

        sanity_rows.append({
            "Cohort": cohort_name,
            "Model": name,
            "Permuted_Label_CV_ROC_AUC_Mean": round(float(perm_scores.mean()), 4),
            "Permuted_Label_CV_ROC_AUC_Std": round(float(perm_scores.std()), 4),
        })

        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe

        y_prob = pipe.predict_proba(X_test)[:, 1]
        probs_map[name] = y_prob
        y_pred_05 = (y_prob >= 0.5).astype(int)

        metrics_rows.append({
            "Cohort": cohort_name,
            "Source": source_label,
            "Model": name,
            "CV_ROC_AUC_Mean": round(float(cv_scores.mean()), 4),
            "CV_ROC_AUC_Std": round(float(cv_scores.std()), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, y_pred_05)), 4),
            "Test_Precision": round(float(precision_score(y_test, y_pred_05, zero_division=0)), 4),
            "Test_Recall": round(float(recall_score(y_test, y_pred_05, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_test, y_pred_05, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
            "Brier_Score": round(float(brier_score_loss(y_test, y_prob)), 4),
        })

        for thr in (0.3, 0.5, 0.7):
            pred_t = (y_prob >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, pred_t, labels=[0, 1]).ravel()
            threshold_rows.append({
                "Cohort": cohort_name,
                "Model": name,
                "Threshold": thr,
                "Precision": round(float(precision_score(y_test, pred_t, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, pred_t, zero_division=0)), 4),
                "F1": round(float(f1_score(y_test, pred_t, zero_division=0)), 4),
                "False_Negatives": int(fn),
                "False_Positives": int(fp),
            })

    if save_charts:
        metrics_df = pd.DataFrame(metrics_rows).sort_values("Test_ROC_AUC", ascending=False)

        plt.figure(figsize=(9.5, 4.8))
        melted = metrics_df.melt(
            id_vars="Model",
            value_vars=["Test_Accuracy", "Test_F1", "Test_ROC_AUC", "Test_PR_AUC"],
            var_name="Metric",
            value_name="Score",
        )
        sns.barplot(data=melted, x="Model", y="Score", hue="Metric")
        plt.ylim(0, 1.08)
        plt.title(f"Classifier Benchmark — {source_label}")
        plt.tight_layout()
        plt.savefig(out_dir / "model_comparison.png", dpi=160)
        plt.close()

        plt.figure(figsize=(7.2, 5.2))
        for name, y_prob in probs_map.items():
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, y_prob):.3f})")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate (Recall)")
        plt.title(f"Holdout ROC Curves — {cohort_name}")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(out_dir / "roc_curves.png", dpi=160)
        plt.close()

        plt.figure(figsize=(7.2, 5.2))
        for name, y_prob in probs_map.items():
            prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=5, strategy="quantile")
            plt.plot(prob_pred, prob_true, marker="o", label=name)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Fraction of Positives")
        plt.title(f"Calibration Curve — {cohort_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "calibration_curve.png", dpi=160)
        plt.close()

        best_name = metrics_df.iloc[0]["Model"]
        cm = confusion_matrix(y_test, (probs_map[best_name] >= 0.5).astype(int), labels=[0, 1])
        plt.figure(figsize=(5.6, 4.6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Negative (0)", "Positive (1)"],
            yticklabels=["Negative (0)", "Positive (1)"],
        )
        plt.title(f"Confusion Matrix (thr=0.5) — {best_name} [{cohort_name}]")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(out_dir / "disease_confusion_matrix.png", dpi=160)
        plt.close()

        perm = permutation_importance(
            fitted[best_name],
            X_test,
            y_test,
            n_repeats=15,
            random_state=42,
            scoring="roc_auc",
        )
        imp_df = (
            pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean})
            .sort_values("Importance", ascending=False)
            .head(10)
        )
        plt.figure(figsize=(8.4, 4.8))
        sns.barplot(data=imp_df, x="Importance", y="Feature")
        plt.title(f"Top 10 Permutation Importances — {best_name} [{cohort_name}]")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_importance.png", dpi=160)
        plt.close()

    return metrics_rows, threshold_rows, sanity_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeAlpha Task 4: Multi-Cohort Disease Prediction")
    parser.add_argument(
        "--dataset",
        choices=["all", "heart", "diabetes", "breast_cancer", "synthetic"],
        default="all",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cohorts = ["heart", "diabetes", "breast_cancer"] if args.dataset == "all" else [args.dataset]

    all_metrics: list[dict] = []
    all_thresholds: list[dict] = []
    all_sanity: list[dict] = []

    for idx, cohort in enumerate(cohorts):
        # Render root charts from the first cohort (heart in --dataset all) or the single chosen cohort
        m_rows, t_rows, s_rows = run_single_cohort(
            cohort_name=cohort,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            save_charts=(idx == 0),
        )
        all_metrics.extend(m_rows)
        all_thresholds.extend(t_rows)
        all_sanity.extend(s_rows)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(args.out_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(all_thresholds).to_csv(args.out_dir / "threshold_sweep.csv", index=False)
    pd.DataFrame(all_sanity).to_csv(args.out_dir / "sanity_check.csv", index=False)

    print(metrics_df.to_string(index=False))
    print("\n[Sanity Check — Permuted Labels]")
    print(pd.DataFrame(all_sanity).to_string(index=False))
    print(f"\n[OK] Saved CSVs and charts to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
