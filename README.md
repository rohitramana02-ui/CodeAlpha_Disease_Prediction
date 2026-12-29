# Disease Prediction from Medical Data — CodeAlpha ML Internship (Task 4)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipelines-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB4223)](https://xgboost.readthedocs.io/)
[![Validation](https://img.shields.io/badge/Audit-Leakage%20Checked-2EA44F)](disease_prediction.py)

> **Research & Scope Disclaimer:** Built strictly for ML benchmarking, reproducible experimentation, and internship portfolio review. It is **not** a clinical diagnostic system and must not be used for medical triage or treatment decisions.

## Executive Summary
- **Cohorts Covered:** **Heart Disease** (UCI Cleveland, `n=303`), **Diabetes** (Public CSV, `n=768`), and **Breast Cancer** (`sklearn`, `n=569`), benchmarked in one run via `--dataset all`.
- **Models Required:** **Logistic Regression**, **SVM (RBF)**, **Random Forest**, and **XGBoost** inside leak-free `ColumnTransformer` pipelines.
- **Clinical Rigor:** Stratified 5-fold CV, **Brier-score calibration**, **threshold sensitivity sweeps** (`0.3`, `0.5`, `0.7`), and a **permuted-label leakage audit**.

## Methodology & Pipeline

```mermaid
flowchart LR
    A["1. Cohort Ingestion<br/>Heart | Diabetes | Breast Cancer<br/>(Local CSV -> Public URL -> Synthetic)"] --> B["2. Domain Hygiene<br/>?->NaN, Diabetes 0->NaN,<br/>Binary Target Mapping"]
    B --> C["3. Split First<br/>Stratified 80/20 Holdout<br/>(Test Set Isolated)"]
    C --> D["4. Fold-Scoped Preprocessing<br/>ColumnTransformer:<br/>Median/Mode Impute + Scale + OHE"]
    D --> E["5. Model Suite & 5-Fold CV<br/>LR | SVM-RBF | RF | XGBoost<br/>(StratifiedKFold on Train Only)"]
    E --> F["6. Audits & Calibration<br/>Permuted-Label Sanity Check,<br/>Brier Score, 0.3/0.5/0.7 Sweep"]
    F --> G["7. Artifact Export<br/>3 CSVs + 5 Root PNGs"]
```

### Stage-by-Stage Breakdown
| Stage | Implementation | Why It Matters |
| :--- | :--- | :--- |
| **1. Cohort Ingestion** | Local-first lookup in `data/`, public URL fetch for UCI Cleveland Heart (`n=303`) & Pima Diabetes (`n=768`), built-in `sklearn` Breast Cancer (`n=569`), deterministic synthetic fallback | Covers all 3 task cohorts in one `--dataset all` run while staying reproducible offline |
| **2. Domain Hygiene** | Parses `?`, `NA`, and blank markers as `NaN`; maps Heart `num` (`0–4`) to binary; converts implausible `0` values in Diabetes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) to `NaN` | Prevents corrupted zeros and string markers from skewing scalers and trees |
| **3. Stratified Holdout Split** | `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` **before** any imputation, scaling, or CV | Eliminates train-test leakage and preserves disease prevalence in both splits |
| **4. Leak-Free Preprocessing** | `ColumnTransformer` inside `sklearn.pipeline.Pipeline` — numeric: `SimpleImputer(median)` + `StandardScaler`; categorical: `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` | Fits statistics strictly inside each training fold, never on validation or test rows |
| **5. Models & Validation** | **LogisticRegression** (`class_weight="balanced"`), **SVM-RBF** (`probability=True`, balanced), **RandomForest** (350 trees, balanced subsample), **XGBoost** (260 trees, `max_depth=4`, `lr=0.05`) evaluated via `StratifiedKFold(n_splits=5)` | Benchmarks linear, kernel, bagged, and boosted families on identical folds using `ROC-AUC` |
| **6. Audits & Explainability** | **Shuffled-label check** (permuted `y_train` CV AUC), **Brier score + reliability curve**, **threshold sweep** (`0.3` / `0.5` / `0.7`), and **holdout permutation importance** (15 repeats) | Verifies zero target leakage (~0.50 chance AUC), evaluates probability quality, and exposes screening false-negative trade-offs |
| **7. Reproducible Export** | Saves `metrics_summary.csv`, `sanity_check.csv`, `threshold_sweep.csv`, and 5 root-level PNG charts | Keeps every metric and figure directly auditable on GitHub with zero broken image paths |

### Why Standard Accuracy Alone Is Not Enough Here
- **Imbalanced clinical risk:** Missing a positive case (False Negative) is typically far costlier than a follow-up test (False Positive), so **Recall**, **PR-AUC**, and the **0.3 vs. 0.5 vs. 0.7 threshold sweep** are reported alongside accuracy.
- **Calibration check:** A model can rank patients well (**ROC-AUC**) while outputting overconfident probabilities; **Brier score** and `calibration_curve.png` audit probability reliability.
- **Leakage proof:** Running the exact same CV pipeline on randomly permuted labels (`sanity_check.csv`) confirms performance collapses to near-chance (`~0.48–0.59`).

## Quickstart
```bash
git clone [https://github.com/rohitramana02-ui/CodeAlpha_Disease_Prediction.git](https://github.com/rohitramana02-ui/CodeAlpha_Disease_Prediction.git)
cd CodeAlpha_Disease_Prediction
pip install -r requirements.txt
python disease_prediction.py --dataset all
```

## Results & Leakage Audit

## Results & Leakage Audit

### Model Benchmark (`metrics_summary.csv`)
Cohorts: **Heart Disease** (UCI Cleveland, `n=303`), **Diabetes** (Public CSV, `n=768`), **Breast Cancer** (`sklearn`, `n=569`).

| Cohort | Model | CV AUC | Test Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heart` | LogisticRegression | 0.896±0.014 | 0.869 | 0.813 | 0.929 | 0.867 | 0.950 | 0.923 | 0.096 |
| `heart` | SVM_RBF | 0.880±0.022 | 0.836 | 0.750 | 0.964 | 0.844 | 0.945 | 0.925 | 0.105 |
| `heart` | RandomForest | 0.877±0.034 | 0.902 | 0.844 | 0.964 | 0.900 | 0.962 | 0.943 | 0.095 |
| `heart` | XGBoost | 0.856±0.025 | 0.885 | 0.818 | 0.964 | 0.885 | 0.948 | 0.902 | 0.089 |
| `diabetes` | LogisticRegression | 0.844±0.016 | 0.734 | 0.603 | 0.704 | 0.650 | 0.813 | 0.673 | 0.181 |
| `diabetes` | SVM_RBF | 0.833±0.034 | 0.773 | 0.702 | 0.611 | 0.654 | 0.815 | 0.683 | 0.166 |
| `diabetes` | RandomForest | 0.820±0.027 | 0.747 | 0.674 | 0.537 | 0.598 | 0.820 | 0.706 | 0.164 |
| `diabetes` | XGBoost | 0.807±0.028 | 0.753 | 0.648 | 0.648 | 0.648 | 0.832 | 0.687 | 0.167 |
| `breast_cancer` | LogisticRegression | 0.996±0.005 | 0.956 | 0.986 | 0.944 | 0.965 | 0.995 | 0.997 | 0.026 |
| `breast_cancer` | SVM_RBF | 0.996±0.003 | 0.965 | 0.986 | 0.958 | 0.972 | 0.994 | 0.997 | 0.026 |
| `breast_cancer` | RandomForest | 0.992±0.005 | 0.956 | 0.959 | 0.972 | 0.966 | 0.992 | 0.995 | 0.033 |
| `breast_cancer` | XGBoost | 0.994±0.005 | 0.956 | 0.947 | 0.986 | 0.966 | 0.995 | 0.997 | 0.028 |

### Leakage Sanity Check (`sanity_check.csv`)
Permuted-label 5-fold CV ROC-AUC stays near chance (~0.48–0.59), confirming no target leakage.

| Cohort | Model | Permuted-Label CV ROC-AUC (Mean ± Std) |
| :--- | :--- | :---: |
| `heart` | LogisticRegression | `0.5298 ± 0.0637` |
| `heart` | SVM_RBF | `0.5940 ± 0.0893` |
| `heart` | RandomForest | `0.5346 ± 0.0508` |
| `heart` | XGBoost | `0.5225 ± 0.0764` |
| `diabetes` | LogisticRegression | `0.4879 ± 0.0469` |
| `diabetes` | SVM_RBF | `0.4838 ± 0.0243` |
| `diabetes` | RandomForest | `0.5672 ± 0.0422` |
| `diabetes` | XGBoost | `0.5932 ± 0.0243` |
| `breast_cancer` | LogisticRegression | `0.5314 ± 0.0617` |
| `breast_cancer` | SVM_RBF | `0.4931 ± 0.0646` |
| `breast_cancer` | RandomForest | `0.5005 ± 0.0587` |
| `breast_cancer` | XGBoost | `0.4867 ± 0.0592`

### Threshold Sensitivity Highlights (`threshold_sweep.csv`)
- **Heart (`LogisticRegression`):** Moving from `0.5` to `0.3` lowers False Negatives from `2` to `0` (False Positives move from `6` to `13`).
- **Diabetes (`XGBoost`):** Moving from `0.5` to `0.3` lowers False Negatives from `19` to `13` (False Positives move from `19` to `24`).
- **Breast Cancer (`RandomForest`):** Moving from `0.5` to `0.3` lowers False Negatives from `2` to `1` (False Positives move from `3` to `5`).

### Key Takeaways
- **Heart Disease:** `RandomForest` achieves the highest holdout ROC-AUC (`0.962`) and F1 (`0.900`), while `XGBoost` has the sharpest calibration (`0.089` Brier).
- **Diabetes:** Higher Brier scores (`0.164–0.181`) and moderate recall reflect real metabolic overlap; lowering the cutoff from `0.5` to `0.3` cuts `XGBoost` false negatives from `19` to `13`.
- **Breast Cancer:** Near-ceiling separability across all four models (`0.992–0.995` ROC-AUC, `0.026–0.033` Brier).

## Visualizations
![Model Comparison](model_comparison.png)
![ROC Curves](roc_curves.png)
![Calibration Curve](calibration_curve.png)
![Confusion Matrix](disease_confusion_matrix.png)
![Permutation Feature Importance](feature_importance.png)

## Limitations & Next Steps
- **Cohort shift:** Models trained on one clinical cohort do not transfer directly to another without recalibration and external validation.

