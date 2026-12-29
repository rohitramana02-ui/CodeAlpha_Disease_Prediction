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

### Model Benchmark (`metrics_summary.csv`)
<!-- RESULTS_TABLE_START -->
| Cohort | Source | Model | CV ROC-AUC (Mean ± Std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Brier |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heart` | Heart Disease (UCI Cleveland, `n=303`) | LogisticRegression | `0.8963 ± 0.0141` | `0.8689` | `0.8125` | `0.9286` | `0.8667` | `0.9502` | `0.9227` | `0.0964` |
| `heart` | Heart Disease (UCI Cleveland, `n=303`) | SVM_RBF | `0.8797 ± 0.0215` | `0.8361` | `0.7500` | `0.9643` | `0.8438` | `0.9448` | `0.9253` | `0.1048` |
| `heart` | Heart Disease (UCI Cleveland, `n=303`) | RandomForest | `0.8770 ± 0.0339` | `0.9016` | `0.8438` | `0.9643` | `0.9000` | `0.9621` | `0.9433` | `0.0954` |
| `heart` | Heart Disease (UCI Cleveland, `n=303`) | XGBoost | `0.8562 ± 0.0250` | `0.8852` | `0.8182` | `0.9643` | `0.8852` | `0.9481` | `0.9018` | `0.0892` |
| `diabetes` | Diabetes (Public CSV, `n=768`) | LogisticRegression | `0.8444 ± 0.0161` | `0.7338` | `0.6032` | `0.7037` | `0.6496` | `0.8126` | `0.6727` | `0.1814` |
| `diabetes` | Diabetes (Public CSV, `n=768`) | SVM_RBF | `0.8327 ± 0.0344` | `0.7727` | `0.7021` | `0.6111` | `0.6535` | `0.8154` | `0.6832` | `0.1664` |
| `diabetes` | Diabetes (Public CSV, `n=768`) | RandomForest | `0.8202 ± 0.0274` | `0.7468` | `0.6744` | `0.5370` | `0.5979` | `0.8195` | `0.7058` | `0.1637` |
| `diabetes` | Diabetes (Public CSV, `n=768`) | XGBoost | `0.8071 ± 0.0277` | `0.7532` | `0.6481` | `0.6481` | `0.6481` | `0.8315` | `0.6865` | `0.1671` |
| `breast_cancer` | Breast Cancer (`sklearn`, `n=569`) | LogisticRegression | `0.9958 ± 0.0049` | `0.9561` | `0.9855` | `0.9444` | `0.9645` | `0.9954` | `0.9971` | `0.0260` |
| `breast_cancer` | Breast Cancer (`sklearn`, `n=569`) | SVM_RBF | `0.9964 ± 0.0033` | `0.9649` | `0.9857` | `0.9583` | `0.9718` | `0.9944` | `0.9965` | `0.0264` |
| `breast_cancer` | Breast Cancer (`sklearn`, `n=569`) | RandomForest | `0.9918 ± 0.0050` | `0.9561` | `0.9589` | `0.9722` | `0.9655` | `0.9922` | `0.9954` | `0.0332` |
| `breast_cancer` | Breast Cancer (`sklearn`, `n=569`) | XGBoost | `0.9937 ± 0.0049` | `0.9561` | `0.9467` | `0.9861` | `0.9660` | `0.9954` | `0.9973` | `0.0279` |
<!-- RESULTS_TABLE_END -->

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

## Visualizations
![Model Comparison](model_comparison.png)
![ROC Curves](roc_curves.png)
![Calibration Curve](calibration_curve.png)
![Confusion Matrix](disease_confusion_matrix.png)
![Permutation Feature Importance](feature_importance.png)

## Limitations & Next Steps
- **Cohort shift:** Models trained on one clinical cohort do not transfer directly to another without recalibration and external validation.

