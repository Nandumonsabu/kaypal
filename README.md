# kaypal
credit analysis
# Credit Scoring Model: Predicting 90+ Days Past Due (90 DPD)

A machine learning pipeline that estimates the probability that a loan applicant will default (90+ days past due) and converts that probability into a points-based credit score with risk bands.

**Notebook:** [`notebooks/01_credit_scoring.ipynb`](notebooks/01_credit_scoring.ipynb)

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Data Leakage and Fairness Notes](#data-leakage-and-fairness-notes)
- [Limitations](#limitations)
- [Author](#author)

---

## Overview

Lenders need to decide quickly whether to approve a loan and at what risk level. This project builds and compares several classification models to predict loan default, then transforms predicted probabilities into a scorecard-style credit score.

**Key steps**

1. Load and clean applicant data
2. Exploratory data analysis (EDA)
3. Preprocessing (imputation, scaling, one-hot encoding)
4. Train and compare Logistic Regression, Random Forest and Gradient Boosting
5. Evaluate with AUC, Gini, KS and a confusion matrix
6. Identify the main drivers of default risk
7. Convert probability of default (PD) into a credit score and risk bands

---

## Dataset

The dataset contains loan applications with applicant, behavioural and loan-level features.

| Group | Example columns |
|---|---|
| Demographics | `age`, `gender`, `state`, `city_tier` |
| Employment and income | `employment_type`, `monthly_income`, `months_current_job` |
| Credit bureau | `bureau_score`, `num_active_loans`, `existing_emi` |
| Alternative / digital data | `salary_credit_regular`, `upi_txn_count_3m`, `avg_monthly_upi_inflow`, `upi_inflow_cv`, `bill_payment_ontime_ratio` |
| Device signals | `device_os`, `device_age_months`, `num_lending_apps_installed` |
| Loan terms | `loan_purpose`, `loan_amount`, `tenure_months`, `interest_rate` |
| **Target** | `default_90dpd` (1 = defaulted, 0 = repaid) |

> The raw data file is not included in this repository. Place your file in the `data/` folder (see [Getting Started](#getting-started)).

**Excluded from modelling**

| Column | Reason |
|---|---|
| `application_id` | Identifier, no predictive value |
| `application_date` | Raw date string; used only for an optional out-of-time split |
| `collection_calls_count` | Data leakage: recorded after delinquency begins |

---

## Methodology

**Preprocessing**

- Numeric features: median imputation, then standard scaling
- Categorical features: most-frequent imputation, then one-hot encoding
- All steps are wrapped in a scikit-learn `Pipeline`, so test data never influences the fitted transformers

**Models compared**

| Model | Notes |
|---|---|
| Logistic Regression | Interpretable baseline, `class_weight="balanced"` |
| Random Forest | 300 trees, `class_weight="balanced"` |
| Gradient Boosting | Default scikit-learn settings |

**Validation**

- 75/25 stratified train-test split (or an optional out-of-time split by `application_date`)
- 5-fold stratified cross-validation on the training set, scored by ROC-AUC

**Score conversion**

Probability of default is mapped to a score with standard scorecard scaling:

```
Score = Offset + Factor × ln((1 − PD) / PD)
Factor = PDO / ln(2)
Offset = Base Score − Factor × ln(Base Odds)
```

Defaults: Base Score = 600, Base Odds = 50:1, PDO (points to double the odds) = 20. Higher score means lower risk.

---

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| **ROC-AUC** | Ability to rank defaulters above non-defaulters |
| **Gini** | `2 × AUC − 1`, common in credit risk reporting |
| **KS statistic** | Maximum separation between cumulative good and bad distributions |
| **Confusion matrix** | Errors at the Youden-optimal threshold |
| **Decile default rates** | Default rate should fall steadily as score rises |

Accuracy is not used as a headline metric because default data is usually imbalanced.

---

## Results

> Fill this in after running the notebook.

| Model | CV AUC | Test AUC | Gini |
|---|---|---|---|
| Logistic Regression | – | – | – |
| Random Forest | – | – | – |
| Gradient Boosting | – | – | – |

- **Best model:** _to be filled_
- **KS statistic:** _to be filled_
- **Top risk drivers:** _to be filled_

---

## Project Structure

```
.
├── data/
│   └── your_file.csv            # not tracked; add your dataset here
├── notebooks/
│   └── 01_credit_scoring.ipynb  # full analysis
├── requirements.txt
└── README.md
```

---

## Getting Started

**Prerequisites:** Python 3.9+ and Jupyter.

```bash
# 1. Clone the repository
git clone https://github.com/cbscusat/S4-2627-W1.git
cd S4-2627-W1

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook
```

**`requirements.txt`**

```
numpy
pandas
matplotlib
seaborn
scikit-learn
openpyxl
jupyter
```

---

## Usage

1. Put your dataset in `data/`.
2. Open `notebooks/01_credit_scoring.ipynb`.
3. Edit the settings cell:

   ```python
   DATA_PATH = "data/your_file.csv"
   TARGET    = "default_90dpd"
   ID_COLS   = ["application_id", "application_date", "collection_calls_count"]
   ```

4. Run **Kernel → Restart & Run All**.

**Scoring new applicants**

```python
new_df = pd.read_csv("data/new_applicants.csv")   # same feature columns, no target
new_df["PD"] = best.predict_proba(new_df)[:, 1]
new_df["score"] = prob_to_score(new_df["PD"])
```

---

## Data Leakage and Fairness Notes

- **Leakage:** features recorded after the lending decision (such as `collection_calls_count`) must not be used, since they would inflate performance and fail in production.
- **Possible pricing leakage:** if `interest_rate` was assigned using an earlier risk assessment, consider removing it.
- **Protected attributes:** `gender` is present in the data. Many lenders and regulators discourage using protected attributes in credit decisions. Consider excluding it and reviewing model outcomes across groups.
- **Alternative data:** UPI and device-based features should be used with consent and in line with applicable data protection rules (for example, India's DPDP Act, 2023).

---

## Limitations

- Performance is estimated on a single hold-out set; results can vary with the split.
- No reject inference: the data only includes applicants who were approved and observed.
- Default thresholds and score scaling are illustrative and should be calibrated to a lender's risk appetite.
- Models are not tuned beyond sensible defaults; hyperparameter search and calibration are natural next steps.

**Possible extensions:** Weight of Evidence (WoE) binning with Information Value, probability calibration, SHAP explanations, XGBoost / LightGBM, and a population stability index (PSI) check.

---

## Author

**Nandumon Sabu**
M.Sc. Econometrics and Financial Technology, Cochin University of Science and Technology

---

## License

Add a license of your choice (for example, MIT) before making the repository public.
