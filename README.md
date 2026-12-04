# LoanTap Personal Loan Underwriting & Default Risk Prediction

## Project Overview
This project presents an end-to-end Exploratory Data Analysis (EDA), feature engineering pipeline, and **Logistic Regression** credit-risk modeling study for **LoanTap** personal loan applications. Using a dataset of **396,030 historical loan records** across **27 applicant, credit-bureau, and loan-structure features**, the analysis investigates key drivers of loan default (`Charged Off` vs. `Fully Paid`) and evaluates classification threshold trade-offs using **ROC-AUC**, **Precision-Recall (PR-AUC)**, and **Confusion Matrix** cost optimization to balance credit loss (NPA) prevention against customer approval rates.

---

## Business Problem & Objectives
LoanTap's underwriting team needs an interpretable, probability-calibrated credit-scoring model to evaluate personal loan applicants and determine optimal credit extension, repayment tenure (`36 months` vs. `60 months`), and pricing strategies:
1. **Risk Driver Identification:** Which credit bureau, borrower capacity, and loan structure variables most strongly differentiate `Fully Paid` borrowers from `Charged Off` defaulters?
2. **Preprocessing & Multicollinearity Control:** How should missing values, skewed financial distributions, high-cardinality text fields, and collinear features (`loan_amnt` vs. `installment`, `open_acc` vs. `total_acc`) be engineered for linear modeling?
3. **Model Calibration & Discrimination:** How well does a regularized Logistic Regression pipeline (`StandardScaler` + `LogisticRegression` tuned via `GridSearchCV`) rank borrower default risk?
4. **Threshold & Policy Optimization:** How should classification probability thresholds be adjusted to minimize false positives (rejecting creditworthy borrowers) versus minimizing false negatives (approving high-risk NPAs)?

---

## Dataset Summary
* **Dataset Source:** [LoanTap Dataset on Kaggle](https://www.kaggle.com/datasets/yekahaaagayeham/loantap-data)
* **Total Records:** 396,030 loan applications
* **Features:** 27 raw columns (`loan_amnt`, `term`, `int_rate`, `installment`, `grade`, `sub_grade`, `emp_title`, `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `issue_d`, `loan_status`, `purpose`, `title`, `dti`, `earliest_cr_line`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `initial_list_status`, `application_type`, `mort_acc`, `pub_rec_bankruptcies`, `address`)
* **Data Integrity:** 0 duplicate records; missing values in `mort_acc` ($9.54\%$), `emp_title` ($5.79\%$), `emp_length` ($4.62\%$), `title` ($0.44\%$), `pub_rec_bankruptcies` ($0.14\%$), and `revol_util` ($0.07\%$) handled via domain-aware imputation
* **Key Distributions:**
  * **Target Class (`loan_status`):** $80.39\%$ `Fully Paid` ($318,357$) vs. $19.61\%$ `Charged Off` ($77,673$) — moderate class imbalance ($4.1:1$)
  * **Loan Term (`term`):** $76.26\%$ `36 months` vs. $23.74\%$ `60 months`
  * **Home Ownership:** $48.95\%$ `MORTGAGE`, $40.35\%$ `RENT`, $10.66\%$ `OWN`
  * **Top Loan Purposes:** `debt_consolidation` ($59.21\%$) and `credit_card` ($20.96\%$) account for over $80\%$ of all applications

---

## Key Findings & Analytical Insights

### 1. Interest Rate, Loan Grade & Tenure Risk
* **Interest Rate (`int_rate`):** Defaulted loans carry a noticeably higher mean interest rate ($15.88\%$) than repaid loans ($13.10\%$).
* **Sub-Grade Progression:** Default rates climb monotonically from **$6.28\%$ in Grade A** to **$37.68\%$ in Grade G**, validating LoanTap's internal risk-tiering structure.
* **Repayment Tenure (`term`):** `60-month` loans exhibit more than double the default rate (**$31.93\%$**) compared to `36-month` loans (**$15.77\%$**).

### 2. Borrower Debt Capacity & Geographic Patterns
* **Debt-to-Income (`dti`) & Utilization (`revol_util`):** Higher DTI ratios and revolving credit utilization correlate positively with default risk, whereas higher `annual_inc` and `mort_acc` (mortgage accounts) act as protective stability signals.
* **Geographic Variation (`addr_state`):** Extraction of 2-letter state codes from `address` reveals regional default variation across U.S. states, justifying state-level risk encoding.

### 3. Feature Engineering & Preprocessing Impact
* **Multicollinearity Resolution:** Dropped `installment` ($r = 0.95$ with `loan_amnt`) and redundant `grade` (captured granularly by `sub_grade`), while preserving `total_acc` alongside `open_acc` to retain credit-history depth.
* **Flag & Domain Features:** Created binary derogatory flags (`pub_rec_flag`, `bankruptcy_flag`), extracted `credit_history_years` from `earliest_cr_line`, parsed `zip_code` and `addr_state`, and removed post-origination leakage (`issue_d`).

### 4. Model Performance & Threshold Trade-Offs
* **ROC-AUC & PR-AUC:** The tuned Logistic Regression pipeline achieves strong rank-ordering across imbalanced classes, outperforming a random baseline (`PR-AUC` baseline $= 0.1961$).
* **Default Threshold ($0.50$) vs. Tuned Cutoffs:**
  * **Standard Cutoff ($0.50$):** Prioritizes overall accuracy and high precision on predicted defaulters, minimizing false rejections of good borrowers.
  * **Conservative NPA Cutoff (e.g., $0.30–0.35$):** Substantially increases defaulter recall to block high-loss NPAs before disbursal, routing borderline applicants to manual underwriting or `36-month` capped offers.

---

## Actionable Business Recommendations
* **Tiered Decision Thresholds:** Deploy a dual-threshold underwriting policy—auto-approve low-risk applicants ($p < 0.25$), route borderline applicants ($0.25 \le p < 0.50$) to enhanced income/bank-statement verification, and decline or restructure high-risk applicants ($p \ge 0.50$).
* **Tenure & Exposure Caps for Sub-Grades D–G:** Restrict `60-month` tenures and reduce maximum ticket sizes for applicants in Grades D–G or those with high `dti` and derogatory public records.
* **Risk-Adjusted Pricing & Cross-Sell:** Offer preferential APRs and streamlined approvals to `MORTGAGE` homeowners and Grade A–B borrowers with established credit histories (`mort_acc >= 1`) to boost conversion and retention.

---

## Repository Structure
```text
├── loantap_logistic_regression_eda.ipynb   # Main Jupyter Notebook with EDA, preprocessing & Logistic Regression modeling
├── loantap_credit_risk_report.pdf          # Exported PDF report of the complete analysis & evaluation
└── README.md                               # Project documentation and summary of findings
```

---

## Technologies & Libraries Used
* **Language:** Python 3
* **Data Manipulation:** `pandas`, `numpy`
* **Data Visualization:** `matplotlib`, `seaborn`
* **Machine Learning & Evaluation:** `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `GridSearchCV`, `roc_auc_score`, `precision_recall_curve`, `classification_report`, `confusion_matrix`)
