# 💳 Credit Risk Predictor

A machine learning web app that estimates the probability that a loan applicant will **default**, and classifies them as **High Risk** or **Low Risk**.

The model is an XGBoost classifier trained on 32,000+ loan records, with probability calibration and a custom decision threshold tuned for F1-score. The app is built with Streamlit.

🔗 **Live demo:**   https://credit-risk-predictor-z3etuzd9wrppw6obmug82r.streamlit.app/

---

## Features

- Interactive form for applicant and loan details
- Default probability shown as a percentage
- Clear **High Risk / Low Risk** result card (red / green)
- Risk bar with a marker showing the model's decision threshold
- Calibrated probabilities, so the percentage is a meaningful estimate and not just a raw model score

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data & ML | pandas, NumPy, scikit-learn, XGBoost |
| Visualization (EDA) | Matplotlib, Seaborn |
| Web app | Streamlit |
| Model saving | joblib |

## Dataset

The Credit Risk Dataset has **32,581 rows and 12 columns**. The target is `loan_status` (`1` = default, `0` = no default). The classes are imbalanced: about 78% non-default and 22% default.

| Feature | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income |
| `person_home_ownership` | RENT, OWN, MORTGAGE, OTHER |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Loan grade (A to G) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount as a fraction of income |
| `cb_person_default_on_file` | Previous default on record (Y/N) |
| `cb_person_cred_hist_length` | Credit history length in years |

## Methodology

1. **Data cleaning**
   - Removed duplicate rows
   - Removed unrealistic ages (under 18 or over 100)
   - Removed employment lengths above 60 years or greater than the applicant's age
   - Removed rows with zero or negative loan amounts
2. **Preprocessing** (scikit-learn `Pipeline` + `ColumnTransformer`)
   - Numeric columns: median imputation, then standard scaling
   - Categorical columns: constant imputation, then one-hot encoding
3. **Train/test split:** 80/20, stratified, `random_state=42`
4. **Models compared** with 5-fold stratified cross-validation
   - Baseline: Logistic Regression (`class_weight="balanced"`)
   - XGBoost (`scale_pos_weight` to handle class imbalance)
5. **Hyperparameter tuning:** `RandomizedSearchCV` (150 iterations, 5-fold CV, scored on average precision)
6. **Probability calibration:** `CalibratedClassifierCV` (sigmoid, 5-fold) on the tuned XGBoost model
7. **Threshold tuning:** the decision threshold is chosen from the precision-recall curve to maximize F1-score, and is saved separately in `best_threshold.pkl`

## Results

5-fold cross-validation on the training set:

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.871 | 0.812 | 0.545 | 0.778 | 0.641 |
| XGBoost | 0.939 | 0.909 | 0.791 | 0.786 | 0.788 |

Tuned XGBoost on the held-out test set (6,305 samples, default 0.5 cutoff): **accuracy 0.92, precision 0.82, recall 0.79, F1 0.81**.

> After calibration, the final app uses the threshold stored in `best_threshold.pkl`. <!-- optionally add your final test-set metrics here -->

## Project Structure

```
credit-risk-predictor/
├── app.py                     # Streamlit app
├── credit_risk_model.pkl      # Trained, calibrated XGBoost pipeline
├── best_threshold.pkl         # Tuned decision threshold
├── credit-risk.ipynb          # Training notebook (EDA, modeling, evaluation)
├── requirements.txt           # Python dependencies
├── .streamlit/
│   └── config.toml            # App theme
└── README.md
```

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/ridhimabhatti421-arch/credit-risk-predictor.git
   cd credit-risk-predictor
   ```

2. **Install dependencies**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Start the app**
   ```bash
   python -m streamlit run app.py
   ```

4. Open **http://localhost:8501** in your browser.

## Try It: Sample Inputs

**High risk example**

| Field | Value |
|---|---|
| Age | 22 |
| Annual income | 20000 |
| Home ownership | RENT |
| Employment length | 0 |
| Previous default | Y |
| Credit history length | 2 |
| Loan purpose | DEBTCONSOLIDATION |
| Loan grade | F |
| Loan amount | 10000 |
| Interest rate | 20.0 |
| Loan as fraction of income | 0.5 |

**Low risk example**

| Field | Value |
|---|---|
| Age | 45 |
| Annual income | 120000 |
| Home ownership | OWN |
| Employment length | 15 |
| Previous default | N |
| Credit history length | 15 |
| Loan purpose | EDUCATION |
| Loan grade | A |
| Loan amount | 8000 |
| Interest rate | 7.5 |
| Loan as fraction of income | 0.07 |



## Future Improvements

- Add model explainability (e.g. SHAP) to show which features drive each prediction
- Tune the threshold on a separate validation set
- Add input validation (for example, auto-compute loan-to-income ratio from loan amount and income)
- Expose the model through a REST API (FastAPI) alongside the Streamlit UI

## Author

**Your Name**
GitHub: https://github.com/ridhimabhatti421-arch  ·   LinkedIn :  www.linkedin.com/in/ridhima-bhatti-6601172a0
