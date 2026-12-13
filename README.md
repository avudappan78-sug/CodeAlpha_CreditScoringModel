# CodeAlpha_CreditScoringModel

Task 1 of my CodeAlpha Machine Learning internship: a **credit scoring model** that predicts whether a person is creditworthy (safe to lend to) from their past financial data.

## Objective

Given a borrower's income, debts and payment history, predict:

- `1` = creditworthy (likely to repay)
- `0` = risky (likely to default)

The model's probability is also converted into a **300-900 credit score**.

## Approach

1. **Dataset**: synthetic data of 5,000 borrowers (income, debts, payment history, a few missing values). It is generated inside the notebook and saved as `credit_data.csv`, so no download is needed. A real dataset (e.g. Kaggle "Give Me Some Credit") can be used by replacing Step 2 with `pd.read_csv(...)`.
2. **Feature engineering**: debt-to-income, loan-to-income, credit utilization, late-payment ratio, on-time ratio, severe-late ratio, debt per loan, inquiries per history year.
3. **Models**: Logistic Regression, Decision Tree, Random Forest (in sklearn Pipelines with median imputation; `class_weight="balanced"`).
4. **Evaluation**: Precision, Recall, F1-Score, ROC-AUC, confusion matrix, ROC curves, 5-fold cross-validation.
5. **Explainability**: Random Forest feature importances, Logistic Regression coefficients, Decision Tree rules.
6. **Credit score**: `score = 300 + 600 * P(creditworthy)` using the best model by ROC-AUC.

## Results (test set, 1,000 borrowers)

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.831 | 0.760 | 0.794 | 0.823 |
| Random Forest | 0.824 | 0.768 | 0.795 | 0.799 |
| Decision Tree | 0.792 | 0.699 | 0.742 | 0.755 |

Precision, Recall and F1 are for the creditworthy class. The data is synthetic, so these numbers show the workflow rather than real-world performance.

## Files

| File | Description |
|---|---|
| `Credit_Scoring_Model.ipynb` | Full notebook (code + explanations) |
| `Credit_Scoring_Model.pdf` | PDF of the notebook with all outputs and graphs |
| `README.md` | Project overview |

## How to run

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook Credit_Scoring_Model.ipynb
```

Then choose **Run All**. It also works in Google Colab (upload the notebook and run).

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib

## Author

Indhumahalakshmi A
