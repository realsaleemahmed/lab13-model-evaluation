# Lab 13 – Model Evaluation, Tuning and Prediction

Practical work for **Lab 13**: detailed evaluation and hyperparameter tuning of a customer-churn classifier, plus predictions for new customers.

## Repository structure
```
lab13-model-evaluation/
├── data/customer_churn_clean.csv        # clean churn dataset (1,000 rows)
├── notebooks/Lab13_Model_Evaluation_Tuning.ipynb
├── models/churn_pipeline.pkl            # final preprocessing + model pipeline
├── requirements.txt
└── README.md
```

## What the lab covers
1. **Pipeline:** `ColumnTransformer` (scaling + one-hot encoding) and a classifier in one `Pipeline`, so there is no data leakage
2. **5-fold stratified cross-validation:** Logistic Regression vs Random Forest (ROC-AUC)
3. **Hyperparameter tuning:** `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_leaf` and `C`
4. **Test-set evaluation:** accuracy, precision, recall, F1, classification report, confusion matrix, ROC curve
5. **Feature importance:** which factors drive churn
6. **Deployment-style prediction:** load the saved pipeline and score new raw customer records

## Results
| Metric (test set) | Value |
|---|---|
| Selected model | Logistic Regression |
| Accuracy | 0.755 |
| F1-score | 0.68 |
| ROC-AUC | 0.858 |

## How to run
```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook Lab13_Model_Evaluation_Tuning.ipynb
```

> Note: the dataset is synthetic and was generated for teaching purposes. It contains no real customer data.
