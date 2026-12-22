# AdClickAI

A machine learning application for predicting advertisement
click-through rates (CTR) and estimating advertising revenue.

## Features

- Advertisement click probability prediction
- Categorical feature encoding
- Multiple ML model comparison
- Chronological train-validation-test splitting
- Automatic model selection
- Interactive revenue estimation dashboard

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost,
Streamlit, Joblib

## Dataset

Avazu Click-Through Rate Prediction dataset from Kaggle.

- 100,000 sampled advertisement impressions
- 24 original attributes
- 5 consecutive hours of advertising traffic
- 16.49% observed click-through rate
- Training: 70,000 records
- Validation: 15,000 records
- Testing: 15,000 records

The CSV is sampled from the original competition dataset
and excluded from the repository.

Dataset:
https://www.kaggle.com/c/avazu-ctr-prediction/data

## Validation Results

| Model | Log Loss | ROC-AUC | Average Precision |
|---|---:|---:|---:|
| XGBoost | 0.4347 | 0.6513 | 0.2661 |
| Random Forest | 0.4373 | 0.6452 | 0.2643 |
| Logistic Regression | 0.4402 | 0.6360 | 0.2505 |
| Constant CTR | 0.4585 | 0.5000 | 0.1716 |

XGBoost achieved a 5.20% reduction in validation
log loss compared with the constant CTR baseline.

### Held-out Test Results

- ROC-AUC: 0.6463
- Log Loss: 0.4056
- Average Precision: 0.2342

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the sampled dataset at `data/ad_clicks.csv`.

Train the models:

```bash
python train.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Limitations

The current prototype uses five hours of historical
advertisement traffic. Generalization across different
days remains untested.

Revenue estimates are hypothetical calculations based
on predicted CTR and an assumed payout per click.