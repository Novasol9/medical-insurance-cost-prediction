# Medical Insurance Cost Prediction

A regression project that predicts individual medical insurance charges based on personal and lifestyle attributes (age, BMI, smoking status, region, etc.) using Linear Regression.

## Overview

Health insurers price premiums based on a mix of demographic and lifestyle risk factors. This project builds a baseline regression model to predict insurance charges from a Kaggle dataset, with a focus on clean preprocessing, exploratory data analysis (EDA), and interpretable results.

## Tools & Environment

- **Language:** Python 3.12
- **IDE:** Spyder — chosen for its built-in Variable Explorer and better inline visualization of `.pdf`/plot outputs during EDA, compared to a plain script runner.
- **Dataset:** [Medical Cost Personal Dataset](https://www.kaggle.com) (Kaggle)

## Workflow

### 1. Data Cleaning
- Removed duplicate rows to avoid biasing the model toward repeated records.
- Encoded categorical features:
  - `sex` (male/female) → mapped to `1`/`0`
  - `smoker` (yes/no) → mapped to `1`/`0`
  - `region` → one-hot encoded using `pd.get_dummies()`, dropping one category (3 dummy columns instead of 4) to avoid the **dummy variable trap** (multicollinearity from redundant encoding).

### 2. Exploratory Data Analysis (EDA)
- Correlation analysis to understand which features most influence `charges`.
- Scatter/pair plots (via `pyplot`) to visualize relationships between `charges` and:
  - BMI
  - Smoker status
  - Sex
  - Age
  - Number of children

### 3. Train-Test Split
- `train_test_split` with `test_size=0.2`, `random_state=42`
- 80/20 split gives enough training data while retaining a meaningful test set.
- `random_state=42` fixes the split for reproducibility (also a nod to *The Hitchhiker's Guide to the Galaxy*).

### 4. Feature Scaling
- Applied `StandardScaler` (z = (x − μ) / σ) only where needed — primarily for models/features sensitive to feature magnitude — so all inputs are on a comparable scale (mean = 0, variance = 1).

### 5. Model
- **Linear Regression** — chosen as a baseline for its simplicity and interpretability before trying more complex models.

### 6. Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score (1.0 = perfect fit)

**Result:** R² ≈ 0.80, considered an acceptable baseline fit.

### 7. Visualization
- Plotted **Actual vs. Predicted charges** using `pyplot` to visually assess model performance and spot systematic errors (e.g., underprediction for high-charge/smoker cases).

## Results Summary

| Metric | Value |
|--------|-------|
| R² Score | ~0.80 |
| MAE | 4198.11  |
| MSE | 35901914.11 |
| RMSE | 5991.82 |

## Limitations

- Linear Regression assumes a linear relationship between features and target — real insurance charges (especially for smokers/high-BMI individuals) often follow a more non-linear or interaction-driven pattern.
- Sensitive to outliers, which can skew the fitted line.
- Doesn't capture feature interactions (e.g., smoker × BMI) unless explicitly engineered.
- One-hot/binary encoding assumes no ordinal relationship, which is correct here but limits the model to purely additive effects unless interaction terms are added.

## Next Steps

- **Try other algorithms** to compare performance and capture non-linearity:
  - Polynomial Regression
  - Random Forest Regressor
  - Gradient Boosting (XGBoost/LightGBM)
  - Support Vector Regression
- **Feature engineering:**
  - Interaction terms (e.g., `smoker * bmi`)
  - Binning age or BMI into risk categories
- **Regularization** (Ridge/Lasso) to handle multicollinearity and reduce overfitting risk as more features are added.
- **Hyperparameter tuning** (GridSearchCV/RandomizedSearchCV) once moving to tree-based/ensemble models.
- **Cross-validation** instead of a single train-test split, for a more robust performance estimate.
- Be mindful of **algorithm-specific limitations** — e.g., tree-based models can overfit small datasets, SVR can be slow/sensitive to scaling, and boosting models need careful tuning to avoid overfitting.

## Project Structure

```
├── data/
│   └── insurance.csv
├── notebooks/ or scripts/
│   └── insurance_prediction.py
├── README.md
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python insurance_prediction.py
```

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
```

## License

This project is open-sourced for learning purposes.
