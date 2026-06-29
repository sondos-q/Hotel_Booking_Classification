# Hotel Booking Cancellation Predictor 

A machine learning classifier that predicts whether a hotel reservation will be **cancelled or not**, trained on 36,000+ booking records.

---

## Overview

Hotels lose significant revenue from last-minute cancellations. This model helps anticipate cancellations in advance so hotels can take proactive action — overbooking strategically, reaching out to at-risk guests, or adjusting pricing.

The best-performing model, **Random Forest**, achieves **89.4% accuracy** and a **ROC-AUC of 0.949** on the held-out test set.

---

## Dataset

| Property | Value |
|---|---|
| Source file | `Hotel Booking Dataset.csv` |
| Total records | 36,285 |
| Records after cleaning | 36,248 |
| Target column | `booking status` (`Canceled` / `Not_Canceled`) |

### Features Used

| Feature | Type | Description |
|---|---|---|
| `number of adults` | Numeric | Adults in the booking |
| `number of children` | Numeric | Children in the booking |
| `number of weekend nights` | Numeric | Weekend nights booked |
| `number of week nights` | Numeric | Weekday nights booked |
| `type of meal` | Categorical | Meal plan selected |
| `car parking space` | Numeric | Parking space requested (0/1) |
| `room type` | Categorical | Room category |
| `lead time` | Numeric | Days between booking and arrival |
| `market segment type` | Categorical | Booking channel (Online, Offline, etc.) |
| `repeated` | Numeric | Whether the guest is a repeat customer (0/1) |
| `P-C` | Numeric | Previous cancellations |
| `P-not-C` | Numeric | Previous non-cancelled bookings |
| `average price` | Numeric | Average nightly price (USD) |
| `special requests` | Numeric | Number of special requests |
| `date of reservation` | Date | Reservation date (engineered into month, day-of-week, year) |

---

## Project Structure

```
├── Hotel Booking Dataset.csv       # Raw data
├── hotel_booking_cancellation.ipynb  # Full training notebook
├── final_model_pipeline.joblib     # Saved model pipeline (ready to use)
└── README.md
```

---

## Methodology

### 1. Data Cleaning
- Dropped the `Booking_ID` column (non-predictive identifier)
- Parsed `date of reservation` with `errors='coerce'` to handle invalid dates (e.g. Feb 29 on non-leap years)
- Dropped 37 rows where the date could not be parsed

### 2. Feature Engineering
Extracted three features from the reservation date:
- `reservation_month`
- `reservation_day_of_week`
- `reservation_year`

### 3. Preprocessing Pipeline
- **Categorical columns** (`type of meal`, `room type`, `market segment type`): mode imputation → one-hot encoding
- **Numerical columns**: median imputation → standard scaling

### 4. Models Trained

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0.894** | **0.907** | **0.938** | **0.922** | **0.949** |
| K-Nearest Neighbors | 0.845 | 0.877 | 0.894 | 0.886 | 0.899 |
| Support Vector Machine | 0.842 | 0.857 | 0.918 | 0.886 | 0.897 |

Random Forest was selected as the final model and re-fitted on the full dataset before saving.

---

## Usage

### Requirements

```bash
pip install pandas numpy scikit-learn joblib
```

### Loading and Predicting

```python
import joblib
import pandas as pd

# Load the saved pipeline
pipeline = joblib.load('final_model_pipeline.joblib')

# Prepare a new booking (must match original feature names exactly)
new_booking = pd.DataFrame([{
    'number of adults': 2,
    'number of children': 0,
    'number of weekend nights': 1,
    'number of week nights': 3,
    'type of meal': 'Meal Plan 1',
    'car parking space': 0,
    'room type': 'Room_Type 1',
    'lead time': 45,
    'market segment type': 'Online',
    'repeated': 0,
    'P-C': 0,
    'P-not-C': 0,
    'average price ': 99.0,   # Note the trailing space in column name
    'special requests': 1,
    'date of reservation': '5/15/2024'
}])

# Predict (0 = Canceled, 1 = Not_Canceled)
prediction = pipeline.predict(new_booking)
probability = pipeline.predict_proba(new_booking)

print("Prediction:", prediction[0])          # 0 or 1
print("Cancellation probability:", probability[0][0])
```

> **Note:** The column `average price` has a trailing space in the original dataset. Keep this exactly as-is when building new input DataFrames.

---

## Results

The Random Forest model significantly outperforms the other two classifiers, especially on the minority class (`Canceled`), achieving **80% recall** on cancellations vs. 74% for KNN and 69% for SVM.

ROC-AUC of **0.949** indicates strong discrimination ability between cancelled and non-cancelled bookings across all classification thresholds.

---

## Potential Improvements

- Hyperparameter tuning via `GridSearchCV` on the Random Forest
- Adding XGBoost or LightGBM for comparison
- SMOTE or class weighting to further improve recall on the `Canceled` class
- SHAP values for feature importance and model explainability
