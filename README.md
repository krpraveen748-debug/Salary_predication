# Employee Salary Prediction — Full Stack ML App

## Dataset
- **Source:** UCI Adult Income Dataset (1994 US Census)
- **Download:** https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv
- **Records:** 45,222 (after cleaning)
- **Target:** Predict income >$50K or ≤$50K

## ML Algorithms

### 1. Random Forest (85.13% accuracy)
- 100 decision trees, majority voting
- Handles non-linear patterns naturally
- Feature importance built-in

### 2. Logistic Regression (79.89% accuracy)
- Linear probabilistic classifier
- Fast training, interpretable coefficients
- Uses sigmoid function for probability output

## Backend Setup

```bash
pip install -r requirements.txt

# Download and train models first:
python3 train.py

# Start API server:
python3 salary_api.py
```

## API Endpoints

### GET /api/options
Returns dropdown options and model metrics.

### POST /api/predict
Predict salary for an employee.

**Request body:**
```json
{
  "model": "random_forest",
  "age": 35,
  "workclass": "Private",
  "education": "Bachelors",
  "marital_status": "Married-civ-spouse",
  "occupation": "Exec-managerial",
  "relationship": "Husband",
  "sex": "Male",
  "hours_per_week": 40,
  "capital_gain": 0,
  "capital_loss": 0
}
```

**Response:**
```json
{
  "prediction": ">50K",
  "probability_above_50k": 72.3,
  "probability_below_50k": 27.7,
  "model_used": "Random Forest"
}
```

## Features Used
age, workclass, education, marital_status, occupation, relationship, sex, hours_per_week, capital_gain, capital_loss
