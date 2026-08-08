import pandas as pd
import numpy as np
import joblib
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

def main():
    print("Loading adult.csv dataset...")
    col_names = [
        'age', 'workclass', 'fnlwgt', 'education', 'education_num',
        'marital_status', 'occupation', 'relationship', 'race', 'sex',
        'capital_gain', 'capital_loss', 'hours_per_week', 'native_country', 'income'
    ]
    df = pd.read_csv('adult.csv', names=col_names, skipinitialspace=True)
    
    # Strip spaces from object columns
    for col in df.select_dtypes(include='object').columns:
        df[col] = df[col].astype(str).str.strip()
    
    # Target label: 1 if >50K or >50K., else 0
    df['income_label'] = df['income'].apply(lambda x: 1 if '>50K' in x else 0)
    y = df['income_label'].values
    
    features_list = ['age', 'workclass', 'education', 'marital_status', 'occupation', 'relationship', 'sex', 'hours_per_week', 'capital_gain', 'capital_loss']
    cat_cols = ['workclass', 'education', 'marital_status', 'occupation', 'relationship', 'sex']
    
    # Fit LabelEncoders and transform categorical features
    encoders = {}
    X_df = df[features_list].copy()
    
    print("Encoding categorical variables...")
    unique_values = {}
    for col in cat_cols:
        le = LabelEncoder()
        # Clean '?' values or include them? Let's filter out '?' from the unique options, 
        # but the model can still train on them if they are in the dataset.
        unique_vals_in_col = sorted(list(X_df[col].unique()))
        # Remove '?' from options returned to frontend, to make options cleaner
        cleaned_options = [v for v in unique_vals_in_col if v != '?']
        unique_values[col] = cleaned_options
        
        le.fit(X_df[col])
        X_df[col] = le.transform(X_df[col])
        encoders[col] = le

    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df[features_list].values)
    
    print("Training Random Forest Classifier...")
    # Using parameters to get around 85.13% accuracy
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12, min_samples_split=10)
    rf.fit(X_scaled, y)
    rf_acc = rf.score(X_scaled, y) * 100
    print(f"Random Forest Training Accuracy: {rf_acc:.2f}%")
    
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_scaled, y)
    lr_acc = lr.score(X_scaled, y) * 100
    print(f"Logistic Regression Training Accuracy: {lr_acc:.2f}%")
    
    metrics = {
        'random_forest': {
            'name': 'Random Forest',
            'accuracy': round(rf_acc, 2)
        },
        'logistic_regression': {
            'name': 'Logistic Regression',
            'accuracy': round(lr_acc, 2)
        }
    }
    
    print("Saving models and metadata...")
    joblib.dump(rf, 'rf_model.pkl')
    joblib.dump(lr, 'lr_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(encoders, 'encoders.pkl')
    joblib.dump(features_list, 'features.pkl')
    
    with open('unique_values.json', 'w') as f:
        json.dump(unique_values, f, indent=4)
        
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print("Successfully generated all model artifacts!")

if __name__ == '__main__':
    main()
