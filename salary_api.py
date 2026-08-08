from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import numpy as np
import json

app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')


# Load models and artifacts
rf_model = joblib.load('rf_model.pkl')
lr_model = joblib.load('lr_model.pkl')
scaler = joblib.load('scaler.pkl')
encoders = joblib.load('encoders.pkl')
features = joblib.load('features.pkl')

with open('unique_values.json') as f:
    unique_values = json.load(f)

with open('metrics.json') as f:
    model_metrics = json.load(f)

@app.route('/api/options', methods=['GET'])
def get_options():
    return jsonify({
        'unique_values': unique_values,
        'features': features,
        'metrics': model_metrics
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    model_choice = data.get('model', 'random_forest')

    try:
        row = []
        cat_cols = ['workclass','education','marital_status','occupation','relationship','sex']
        
        for feat in features:
            val = data.get(feat)
            if feat in cat_cols:
                le = encoders[feat]
                encoded = le.transform([str(val)])[0]
                row.append(encoded)
            else:
                row.append(float(val))

        X = np.array(row).reshape(1, -1)
        X_scaled = scaler.transform(X)

        model = rf_model if model_choice == 'random_forest' else lr_model
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0]

        return jsonify({
            'prediction': '>50K' if pred == 1 else '<=50K',
            'probability_above_50k': round(float(prob[1]) * 100, 1),
            'probability_below_50k': round(float(prob[0]) * 100, 1),
            'model_used': model_metrics[model_choice]['name']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    return jsonify(model_metrics)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
