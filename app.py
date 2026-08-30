import os
from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MultiLabelBinarizer
import warnings
warnings.filterwarnings('ignore') # ignore warning spam inside console

app = Flask(__name__)

model = None
mlb = None
expected_features = None

def load_environment():
    global model, mlb, expected_features
    print("Loading Machine Learning Environment...")
    
    # 1. Load Model
    model_path = 'results/best_model.pkl'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_path} not found. Please train the model first.")
    
    model = joblib.load(model_path)
    
    # 2. Re-fit MultiLabelBinarizer to perfectly match the expected feature space
    print("Fitting MultiLabelBinarizer syntax mappings...")
    data_path = 'data/CoV-AbDab_080224.xlsx' if os.path.exists('data/CoV-AbDab_080224.xlsx') else 'CoV-AbDab_080224.xlsx'
    df = pd.read_excel(data_path)
    
    def tokenize(text):
        return [x.strip() for x in str(text).split(';') if x.strip() != ""]
        
    binds_col = df['Binds to'].fillna("").apply(tokenize)
    mlb = MultiLabelBinarizer()
    mlb.fit(binds_col)
    
    # Safely get feature names from the model if possible, 
    # else assume it's mlb.classes_ + ['num_binds', 'num_escape_sites']
    try:
        expected_features = model.feature_names_in_
    except AttributeError:
        expected_features = list(mlb.classes_) + ['num_binds', 'num_escape_sites']
        
    print("Environment Fully Loaded and Ready!")

def tokenize(text):
    return [x.strip() for x in str(text).split(';') if x.strip() != ""]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        binds_to = data.get('binds_to', "")
        doesnt_bind_to = data.get('doesnt_bind_to', "")
        
        bind_tokens = tokenize(binds_to)
        escape_tokens = tokenize(doesnt_bind_to)
        
        # Format the tokens to 2D array for MLB transform
        bind_features = mlb.transform([bind_tokens])
        bind_df = pd.DataFrame(bind_features, columns=mlb.classes_)
        
        num_binds = len(bind_tokens)
        num_escape_sites = len(escape_tokens)
        
        bind_df['num_binds'] = num_binds
        bind_df['num_escape_sites'] = num_escape_sites
        
        # Ensure we have exactly the columns expected by the model
        X_input = pd.DataFrame(columns=expected_features)
        
        # Map overlapping columns
        for col in X_input.columns:
            if col in bind_df.columns:
                X_input[col] = bind_df[col]
            else:
                X_input[col] = 0 # Fill missing feature columns 
                
        # 3. Predict!
        prediction = model.predict(X_input)
        
        # Try to get probabilities
        try:
            # Check if model pipelines have predict_proba
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X_input)[0]
                prob_no_escape = round(float(probabilities[0]) * 100, 2)
                prob_escape = round(float(probabilities[1]) * 100, 2)
            else:
                raise AttributeError
        except AttributeError:
            # Fallback to logical binary deduction if model lacks probability
            prob_escape = 100.0 if prediction[0] == 1 else 0.0
            prob_no_escape = 100.0 if prediction[0] == 0 else 0.0
            
        result = {
            "prediction": int(prediction[0]),
            "classification": "Escape" if prediction[0] == 1 else "No Escape",
            "probability_escape": prob_escape,
            "probability_no_escape": prob_no_escape,
            "num_binds": num_binds,
            "num_escape_sites": num_escape_sites
        }
        
        return jsonify({"status": "success", "data": result})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    load_environment()
    app.run(debug=True, port=5000, use_reloader=False)
