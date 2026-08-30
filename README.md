# 🧬 Antibody Escape Predictor

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Accelerated-22B8CF?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML--Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

A Machine Learning pipeline and full-stack web application for predicting whether coronavirus variants will escape targeted antibodies using data from the **CoV-AbDab** database.

---

## 📸 Web Application Demo

![Antibody Escape Predictor Interface](docs/assets/demo.webp)

---

## 📌 Project Overview

The **Antibody Escape Predictor** extracts neutralization profiles from raw coronavirus antibody databases and transforms variant syntax constraints into multi-class feature matrices. Using hyper-parameter tuned predictive models (Logistic Regression, Support Vector Classifiers, and XGBoost), it calculates the likelihood of an antibody failing to neutralize specific viral variants (antibody escape).

### 🎯 Key Highlights
- **End-to-End ML Pipeline**: From raw data wrangling of `CoV-AbDab` records to automated model deployment (`best_model.pkl`).
- **Feature Extraction via `MultiLabelBinarizer`**: Encodes complex variant binding strings into sparse high-dimensional feature spaces.
- **Glassmorphic Web GUI**: Interactive Flask web interface powered by modern CSS glassmorphism, responsive REST API handlers, and real-time probability outputs.
- **High Predictive Accuracy**: Optimized machine learning models achieving high ROC-AUC scores.

---

## 📂 Repository Structure

```
.
├── app.py                           # Flask backend REST API server
├── generate_notebook.py             # Script to programmatically generate Jupyter notebook
├── Antibody_Escape_Prediction.ipynb # Jupyter Notebook containing full ML pipeline
├── data/
│   └── CoV-AbDab_080224.xlsx        # Source Coronavirus Antibody Database
├── docs/
│   ├── Project_Report.md            # Detailed Technical & Academic Report
│   ├── Antibody_Escape_Project_Report.docx # Word document version of report
│   ├── presentation.pptx            # Project presentation slides
│   └── assets/
│       └── demo.webp                # Interface preview media
├── results/                         # Output evaluation charts & serialized model
│   ├── best_model.pkl               # Trained production model binary
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── num_binds_distribution.png
│   ├── num_escape_sites_distribution.png
│   └── roc_curves.png
├── static/                          # Web application static assets
│   ├── style.css                    # Glassmorphic UI styling
│   └── app.js                       # Frontend REST API interaction script
├── templates/
│   └── index.html                   # HTML template for web GUI
├── .gitignore                       # Git exclusion rules
├── LICENSE                          # Open-source MIT License
├── README.md                        # Project documentation
└── requirements.txt                 # Python dependency manifest
```

---

## 🧠 Methodology & Machine Learning Pipeline

### 1. Data Wrangling & Feature Engineering
Biological datasets contain unstructured text representing variant bindings (`Binds to`, `Doesn't Bind to`, `Not Neutralising Vs`).
- **MultiLabelBinarizer**: Tokenizes variant syntax lists separated by `;` into hundreds of binary columns.
- **Derived Count Metrics**:
  - `num_binds`: Total number of bound coronavirus variants.
  - `num_escape_sites`: Count of variants where neutralization fails.
- **Target Variable (`Escape`)**: Binary indicator defined as `1` if an antibody shows non-neutralizing/escape characteristics, and `0` otherwise.

### 2. Models Evaluated
- **Logistic Regression**: Standard probabilistic baseline with L2 regularization.
- **Linear Support Vector Classifier (LinearSVC)**: Maximum-margin classification using `LIBLINEAR` for fast CPU scaling.
- **XGBoost Classifier**: Ensemble gradient-boosted decision trees trained with cross-validation.

---

## 🚀 Quick Start

### 1. Prerequisites & Installation

Clone the repository and install required dependencies:

```bash
# Clone the repository
git clone https://github.com/your-username/antibody-escape-predictor.git
cd antibody-escape-predictor

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train / Run the Machine Learning Pipeline

You can explore or rerun the model training pipeline via Jupyter Notebook:

```bash
# Optional: Regenerate the clean notebook file
python generate_notebook.py

# Open the Jupyter notebook
jupyter notebook Antibody_Escape_Prediction.ipynb
```

Running the notebook updates evaluation charts and serializes the best performing model to `results/best_model.pkl`.

### 3. Launch the Web Application

Start the Flask application server:

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000/
```

---

## 🌐 API Endpoint Reference

### Predict Antibody Escape
- **URL**: `/predict`
- **Method**: `POST`
- **Headers**: `Content-Type: application/json`
- **Request Body**:
  ```json
  {
    "binds_to": "Alpha; Beta; Gamma",
    "doesnt_bind_to": "Omicron (BA.1)"
  }
  ```
- **Response**:
  ```json
  {
    "status": "success",
    "data": {
      "prediction": 1,
      "classification": "Escape",
      "probability_escape": 92.45,
      "probability_no_escape": 7.55,
      "num_binds": 3,
      "num_escape_sites": 1
    }
  }
  ```

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
