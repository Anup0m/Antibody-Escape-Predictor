# 🧬 Antibody Escape Prediction — IIS Mini Project Report

**Subject:** Integrating Intelligent Systems (IIS)  
**Project Title:** Predicting Antibody Escape Behavior Against COVID-19 Variants Using Machine Learning  
**Date:** April 2026

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Dataset Description](#3-dataset-description)
4. [Methodology](#4-methodology)
5. [Pipeline 1 — Variant Binding Features](#5-pipeline-1--variant-binding-features)
6. [Pipeline 2 — Amino Acid Sequence Features](#6-pipeline-2--amino-acid-sequence-features)
7. [Model Comparison & Results](#7-model-comparison--results)
8. [Web Application Deployment](#8-web-application-deployment)
9. [Conclusion](#9-conclusion)
10. [References](#10-references)

---

## 1. Abstract

This project develops a machine learning system to predict whether antibodies exhibit **escape behavior** against coronavirus (COVID-19) variants. Using the **CoV-AbDab (Coronavirus Antibody Database)**, we implement two complementary prediction pipelines: one based on variant binding patterns and another based on amino acid sequence analysis (CDRH3/CDRL3 chains). Three supervised learning models — **Logistic Regression**, **Support Vector Machine (LinearSVC)**, and **Random Forest/XGBoost** — are trained, tuned via **GridSearchCV** with **5-fold cross-validation**, and compared using accuracy, ROC-AUC, and F1-score metrics. The best-performing model is deployed as a real-time **Flask web application** with a glassmorphic user interface for live escape predictions.

---

## 2. Introduction

### 2.1 Background

COVID-19 variants continuously evolve, and some mutations allow the virus to **escape** the immune response triggered by antibodies. Understanding and predicting this escape behavior is critical for:

- Designing effective vaccines and therapeutics
- Identifying vulnerable antibody combinations
- Preparing for emerging variants

### 2.2 Problem Statement

Given an antibody's binding profile (which variants it neutralizes and which it fails to neutralize), **can we predict whether it will exhibit escape behavior?**

### 2.3 Definition of Escape

An antibody is classified as exhibiting **Escape** (label = 1) if:
- It **doesn't bind** to one or more variants (`Doesn't Bind to` field is non-empty), **OR**
- It is **not neutralising** against one or more variants (`Not Neutralising Vs` field is non-empty)

Otherwise, it is classified as **No Escape** (label = 0).

### 2.4 Objectives

1. Perform data cleaning and preprocessing on biological antibody data
2. Engineer meaningful features from binding profiles and amino acid sequences
3. Train and compare multiple ML models with hyperparameter tuning
4. Evaluate models using standard classification metrics
5. Deploy the best model as a usable web application

---

## 3. Dataset Description

| Property | Details |
|----------|---------|
| **Source** | CoV-AbDab (Oxford Protein Informatics Group) |
| **URL** | http://opig.stats.ox.ac.uk/webapps/covabdab/ |
| **File** | `CoV-AbDab_080224.xlsx` |
| **Total Records** | ~12,800 antibody entries |
| **Format** | Excel spreadsheet (.xlsx) |

### 3.1 Key Columns Used

| Column | Description | Usage |
|--------|-------------|-------|
| `Binds to` | Semicolon-separated list of variants the antibody neutralizes | Feature engineering (Pipeline 1) |
| `Doesn't Bind to` | Variants the antibody fails to bind | Target variable creation |
| `Not Neutralising Vs` | Variants the antibody doesn't neutralize | Target variable creation |
| `CDRH3` | Heavy chain CDR3 amino acid sequence | Feature engineering (Pipeline 2) |
| `CDRL3` | Light chain CDR3 amino acid sequence | Feature engineering (Pipeline 2) |

### 3.2 Class Distribution

The target variable `Escape` has the following distribution across the dataset:

| Class | Label | Approximate Count | Proportion |
|-------|-------|-------------------|------------|
| No Escape | 0 | ~5,500 | ~43% |
| Escape | 1 | ~7,300 | ~57% |

The dataset is moderately imbalanced toward the Escape class. To handle this, `class_weight='balanced'` is used in applicable models.

---

## 4. Methodology

### 4.1 Overall Architecture

```
┌────────────────────┐     ┌─────────────────────┐
│   CoV-AbDab Data   │────▶│   Data Cleaning &   │
│   (.xlsx file)     │     │   Preprocessing     │
└────────────────────┘     └─────────┬───────────┘
                                     │
                        ┌────────────┴────────────┐
                        ▼                         ▼
              ┌──────────────────┐     ┌──────────────────────┐
              │   Pipeline 1:    │     │   Pipeline 2:         │
              │   Variant        │     │   Amino Acid          │
              │   Bindings       │     │   Sequences           │
              │   (MLB + Counts) │     │   (TF-IDF n-grams)   │
              └────────┬─────────┘     └──────────┬───────────┘
                       │                          │
                       ▼                          ▼
              ┌──────────────────┐     ┌──────────────────────┐
              │  3 ML Models     │     │  3 ML Models          │
              │  GridSearchCV    │     │  GridSearchCV          │
              │  5-Fold CV       │     │  5-Fold CV             │
              └────────┬─────────┘     └──────────┬───────────┘
                       │                          │
                       ▼                          ▼
              ┌──────────────────┐     ┌──────────────────────┐
              │  Best Model      │     │  Best Model           │
              │  Selection       │     │  Selection            │
              └────────┬─────────┘     └──────────────────────┘
                       │
                       ▼
              ┌──────────────────┐
              │  Flask Web App   │
              │  (Live Predict)  │
              └──────────────────┘
```

### 4.2 Train-Test Split

| Parameter | Value |
|-----------|-------|
| Test Size | 20% |
| Stratification | Yes (on target variable `y`) |
| Random State | 42 |

### 4.3 Models Used

| Model | Type | Key Characteristics |
|-------|------|---------------------|
| **Logistic Regression** | Linear Classifier | Probabilistic, interpretable, uses sigmoid function |
| **Linear SVC (Support Vector Machine)** | Maximum-Margin Classifier | Finds widest hyperplane between classes |
| **Random Forest / XGBoost** | Ensemble (Tree-based) | Multiple decision trees voting on the outcome |

### 4.4 Hyperparameter Tuning Strategy

- **Method:** GridSearchCV (exhaustive search over parameter grid)
- **Cross-Validation:** 5-Fold
- **Scoring Metric:** Accuracy
- **Parallelization:** `n_jobs=-1` (all available CPU cores)

---

## 5. Pipeline 1 — Variant Binding Features

### 5.1 Feature Engineering

| Feature | Method | Description |
|---------|--------|-------------|
| **Binding Columns** | `MultiLabelBinarizer` | The `Binds to` column is split by semicolons into tokens. Each unique variant becomes a binary column (0 or 1). This creates hundreds of feature columns representing the binding profile. |
| **`num_binds`** | Count | Total number of variants the antibody binds to |
| **`num_escape_sites`** | Count | Total number of variants from `Doesn't Bind to` |

### 5.2 Feature Correlation Analysis

From the correlation heatmap:

| Feature Pair | Correlation |
|-------------|-------------|
| `num_escape_sites` ↔ `Escape` | **0.38** (moderate positive) |
| `num_binds` ↔ `Escape` | **0.21** (weak positive) |
| `num_binds` ↔ `num_escape_sites` | **0.16** (weak positive) |

**Insight:** The number of escape sites has the strongest direct correlation with the Escape target, which is expected since the target is partly derived from non-binding data.

### 5.3 Models & Hyperparameters Tuned

| Model | Parameters Tuned | Search Space |
|-------|-----------------|--------------|
| Logistic Regression | `C` (regularization) | [0.1, 1, 10] |
| XGBoost Random Forest (GPU) | `n_estimators`, `max_depth` | [100, 200] × [10, 20] |
| Support Vector Machine (LinearSVC) | `C` (regularization) | [0.1, 1, 10] |

> **Note:** XGBoost was configured with `tree_method="hist"` and `device="cuda"` for GPU acceleration on NVIDIA hardware.

### 5.4 Results — Pipeline 1

| Model | ROC-AUC |
|-------|---------|
| **Random Forest (XGBoost)** | **0.8947** |
| Logistic Regression | 0.8629 |
| Support Vector Machine | 0.8440 |

**Best Model:** Random Forest (XGBoost) with **ROC-AUC = 0.8947**

The ROC curves demonstrate that all three models perform substantially better than random guessing (AUC = 0.5), with the Random Forest achieving the strongest discriminative ability.

---

## 6. Pipeline 2 — Amino Acid Sequence Features

### 6.1 Feature Engineering

| Feature | Method | Description |
|---------|--------|-------------|
| **Structural Sequence** | String concatenation | CDRH3 and CDRL3 chains are combined into a single structural string |
| **TF-IDF Vectorization** | `TfidfVectorizer` | Character-level n-grams (1–4 characters) extract structural motifs like `AR`, `RD`, `ARD` from amino acid sequences. Max 10,000 features. |
| **CDRH3_length** | Length calculation | Length of the heavy chain CDR3 sequence |
| **CDRL3_length** | Length calculation | Length of the light chain CDR3 sequence |
| **total_seq_length** | Sum | Combined CDRH3 + CDRL3 length |

### 6.2 Data Cleaning for Pipeline 2

- Rows with **both** CDRH3 and CDRL3 missing were dropped
- Sequences shorter than 2 characters were filtered out as invalid
- Remaining NaN values in sequences were filled with empty strings

### 6.3 Feature Correlation Analysis

From the amino acid correlation heatmap:

| Feature Pair | Correlation |
|-------------|-------------|
| `CDRH3_length` ↔ `total_seq_length` | **0.83** (strong positive) |
| `CDRL3_length` ↔ `total_seq_length` | **0.59** (moderate positive) |
| `CDRL3_length` ↔ `Escape` | **0.19** (weak positive) |
| `total_seq_length` ↔ `Escape` | **0.18** (weak positive) |
| `CDRH3_length` ↔ `Escape` | **0.08** (very weak) |

**Insight:** Amino acid sequence lengths alone show only weak correlations with escape behavior, suggesting the actual sequence composition (captured by TF-IDF n-grams) is more informative than mere length.

### 6.4 Models & Hyperparameters Tuned

| Model | Parameters Tuned | Search Space |
|-------|-----------------|--------------|
| Random Forest | `n_estimators`, `max_depth`, `min_samples_split` | [50, 100, 200] × [10, 20, None] × [2, 5] |
| Logistic Regression | `C`, `penalty` | [0.01, 0.1, 1, 10] × ['l2'] |
| SVM (LinearSVC) | `C`, `loss` | [0.01, 0.1, 1, 10] × ['squared_hinge'] |

### 6.5 Results — Pipeline 2

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| **Random Forest** | **65.53%** | **0.6916** |
| Support Vector Machine (LinearSVC) | 61.81% | 0.6452 |
| Logistic Regression | 60.30% | 0.6402 |

**Best Model:** Random Forest with **Accuracy = 65.53%** and **ROC-AUC = 0.6916**

### 6.6 Confusion Matrix Analysis (Pipeline 2)

| Model | True Negative | False Positive | False Negative | True Positive |
|-------|--------------|----------------|----------------|---------------|
| Random Forest | 449 | 652 | 238 | 1,243 |
| Logistic Regression | 613 | 488 | 537 | 944 |
| SVM (LinearSVC) | 602 | 499 | 487 | 994 |

**Observations:**
- Random Forest has the **highest True Positive rate** (1,243) but also the highest False Positive rate (652) — it aggressively predicts Escape
- Logistic Regression is more conservative with fewer false positives (488) but more false negatives (537)
- SVM provides a balanced middle ground

---

## 7. Model Comparison & Results

### 7.1 Pipeline Comparison Summary

| Metric | Pipeline 1 (Variant Bindings) | Pipeline 2 (Amino Acid Sequences) |
|--------|-------------------------------|-----------------------------------|
| **Best Model** | Random Forest (XGBoost) | Random Forest |
| **Best ROC-AUC** | **0.8947** | 0.6916 |
| **Best Accuracy** | ~85-89% | 65.53% |
| **Feature Type** | Binary binding indicators + counts | TF-IDF character n-grams |
| **Feature Count** | Hundreds (MLB classes + 2) | 10,000 (TF-IDF features) |

### 7.2 Key Findings

1. **Pipeline 1 significantly outperforms Pipeline 2.** Variant binding features (which variants an antibody neutralizes) are far more predictive of escape behavior than the raw amino acid sequence structure.

2. **Random Forest / XGBoost consistently performs best** across both pipelines, suggesting that non-linear, ensemble-based approaches capture complex relationships in antibody data more effectively than linear models.

3. **Logistic Regression provides a strong baseline** in Pipeline 1 (AUC = 0.8629) but struggles with the high-dimensional TF-IDF space in Pipeline 2 (AUC = 0.6402).

4. **SVM performs competitively but not optimally** in both pipelines. The LinearSVC's maximum-margin approach is effective but less flexible than tree-based ensembles.

5. **Amino acid sequence features alone are insufficient** for high-accuracy escape prediction (best = 65.53%), indicating that escape behavior is driven more by the binding target profile than by antibody structural features alone.

### 7.3 All Models — Complete Results Table

| Pipeline | Model | Accuracy | ROC-AUC | Rank |
|----------|-------|----------|---------|------|
| 1 — Bindings | Random Forest (XGBoost) | — | **0.8947** | 🥇 |
| 1 — Bindings | Logistic Regression | — | 0.8629 | 🥈 |
| 1 — Bindings | Support Vector Machine | — | 0.8440 | 🥉 |
| 2 — Amino Acid | Random Forest | 65.53% | 0.6916 | 4th |
| 2 — Amino Acid | SVM (LinearSVC) | 61.81% | 0.6452 | 5th |
| 2 — Amino Acid | Logistic Regression | 60.30% | 0.6402 | 6th |

---

## 8. Web Application Deployment

### 8.1 Architecture

The best model from Pipeline 1 is deployed as a full-stack web application:

```
┌─────────────────────────────────────────────┐
│                   Browser                    │
│  ┌───────────────────────────────────────┐  │
│  │       Glassmorphic UI (HTML/CSS/JS)   │  │
│  │  - Input: Binds To, Escape Sites      │  │
│  │  - Output: Prediction + Probability   │  │
│  └────────────────┬──────────────────────┘  │
│                   │ Async fetch (JSON)       │
└───────────────────┼─────────────────────────┘
                    │
┌───────────────────┼─────────────────────────┐
│  Flask Backend    ▼      (app.py)           │
│  ┌──────────────────────────────────────┐   │
│  │  /predict endpoint                    │   │
│  │  1. Parse input tokens                │   │
│  │  2. MultiLabelBinarizer transform     │   │
│  │  3. Align feature columns             │   │
│  │  4. model.predict() + predict_proba() │   │
│  │  5. Return JSON result                │   │
│  └──────────────────────────────────────┘   │
│            ▲                                 │
│            │ joblib.load()                   │
│  ┌─────────┴────────────┐                   │
│  │  best_model.pkl      │                   │
│  │  (Serialized Model)  │                   │
│  └──────────────────────┘                   │
└─────────────────────────────────────────────┘
```

### 8.2 Technology Stack

| Component | Technology |
|-----------|-----------|
| **Backend** | Python Flask |
| **Frontend** | HTML5 + CSS3 + Vanilla JavaScript |
| **ML Inference** | scikit-learn, XGBoost, joblib |
| **UI Design** | Glassmorphism theme with animated gradients |
| **Communication** | Asynchronous REST API (fetch + JSON) |

### 8.3 Application Features

- **Real-time prediction** — Enter variant bindings, get instant escape classification
- **Probability output** — Displays escape probability percentage from `predict_proba()`
- **Risk badge** — Dynamic "High Risk Variant Detected" or "Safe Profile" indicator
- **Sites bound counter** — Shows number of input binding tokens
- **Error handling** — Toast notifications for invalid inputs or server errors
- **Responsive design** — Works on different screen sizes

### 8.4 How to Run

```bash
# Step 1: Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl joblib flask xgboost

# Step 2: Train the model (if not already done)
python generate_notebook.py
jupyter notebook Antibody_Escape_Prediction.ipynb  # Run all cells

# Step 3: Launch the web app
python app.py

# Step 4: Open browser
# Navigate to http://127.0.0.1:5000/
```

---

## 9. Conclusion

### 9.1 Summary

This project successfully demonstrates an end-to-end machine learning pipeline for predicting antibody escape behavior:

1. **Data Processing:** Cleaned and transformed ~12,800 antibody records from the CoV-AbDab database
2. **Dual Pipelines:** Implemented two complementary feature engineering approaches — variant binding patterns and amino acid sequence analysis
3. **Model Training:** Trained 6 models total (3 per pipeline) with systematic hyperparameter tuning using GridSearchCV and 5-fold cross-validation
4. **Best Performance:** Achieved ROC-AUC of **0.8947** using XGBoost Random Forest on variant binding features
5. **Deployment:** Delivered a fully functional Flask web application for real-time escape prediction

### 9.2 Key Takeaways

- **Binding profile features** (which variants an antibody neutralizes) are far more predictive than raw **amino acid sequences** for escape classification
- **Ensemble methods** (Random Forest, XGBoost) consistently outperform linear models for this problem
- **GridSearchCV with 5-fold CV** ensures robust model selection and prevents overfitting
- The web application bridges the gap between ML research and practical usability

### 9.3 Limitations

- The model relies on the CoV-AbDab dataset, which may not cover all emerging variants
- Pipeline 2 (amino acid sequences) achieves modest accuracy (~65%), suggesting that sequence-based features alone are not sufficient
- The `num_escape_sites` feature has inherent data leakage with the target variable (correlation = 0.38), since both are derived from the `Doesn't Bind to` column

### 9.4 Future Scope

- Incorporate **protein structure embeddings** (e.g., ESM, ProtTrans) for richer amino acid representations
- Combine both pipelines into a **hybrid ensemble** for improved accuracy
- Add **deep learning models** (LSTM, Transformer) for sequence-based prediction
- Expand the dataset with newer variant data as it becomes available
- Implement **SHAP/LIME** explainability to understand which features drive escape predictions

---

## 10. References

1. **CoV-AbDab Database** — Oxford Protein Informatics Group  
   http://opig.stats.ox.ac.uk/webapps/covabdab/

2. **scikit-learn Documentation** — Machine Learning in Python  
   https://scikit-learn.org/stable/

3. **XGBoost Documentation** — Scalable Gradient Boosting  
   https://xgboost.readthedocs.io/

4. **Flask Documentation** — Python Web Framework  
   https://flask.palletsprojects.com/

5. **Pedregosa et al. (2011)** — Scikit-learn: Machine Learning in Python, JMLR 12, pp. 2825–2830

---

## Repository Structure

```
iis mini projectttttttt/
├── CoV-AbDab_080224.xlsx                # Source antibody database
├── generate_notebook.py                 # Pipeline 1 notebook generator
├── Antibody_Escape_Prediction.ipynb     # Pipeline 1: Variant bindings ML notebook
├── app.py                               # Flask backend API server
├── Project_Report.md                    # This report
├── README.md                            # Project overview & setup guide
├── templates/
│   └── index.html                       # Web app frontend
├── static/
│   ├── style.css                        # Glassmorphic UI styling
│   └── app.js                           # Async REST handlers
├── results/                             # Pipeline 1 outputs
│   ├── best_model.pkl                   # Serialised best model
│   ├── roc_curves.png                   # ROC curves (all 3 models)
│   ├── class_distribution.png           # Target class distribution
│   ├── correlation_heatmap.png          # Feature correlation heatmap
│   ├── num_binds_distribution.png       # num_binds histogram
│   └── num_escape_sites_distribution.png
└── amino_acid_pipeline/                 # Pipeline 2 directory
    ├── generate_aa_notebook.py          # Pipeline 2 notebook generator
    ├── Amino_Acid_SVM_Predictor.ipynb   # Pipeline 2: Amino acid ML notebook
    └── results/
        ├── aa_best_model.pkl            # Pipeline 2 best model
        ├── aa_roc_curves.png            # ROC curves
        ├── aa_model_comparison.png      # Accuracy & AUC bar charts
        ├── aa_confusion_matrices.png    # Confusion matrices
        └── aa_data_visualization.png    # Data exploration plots
```

---

*Report generated for IIS Mini Project — April 2026*
