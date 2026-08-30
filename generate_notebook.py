import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# Cell 1: Description
markdown_cell_0 = nbf.v4.new_markdown_cell("""\
# 🧬 Antibody Escape Prediction — CoV-AbDab ML Project

This notebook implements the machine learning pipeline to predict whether an antibody exhibits escape behavior against COVID-19 variants.\
""")

# Cell 2: Imports & setup
code_cell_1 = nbf.v4.new_code_cell("""\
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve, auc
import joblib
from xgboost import XGBClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

# Create results directory if it doesn't exist
os.makedirs('results', exist_ok=True)
sns.set_theme(style="whitegrid")\
""")

# Cell 3: Data Loading & Cleaning
code_cell_2 = nbf.v4.new_code_cell("""\
# --- 1. Data Loading & Cleaning ---
data_path = 'data/CoV-AbDab_080224.xlsx' if os.path.exists('data/CoV-AbDab_080224.xlsx') else 'CoV-AbDab_080224.xlsx'
df = pd.read_excel(data_path)

print("Original Shape:", df.shape)

# Handle missing values (fill with empty strings)
text_cols = ["Binds to", "Doesn't Bind to", "Not Neutralising Vs"]
for col in text_cols:
    df[col] = df[col].fillna("")

# Create binary target variable `Escape`
def has_escape(entry):
    return len(str(entry).strip()) > 0

df['Escape'] = np.where(
    df["Doesn't Bind to"].apply(has_escape) |
    df["Not Neutralising Vs"].apply(has_escape),
    1, 0
)

print("Escape Class Distribution:")
print(df['Escape'].value_counts(normalize=True))\
""")

# Cell 4: Feature Engineering
code_cell_3 = nbf.v4.new_code_cell("""\
# --- 2. Feature Engineering ---
def tokenize(text):
    return [x.strip() for x in text.split(';') if x.strip() != ""]

# MultiLabelBinarizer on 'Binds to' column
mlb = MultiLabelBinarizer()
bind_features = mlb.fit_transform(df['Binds to'].apply(tokenize))
bind_df = pd.DataFrame(bind_features, columns=mlb.classes_)

# Count features
df['num_binds'] = df['Binds to'].apply(lambda x: len(tokenize(x)))
df['num_escape_sites'] = df["Doesn't Bind to"].apply(lambda x: len(tokenize(x)))

# Combine features & Setup X and y
X = pd.concat([bind_df, df[['num_binds', 'num_escape_sites']]], axis=1)
y = df['Escape']

print("Feature matrix shape:", X.shape)\
""")

# Cell 5: Data Visualization
code_cell_4 = nbf.v4.new_code_cell("""\
# --- 3. Data Visualization ---

# Class distribution (Escape vs No Escape)
plt.figure(figsize=(6,4))
sns.countplot(x=df['Escape'])
plt.title('Distribution of Escape vs No Escape')
plt.savefig('results/class_distribution.png', bbox_inches='tight')
plt.show()

# Distribution of num_binds
plt.figure(figsize=(8,4))
sns.histplot(df['num_binds'], bins=20, kde=True)
plt.title('Distribution of Number of Variants Bound (num_binds)')
plt.savefig('results/num_binds_distribution.png', bbox_inches='tight')
plt.show()

# Distribution of num_escape_sites
plt.figure(figsize=(8,4))
sns.histplot(df['num_escape_sites'], bins=20, kde=True)
plt.title('Distribution of Number of Escape Sites (num_escape_sites)')
plt.savefig('results/num_escape_sites_distribution.png', bbox_inches='tight')
plt.show()

# Feature correlation heatmap (numeric features only)
plt.figure(figsize=(6,5))
corr_matrix = df[['num_binds', 'num_escape_sites', 'Escape']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Feature Correlation Heatmap')
plt.savefig('results/correlation_heatmap.png', bbox_inches='tight')
plt.show()\
""")

# Cell 6: Train Test Split
code_cell_5 = nbf.v4.new_code_cell("""\
# Train-Test Split (5-Fold cross-validation will be handled in search)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)\
""")

# Cell 7: Models Trained & Compared, Hyperparameter Tuning
code_cell_6 = nbf.v4.new_code_cell("""\
# --- 4 & 6. Models Trained & Compared / Hyperparameter Tuning ---
# Note: Using highly optimized Hybrid Architecture for your environment
models_setup = {
    "Logistic Regression": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight='balanced'))
        ]),
        "params": {
            "classifier__C": [0.1, 1, 10]
        },
        "search_type": "GridSearchCV"
    },
    "XGBoost Random Forest (GPU)": {
        "model": XGBClassifier(tree_method="hist", device="cuda", random_state=42, use_label_encoder=False, eval_metric="logloss"),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [10, 20]
        },
        "search_type": "GridSearchCV"
    },
    "Support Vector Machine (Optimized CPU)": {
        "model": Pipeline([
            ("scaler", StandardScaler()),
            # LinearSVC is incredibly fast compared to regular SVC(kernel='linear')
            ("classifier", LinearSVC(class_weight='balanced', max_iter=2000, dual=False))
        ]),
        "params": {
            "classifier__C": [0.1, 1, 10]
        },
        "search_type": "GridSearchCV"
    }
}

best_estimators = {}
cv_results = {}

print("Starting Model Training and Tuning...\\n")

for name, config in models_setup.items():
    print(f"Training {name} using {config['search_type']}...")
    if config['search_type'] == 'GridSearchCV':
        search = GridSearchCV(
            config['model'], config['params'], cv=5, scoring='accuracy', n_jobs=-1
        )
    else:
        # RandomizedSearchCV for SVM
        search = RandomizedSearchCV(
            config['model'], config['params'], n_iter=3, cv=5, scoring='accuracy', n_jobs=-1, random_state=42
        )
        
    search.fit(X_train, y_train)
    
    best_estimators[name] = search.best_estimator_
    cv_results[name] = search.best_score_
    
    print(f"  -> Best CV Accuracy: {search.best_score_:.4f}")
    print(f"  -> Best Params: {search.best_params_}\\n")\
""")

# Cell 8: Evaluation Metrics
code_cell_7 = nbf.v4.new_code_cell("""\
# --- 5. Evaluation Metrics & ROC Curves ---
plt.figure(figsize=(8,6))

metrics_results = {}

for name, model in best_estimators.items():
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else "N/A"
    
    metrics_results[name] = {'Accuracy': acc, 'ROC-AUC': roc_auc}
    
    print(f"=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    if roc_auc != "N/A":
        print(f"ROC-AUC: {roc_auc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC Curve Plot
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.4f})")

plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
plt.title('ROC Curves for All Models')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.savefig('results/roc_curves.png', bbox_inches='tight')
plt.show()\
""")

# Cell 9: Best Model Selection & Saving
code_cell_8 = nbf.v4.new_code_cell("""\
# --- 7. Best Model Selection & Prediction ---
# Automatically select the model with highest accuracy on test set
best_model_name = max(metrics_results, key=lambda k: metrics_results[k]['Accuracy'])
print(f"\\n🏆 Best Model Selected: {best_model_name} (Accuracy: {metrics_results[best_model_name]['Accuracy']:.4f})")

final_best_model = best_estimators[best_model_name]

# Retraining on full data
print("Retraining best model on the full dataset...")
final_best_model.fit(X, y)

# Save the final model artifact
model_path = 'results/best_model.pkl'
joblib.dump(final_best_model, model_path)
print(f"Model successfully saved to {model_path}!")\
""")

nb['cells'] = [
    markdown_cell_0, code_cell_1, code_cell_2, code_cell_3, code_cell_4,
    code_cell_5, code_cell_6, code_cell_7, code_cell_8
]

with open('Antibody_Escape_Prediction.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook Antibody_Escape_Prediction.ipynb generated successfully!")
