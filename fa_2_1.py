import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score, recall_score, f1_score

# ==========================================
# 1. LOAD & CLEAN DATASET
# ==========================================
file_name = 'telco_churn.csv'

try:
    df = pd.read_csv(file_name)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(f"Error: '{file_name}' not found. Place it in this exact folder.")
    exit()

# Handle numeric conversion of TotalCharges (contains empty spaces)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].astype(str).str.strip(), errors='coerce')
df = df.dropna(subset=['TotalCharges'])

# Convert target variable to numeric encoding for modeling profiles
df['Churn_Numeric'] = df['Churn'].map({'Yes': 1, 'No': 0})

# ==========================================
# 2. DESCRIPTIVE STATISTICS & CHURN RATES
# ==========================================
print("\n" + "="*50)
print("TASK 1: DESCRIPTIVE STATISTICS & BREAKDOWNS")
print("="*50)
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
print(df[numeric_features].describe().round(2))

# Churn rates by Contract and Internet Service type
print("\nChurn Rate by Contract Type:")
print(df.groupby('Contract')['Churn'].value_counts(normalize=True).unstack().round(4) * 100)

print("\nChurn Rate by Internet Service:")
print(df.groupby('InternetService')['Churn'].value_counts(normalize=True).unstack().round(4) * 100)

# ==========================================
# 3. INFERENTIAL STATISTICS
# ==========================================
print("\n" + "="*50)
print("TASK 2: INFERENTIAL STATISTICAL TESTING")
print("="*50)

# Chi-Square tests for categorical combinations
categorical_test_vars = ['InternetService', 'Contract', 'SeniorCitizen']
for var in categorical_test_vars:
    contingency_table = pd.crosstab(df[var], df['Churn'])
    chi2, p_val, _, _ = stats.chi2_contingency(contingency_table)
    print(f"Chi-Square Test between Churn and {var} -> p-value: {p_val:.4e}")

# T-Test comparing numeric charges across churn categories
for feat in ['MonthlyCharges', 'TotalCharges']:
    churned = df[df['Churn'] == 'Yes'][feat]
    retained = df[df['Churn'] == 'No'][feat]
    t_stat, p_val = stats.ttest_ind(churned, retained, equal_var=False)
    print(f"Two-Sample T-Test for {feat} (Churned vs Retained) -> p-value: {p_val:.4e}")

# ==========================================
# 4. PREDICTIVE MODELING (CLASSIFICATION)
# ==========================================
print("\n" + "="*50)
print("TASK 3: PREDICTIVE CLASSIFICATION RISK MODELS")
print("="*50)

# --- CRITICAL FIX: Changed 'Gender' to lowercase 'gender' to match dataset ---
X_raw = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'InternetService', 'Contract', 'SeniorCitizen', 'gender']]
X = pd.get_dummies(X_raw, drop_first=True)
y = df['Churn_Numeric']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Model A: Logistic Regression
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
lr_probs = lr_model.predict_proba(X_test)[:, 1]

# Model B: Decision Tree Classifier
dt_model = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)
dt_probs = dt_model.predict_proba(X_test)[:, 1]

# Print evaluation summaries
for name, preds, probs in [("LOGISTIC REGRESSION", lr_preds, lr_probs), ("DECISION TREE", dt_preds, dt_probs)]:
    print(f"\n--- {name} PERFORMANCE METRICS ---")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    print(f"Precision: {precision_score(y_test, preds):.4f}")
    print(f"Recall (Sensitivity): {recall_score(y_test, preds):.4f}")
    print(f"F1-Score: {f1_score(y_test, preds):.4f}")
    print(f"ROC-AUC Score: {roc_auc_score(y_test, probs):.4f}")

# ==========================================
# 5. FEATURE IMPORTANCE & VISUALIZATION
# ==========================================
print("\n" + "="*50)
print("TASK 4: CORRELATION & FEATURE IMPORTANCE")
print("="*50)

# Extract top features using Logistic Regression coefficients
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': np.abs(lr_model.coef_[0])
}).sort_values(by='Importance', ascending=False)

print("Top 5 Contributing Features to Churn Risk:")
print(importance_df.head(5))

# Plot Correlation Heatmap Matrix
plt.figure(figsize=(10, 6))
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn_Numeric']]
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Correlation Analysis Matrix: Numerical Variables & Churn Target')
plt.tight_layout()
plt.show()
