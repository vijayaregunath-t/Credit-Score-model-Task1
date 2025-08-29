# scripts/credit_score_model.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ===========================
# Load Dataset
# ===========================
df = pd.read_csv("data/loan_data_1248_with_missing.csv")

# ===========================
# Handle Missing Values
# ===========================
df.fillna({'income': df['income'].median()}, inplace=True)
df.fillna({'loan_amount': df['loan_amount'].median()}, inplace=True)
df.fillna({'credit_history': df['credit_history'].mode()[0]}, inplace=True)

# ===========================
# Feature Engineering
# ===========================
df['term_binary'] = df['term'].apply(lambda x: 1 if x == 60 else 0)
df['log_income'] = np.log1p(df['income'])
df['log_loan_amount'] = np.log1p(df['loan_amount'])

scale_features = ['log_income', 'log_loan_amount']
scaler = StandardScaler()
df[scale_features] = scaler.fit_transform(df[scale_features])

features = ['log_income', 'log_loan_amount', 'credit_history']
target = 'defaulted'

X = df[features]
y = df[target]

# ===========================
# Train/Test Split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===========================
# Models
# ===========================
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'DecisionTreeClassifier': DecisionTreeClassifier(random_state=42),
    'RandomForestClassifier': RandomForestClassifier(n_estimators=100, random_state=42)
}

# ===========================
# Train & Evaluate
# ===========================
for name, model in models.items():
    print(f"\nModel: {name}")
    pipeline = Pipeline([('classifier', model)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))