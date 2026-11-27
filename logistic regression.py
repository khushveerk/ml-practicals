
# Practical 6: Logistic Regression

import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
data = pd.read_csv("07_loan_approval.csv")

# Display first five rows
print(data.head())

# Remove ApplicantID
data = data.drop(columns=['ApplicantID'])

# Select input and target
X = data.drop(columns=['LoanApproved'])
y = data['LoanApproved'].map({'N': 0, 'Y': 1})

# Separate numerical and categorical columns
num_cols = [
    'Age', 'AnnualIncome', 'LoanAmount',
    'CreditScore', 'EmploymentYears'
]

cat_cols = [
    'Education', 'MaritalStatus',
    'PropertyArea', 'SelfEmployed'
]

# Preprocessing
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Create model
model = make_pipeline(
    preprocessor,
    LogisticRegression(max_iter=10000)
)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Confusion Matrix
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
error = 1 - accuracy
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
specificity = tn / (tn + fp)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\nTP:", tp)
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)

print("\nAccuracy:", accuracy)
print("Error:", error)
print("Precision:", precision)
print("Recall:", recall)
print("Specificity:", specificity)
print("F1 Score:", f1)
print("AUC:", auc)

# 5-fold Cross Validation
cv_scores = cross_val_score(
    model, X, y, cv=5, scoring='accuracy'
)

print("\nCross Validation Scores:", cv_scores)
print("Average Accuracy:", cv_scores.mean())
