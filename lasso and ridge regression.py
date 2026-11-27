
# Practical 5: Lasso and Ridge Regression

import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("crop_multivariant.csv")

# Convert long format into wide format
data = data.pivot_table(
    index='Year',
    columns='Element Code',
    values='Value'
).reset_index()

# Rename columns
data.columns = ['Year', 'Area', 'Yield', 'Production']

# Display dataset
print(data.head())

# Select input features
X = data[['Area', 'Yield']]

# Select target column
y = data['Production']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- RIDGE REGRESSION ----------------

ridge_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

ridge_model.fit(X_train, y_train)

ridge_pred = ridge_model.predict(X_test)

print("\nRIDGE REGRESSION")
print("MSE:", mean_squared_error(y_test, ridge_pred))
print("R2 Score:", r2_score(y_test, ridge_pred))

# Cross Validation
ridge_cv = cross_val_score(
    ridge_model, X, y, cv=5, scoring='r2'
)

print("Average CV R2:", ridge_cv.mean())


# ---------------- LASSO REGRESSION ----------------

lasso_model = make_pipeline(
    StandardScaler(),
    Lasso(alpha=1.0, max_iter=10000)
)

lasso_model.fit(X_train, y_train)

lasso_pred = lasso_model.predict(X_test)

print("\nLASSO REGRESSION")
print("MSE:", mean_squared_error(y_test, lasso_pred))
print("R2 Score:", r2_score(y_test, lasso_pred))

# Cross Validation
lasso_cv = cross_val_score(
    lasso_model, X, y, cv=5, scoring='r2'
)

print("Average CV R2:", lasso_cv.mean())
