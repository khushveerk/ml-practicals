
import pandas as pd

# Load all datasets
files = [
    "crop_yield.csv",
    "crop_multivariant.csv",
    "maize_japan.csv",
    "07_loan_approval.csv"
]

for file in files:

    print("\n==============================")
    print("DATASET:", file)
    print("==============================")

    data = pd.read_csv(file)

    # Display first five rows
    print(data.head())

    # Display column names
    print("\nColumns:")
    print(data.columns.tolist())

    # Display data types
    print("\nData Types:")
    print(data.dtypes)

    # Display dataset shape
    print("\nShape:", data.shape)

    # Display missing values
    print("\nMissing Values:")
    print(data.isnull().sum())
