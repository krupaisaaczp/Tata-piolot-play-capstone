
import pandas as pd

from pathlib import Path
from features import build_model_features


project_folder = Path(__file__).parent

subscribers = pd.read_csv(
    project_folder / "data" / "clean" / "subscribers_clean.csv"
)

recharges = pd.read_csv(
    project_folder / "data" / "clean" / "recharges_clean.csv"
)

model_data = build_model_features(
    subscribers,
    recharges
)

print("SHARED FEATURE FUNCTION TEST")
print("----------------------------")

print("Total subscribers:", len(model_data))
print("Number of model features:", len(model_data.columns) - 1)

print("\nFEATURE COLUMNS:")
print(model_data.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(model_data.head())

print("\nMISSING VALUES:")
print(model_data.isnull().sum())

print("\nFEATURE FUNCTION TEST COMPLETED")
