import pandas as pd

from features import build_model_features


# Load the cleaned datasets.
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

# Build features using the shared function.
new_features = build_model_features(subscribers, recharges)

# Recreate the original Part B feature calculations.
reference_date = pd.Timestamp("2026-03-31")
six_months_ago = pd.Timestamp("2025-10-01")

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

recent_recharges = recharges[
    (recharges["recharge_date"] >= six_months_ago)
    & (recharges["recharge_date"] <= reference_date)
].copy()

recharge_counts = (
    recent_recharges
    .assign(
        successful=lambda data: (data["status"] == "success").astype(int),
        failed=lambda data: (data["status"] == "failed").astype(int)
    )
    .groupby("subscriber_id")
    .agg(
        n_success_6m=("successful", "sum"),
        n_failed_6m=("failed", "sum")
    )
    .reset_index()
)

last_successful = (
    recharges[recharges["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index()
)

last_successful["recency_days"] = (
    reference_date - last_successful["recharge_date"]
).dt.days

original_features = subscribers.merge(
    recharge_counts, on="subscriber_id", how="left"
)

original_features = original_features.merge(
    last_successful[["subscriber_id", "recency_days"]],
    on="subscriber_id",
    how="left"
)

original_features["n_success_6m"] = (
    original_features["n_success_6m"].fillna(0)
)

original_features["n_failed_6m"] = (
    original_features["n_failed_6m"].fillna(0)
)

# Compare the original and shared feature values.
feature_columns = new_features.columns.tolist()

original_features = original_features[feature_columns]

comparison = original_features.compare(
    new_features,
    keep_equal=False
)

print("EXACT FEATURE COMPARISON")
print("------------------------")
print("Original rows:", len(original_features))
print("Shared function rows:", len(new_features))

if comparison.empty:
    print("SUCCESS: All feature values match exactly.")
else:
    print("Differences found:")
    print(comparison.head(20))