
import pandas as pd
from pathlib import Path


raw_dir = Path("data/raw")
clean_dir = Path("data/clean")

clean_dir.mkdir(parents=True, exist_ok=True)

subscribers = pd.read_csv(raw_dir / "subscribers.csv")
recharges = pd.read_csv(raw_dir / "recharges.csv")


# Subscribers

before = len(subscribers)
subscribers = subscribers.drop_duplicates().copy()

print("Subscriber duplicates removed:", before - len(subscribers))

city_mapping = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

invalid_age = (
    subscribers["age"].notna()
    & ~subscribers["age"].between(10, 100)
)

print("Invalid ages:", invalid_age.sum())

subscribers.loc[invalid_age, "age"] = pd.NA

print("\nSubscriber data:", subscribers.shape)
print("\nCity distribution:")
print(subscribers["city"].value_counts())

print("\nAuto-renew distribution:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())

print("\nChurn distribution:")
print(subscribers["churned"].value_counts())

print(
    "Churn percentage:",
    round(subscribers["churned"].mean() * 100, 2),
    "%"
)

subscribers.to_csv(
    clean_dir / "subscribers_clean.csv",
    index=False
)


# Recharges

before = len(recharges)
recharges = recharges.drop_duplicates().copy()

print("\nRecharge duplicates removed:", before - len(recharges))

valid_ids = set(subscribers["subscriber_id"])

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

print("Orphan recharge records removed:", before - len(recharges))

recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

monthly_lookup = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

missing_amount = recharges["amount_inr"].isna()

recharges.loc[missing_amount, "amount_inr"] = (
    recharges.loc[missing_amount, "subscriber_id"]
    .map(monthly_lookup)
)

print("Recharge amounts filled:", missing_amount.sum())

recharges["amount_inr"] = recharges["amount_inr"].astype(float)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

print("\nRecharge data:", recharges.shape)

print("\nRecharge status:")
print(recharges["status"].value_counts())

print("\nAmount data type:", recharges["amount_inr"].dtype)

successful_revenue = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print(f"\nSuccessful recharge revenue: INR {successful_revenue:,.2f}")

recharges.to_csv(
    clean_dir / "recharges_clean.csv",
    index=False,
    date_format="%Y-%m-%d"
)


print("\nData cleaning completed.")
print("Clean subscribers:", len(subscribers))
print("Clean recharges:", len(recharges))
print("Output directory:", clean_dir)
