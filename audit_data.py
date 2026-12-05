
import pandas as pd
from pathlib import Path


data_dir = Path("data/raw")

subscribers = pd.read_csv(data_dir / "subscribers.csv")
recharges = pd.read_csv(data_dir / "recharges.csv")


def audit_dataset(df, name):
    print(f"\n{name.upper()} AUDIT")
    print("-" * 35)

    print("\nShape:", df.shape)

    print("\nData types:")
    print(df.dtypes)

    missing = pd.DataFrame({
        "count": df.isna().sum(),
        "percentage": (df.isna().mean() * 100).round(2)
    })

    print("\nMissing values:")
    print(missing)

    print("\nDuplicate rows:", df.duplicated().sum())


audit_dataset(subscribers, "Subscribers")

print("\nUnique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Duplicate subscriber IDs:", subscribers["subscriber_id"].duplicated().sum())

print("\nCity values:")
print(subscribers["city"].value_counts(dropna=False))

print("\nAuto-renew values:")
print(subscribers["auto_renew"].value_counts(dropna=False))

print("\nPayment modes:")
print(subscribers["payment_mode"].value_counts(dropna=False))

age = pd.to_numeric(subscribers["age"], errors="coerce")

bad_ages = age.notna() & ~age.between(10, 100)

print("\nInvalid ages:", bad_ages.sum())
print("Missing ages:", subscribers["age"].isna().sum())
print(
    "Missing next-cycle recharge values:",
    subscribers["next_cycle_recharge_inr"].isna().sum()
)


audit_dataset(recharges, "Recharges")

amount = pd.to_numeric(recharges["amount_inr"], errors="coerce")

print("\nInvalid or missing recharge amounts:", amount.isna().sum())

print("\nRecharge statuses:")
print(recharges["status"].value_counts(dropna=False))

print("\nUnique statuses:", recharges["status"].nunique())

subscriber_ids = set(subscribers["subscriber_id"].dropna())

orphan_recharges = ~recharges["subscriber_id"].isin(subscriber_ids)

print("\nOrphan recharge records:", orphan_recharges.sum())


print("\nAUDIT COMPLETED")
print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
