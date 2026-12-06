import pandas as pd


def build_model_features(subscribers, recharges):
    """
    Build the same 16 features used by the churn prediction model.

    Recharge counts use the six months ending on 31 March 2026.
    Recency uses the full recharge history, matching Part B.
    """

    snapshot_date = pd.Timestamp("2026-03-31")
    start_date = pd.Timestamp("2025-10-01")

    # Work with copies so the original data is not changed.
    subscriber_data = subscribers.copy()
    recharge_data = recharges.copy()

    # Convert recharge dates into datetime values.
    recharge_data["recharge_date"] = pd.to_datetime(
        recharge_data["recharge_date"],
        errors="coerce"
    )

    # Standardise status values.
    recharge_data["status"] = (
        recharge_data["status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Keep recharge records from the six-month observation period.
    recent_recharges = recharge_data[
        (recharge_data["recharge_date"] >= start_date)
        & (recharge_data["recharge_date"] <= snapshot_date)
    ].copy()

    # Count successful recharges during the six-month period.
    successful_counts = (
        recent_recharges[recent_recharges["status"] == "success"]
        .groupby("subscriber_id")
        .size()
        .rename("n_success_6m")
    )

    # Count failed recharges during the six-month period.
    failed_counts = (
        recent_recharges[recent_recharges["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
        .rename("n_failed_6m")
    )

    # Find the latest successful recharge from the full history.
    latest_successful = (
        recharge_data[recharge_data["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    # Calculate days since the last successful recharge.
    recency = (
        (snapshot_date - latest_successful)
        .dt.days
        .rename("recency_days")
    )

    # Add recharge features to subscriber data.
    subscriber_data = subscriber_data.merge(
        successful_counts,
        on="subscriber_id",
        how="left"
    )

    subscriber_data = subscriber_data.merge(
        failed_counts,
        on="subscriber_id",
        how="left"
    )

    subscriber_data = subscriber_data.merge(
        recency,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharge activity have zero counts.
    # Missing recency remains missing for the model imputer.
    subscriber_data["n_success_6m"] = (
        subscriber_data["n_success_6m"].fillna(0)
    )

    subscriber_data["n_failed_6m"] = (
        subscriber_data["n_failed_6m"].fillna(0)
    )

    # These are the exact 16 model features.
    feature_columns = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew"
    ]

    # Keep subscriber_id separately for matching predictions.
    result = subscriber_data[
        ["subscriber_id"] + feature_columns
    ].copy()

    return result