
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Find the main project folder
project_folder = Path(__file__).parent

# Load the cleaned subscriber data
subscribers = pd.read_csv(
    project_folder / "data" / "clean" / "subscribers_clean.csv"
)

# Load the churn predictions from Part B
test_scores = pd.read_csv(
    project_folder / "outputs" / "test_scores.csv"
)

print("SUBSCRIBER DATA")
print("Shape:", subscribers.shape)
print("Columns:", subscribers.columns.tolist())

print("\nPART B TEST SCORES")
print("Shape:", test_scores.shape)
print("Columns:", test_scores.columns.tolist())

print("\nFIRST FIVE SUBSCRIBERS")
print(subscribers.head())

print("\nFIRST FIVE TEST SCORES")
print(test_scores.head())


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Select the three features used for customer segmentation
segment_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

segment_data = subscribers[segment_features].copy()

# Scale the features because they use different units
scaler = StandardScaler()
scaled_segment_data = scaler.fit_transform(segment_data)

# Test different numbers of customer segments
clustering_results = []

for number_of_clusters in range(2, 9):

    kmeans = KMeans(
        n_clusters=number_of_clusters,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(scaled_segment_data)

    # Measure how compact and separated the clusters are
    inertia = kmeans.inertia_
    silhouette = silhouette_score(
        scaled_segment_data,
        cluster_labels
    )

    clustering_results.append({
        "K": number_of_clusters,
        "Inertia": round(inertia, 1),
        "Silhouette": round(silhouette, 3)
    })

# Display the results
clustering_table = pd.DataFrame(clustering_results)

print("\nK-MEANS CLUSTERING RESULTS")
print(clustering_table.to_string(index=False))

# Create the final K-means model with four clusters
final_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Assign every subscriber to a cluster
subscribers["segment"] = final_kmeans.fit_predict(
    scaled_segment_data
)

# Calculate the characteristics of each segment
segment_profile = (
    subscribers
    .groupby("segment")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        average_tenure=("tenure_months", "mean"),
        average_weekly_hours=("hours_watched_per_week", "mean"),
        average_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

# Make the results easier to read
segment_profile["average_tenure"] = segment_profile["average_tenure"].round(1)
segment_profile["average_weekly_hours"] = segment_profile["average_weekly_hours"].round(1)
segment_profile["average_monthly_recharge"] = segment_profile["average_monthly_recharge"].round(2)
segment_profile["churn_rate"] = (segment_profile["churn_rate"] * 100).round(1)

print("\nCUSTOMER SEGMENT PROFILES")
print(segment_profile.to_string(index=False))

# Give each segment a meaningful business name
segment_names = {
    0: "Budget Customers",
    1: "Loyal Customers",
    2: "Premium Customers",
    3: "At-Risk Customers"
}

# Suggest a retention action for each segment
segment_actions = {
    0: "Offer affordable plans and relevant add-ons",
    1: "Reward loyalty with renewal benefits",
    2: "Provide premium content and exclusive offers",
    3: "Prioritise retention calls and personalised recharge offers"
}

# Add names and actions to the segment profiles
segment_profile["segment_name"] = segment_profile["segment"].map(segment_names)
segment_profile["recommended_action"] = segment_profile["segment"].map(segment_actions)

# Mark Premium and At-Risk segments
segment_profile["is_premium"] = segment_profile["segment"] == 2
segment_profile["is_at_risk"] = segment_profile["segment"] == 3

# Add segment names to the original subscriber data
subscribers["segment_name"] = subscribers["segment"].map(segment_names)

# Save subscriber-level segment assignments
output_folder = project_folder / "outputs"
output_folder.mkdir(exist_ok=True)

subscribers.to_csv(output_folder / "segments.csv", index=False)

print("\nFINAL SEGMENT SUMMARY")
print(
    segment_profile[
        [
            "segment_name",
            "subscriber_count",
            "average_tenure",
            "average_weekly_hours",
            "average_monthly_recharge",
            "churn_rate",
            "is_premium",
            "is_at_risk",
            "recommended_action"
        ]
    ].to_string(index=False)
)

print("\nSegment assignments saved to outputs/segments.csv")

import numpy as np

# Details of the new subscriber
new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [520]
})

# Scale the new subscriber using our existing scaler
new_subscriber_scaled = scaler.transform(new_subscriber)

# Calculate distance from the new subscriber to each cluster centre
distances = np.sqrt(
    ((final_kmeans.cluster_centers_ - new_subscriber_scaled[0]) ** 2).sum(axis=1)
)

# Find the closest cluster
closest_segment = distances.argmin()

print("\nNEW SUBSCRIBER DISTANCES")
for segment_number, distance in enumerate(distances):
    print(
        f"{segment_names[segment_number]}: {distance:.2f}"
    )

print("\nMANUAL SEGMENT ASSIGNMENT")
print("Closest segment:", segment_names[closest_segment])
print("Distance:", round(distances[closest_segment], 2))

# Verify the assignment using K-means predict()
predicted_segment = final_kmeans.predict(new_subscriber_scaled)[0]

print("\nK-MEANS PREDICTION")
print("Predicted segment:", segment_names[predicted_segment])
print("Manual and K-means assignments match:", closest_segment == predicted_segment)

# Check correlations between numeric viewing features
correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\nFEATURE CORRELATION MATRIX")
print(correlation_matrix.round(3))

# Display feature pairs with correlation above 0.90
print("\nHIGHLY CORRELATED FEATURE PAIRS")

for first_feature in correlation_features:
    for second_feature in correlation_features:
        if first_feature < second_feature:
            correlation = correlation_matrix.loc[first_feature, second_feature]

            if abs(correlation) > 0.90:
                print(
                    f"{first_feature} and {second_feature}: "
                    f"{correlation:.3f}"
                )

from sklearn.model_selection import train_test_split

# Keep only subscribers who did not churn
spend_data = subscribers[subscribers["churned"] == 0].copy()

# Select features for predicting next-cycle recharge
spend_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Separate input features and target
X_spend = spend_data[spend_features]
y_spend = spend_data["next_cycle_recharge_inr"]

# Split into training and testing data
X_spend_train, X_spend_test, y_spend_train, y_spend_test = train_test_split(
    X_spend,
    y_spend,
    test_size=0.30,
    random_state=42
)

print("\nSPEND MODEL DATASET")
print("Non-churned subscribers:", len(spend_data))
print("Training records:", len(X_spend_train))
print("Testing records:", len(X_spend_test))
print("Number of features:", len(spend_features))
print("Missing values in training features:", X_spend_train.isna().sum().sum())
print("Missing values in test features:", X_spend_test.isna().sum().sum())



# Create the three regression models
spend_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=0.01),
    "Lasso Regression": Lasso(alpha=0.1, max_iter=10000)
}

spend_results = []
trained_spend_models = {}

for model_name, model in spend_models.items():

    # Impute missing values and scale features using training data
    spend_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    # Train the model
    spend_pipeline.fit(X_spend_train, y_spend_train)

    # Predict recharge amounts on test data
    spend_predictions = spend_pipeline.predict(X_spend_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_spend_test, spend_predictions)
    rmse = np.sqrt(mean_squared_error(y_spend_test, spend_predictions))
    r2 = r2_score(y_spend_test, spend_predictions)

    spend_results.append({
        "Model": model_name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

    trained_spend_models[model_name] = spend_pipeline

# Display comparison
spend_comparison = pd.DataFrame(spend_results)

print("\nSPEND PREDICTION MODEL COMPARISON")
print(spend_comparison.to_string(index=False))


# Get the feature names after preprocessing
feature_names = X_spend_train.columns

# Extract coefficients from each trained model
coefficient_comparison = pd.DataFrame({
    "Feature": feature_names,
    "Linear Regression": trained_spend_models["Linear Regression"].named_steps["model"].coef_,
    "Ridge Regression": trained_spend_models["Ridge Regression"].named_steps["model"].coef_,
    "Lasso Regression": trained_spend_models["Lasso Regression"].named_steps["model"].coef_
})

# Round coefficients for easier reading
coefficient_comparison = coefficient_comparison.round(3)

print("\nREGRESSION COEFFICIENT COMPARISON")
print(coefficient_comparison.to_string(index=False))

# Find features removed by Lasso
zero_lasso_features = coefficient_comparison.loc[
    coefficient_comparison["Lasso Regression"] == 0,
    "Feature"
].tolist()

print("\nFEATURES REMOVED BY LASSO")
print(zero_lasso_features)


# Check how stable the viewing-hours coefficient is
stability_results = []

for random_seed in range(5):

    # Take a different 80% sample of the training data
    sample_X = X_spend_train.sample(
        frac=0.8,
        random_state=random_seed
    )

    sample_y = y_spend_train.loc[sample_X.index]

    # Train Linear Regression and Ridge on this sample
    for model_name, model in {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=0.01)
    }.items():

        stability_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        stability_pipeline.fit(sample_X, sample_y)

        # Find the viewing-hours coefficient
        feature_position = list(X_spend_train.columns).index(
            "hours_watched_per_week"
        )

        coefficient = stability_pipeline.named_steps["model"].coef_[feature_position]

        stability_results.append({
            "Random Seed": random_seed,
            "Model": model_name,
            "Hours Coefficient": coefficient
        })

# Display the coefficient from each sample
stability_table = pd.DataFrame(stability_results)

print("\nCOEFFICIENT STABILITY RESULTS")
print(stability_table.round(3).to_string(index=False))

# Calculate mean and sample standard deviation
stability_summary = (
    stability_table
    .groupby("Model")["Hours Coefficient"]
    .agg(["mean", "std"])
    .reset_index()
)

print("\nCOEFFICIENT STABILITY SUMMARY")
print(stability_summary.round(3).to_string(index=False))


# Get the trained Ridge regression model
best_spend_model = trained_spend_models["Ridge Regression"]

# Get all 480 subscribers from the Part B test set
test_subscribers = test_scores.merge(
    subscribers[["subscriber_id"] + spend_features],
    on="subscriber_id",
    how="left"
)

# Predict next-cycle recharge for all test subscribers
predicted_spend = best_spend_model.predict(
    test_subscribers[spend_features]
)

# Add predicted spend and calculate revenue at risk
test_subscribers["predicted_spend"] = predicted_spend

test_subscribers["revenue_at_risk"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_spend"]
)

# Sort subscribers by revenue at risk
retention_priority = test_subscribers.sort_values(
    by="revenue_at_risk",
    ascending=False
).head(15)

# Select the required output columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "actual_churn",
        "churn_probability",
        "predicted_spend",
        "revenue_at_risk"
    ]
]

# Save the top 15 subscribers
retention_priority.to_csv(
    output_folder / "retention_priority.csv",
    index=False
)

print("\nTOP 15 SUBSCRIBERS BY REVENUE AT RISK")
print(retention_priority.round(2).to_string(index=False))

print(
    "\nActual churners in top 15:",
    retention_priority["actual_churn"].sum()
)

print("\nRetention priority saved to outputs/retention_priority.csv")
