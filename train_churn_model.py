
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Find the project folder
project_folder = Path(__file__).parent

# Load the cleaned datasets
subscribers = pd.read_csv(
    project_folder / "data" / "clean" / "subscribers_clean.csv"
)

recharges = pd.read_csv(
    project_folder / "data" / "clean" / "recharges_clean.csv"
)


# Convert recharge dates into proper date format
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Set the prediction reference date
reference_date = pd.Timestamp("2026-03-31")

# Consider recharge records from the previous six months
six_months_ago = pd.Timestamp("2025-10-01")

recent_recharges = recharges[
    (recharges["recharge_date"] >= six_months_ago) &
    (recharges["recharge_date"] <= reference_date)
].copy()

# Count successful and failed recharges for each subscriber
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

# Find each subscriber's latest successful recharge
last_successful_recharge = (
    recharges[recharges["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index()
)

# Calculate days since the last successful recharge
last_successful_recharge["recency_days"] = (
    reference_date - last_successful_recharge["recharge_date"]
).dt.days

# Add the new recharge features to subscriber data
subscribers = subscribers.merge(
    recharge_counts,
    on="subscriber_id",
    how="left"
)

subscribers = subscribers.merge(
    last_successful_recharge[["subscriber_id", "recency_days"]],
    on="subscriber_id",
    how="left"
)

# Missing recharge counts mean no recorded recharges
subscribers["n_success_6m"] = (
    subscribers["n_success_6m"].fillna(0)
)

subscribers["n_failed_6m"] = (
    subscribers["n_failed_6m"].fillna(0)
)

# Keep missing recency values missing for later imputation
print("\nNEW RECHARGE FEATURES")
print(
    subscribers[
        ["n_success_6m", "n_failed_6m", "recency_days"]
    ].describe()
)

print(
    "\nSubscribers with missing recency:",
    subscribers["recency_days"].isna().sum()
)


# Display basic information about subscribers
print("SUBSCRIBER DATA")
print("Shape:", subscribers.shape)
print("\nColumns:")
print(subscribers.columns.tolist())

print("\nFirst five subscriber records:")
print(subscribers.head())

# Display basic information about recharges
print("\nRECHARGE DATA")
print("Shape:", recharges.shape)
print("\nColumns:")
print(recharges.columns.tolist())

print("\nFirst five recharge records:")
print(recharges.head())

# Check the churn column
print("\nCHURN DISTRIBUTION")
print(subscribers["churned"].value_counts())

# Separate the target from the input features
target = subscribers["churned"]

# Remove columns that should not be used for prediction
features = subscribers.drop(
    columns=[
        "subscriber_id",
        "next_cycle_recharge_inr",
        "closure_request_logged",
        "churned"
    ]
)

print("\nMODEL FEATURES")
print(features.columns.tolist())

print("\nTARGET DISTRIBUTION")
print(target.value_counts())


# Separate the target from the input features
target = subscribers["churned"]

# Remove columns that could cause data leakage
features = subscribers.drop(
    columns=[
        "subscriber_id",
        "next_cycle_recharge_inr",
        "closure_request_logged",
        "churned"
    ]
)

# First, separate 60% training data and 40% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    features,
    target,
    test_size=0.40,
    random_state=42,
    stratify=target
)

# Divide the remaining 40% equally into validation and test data
X_valid, X_test, y_valid, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Display the size of each dataset
print("\nDATASET SPLIT")

print("Training:", X_train.shape, "| Churners:", y_train.sum())
print("Validation:", X_valid.shape, "| Churners:", y_valid.sum())
print("Testing:", X_test.shape, "| Churners:", y_test.sum())


# Separate numerical and categorical columns
numeric_features = [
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
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Prepare numerical columns:
# Fill missing values using the median, then scale the values
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Prepare categorical columns:
# Fill missing values using the most common value, then encode categories
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Learn preprocessing rules from training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same rules to validation and test data
X_valid_processed = preprocessor.transform(X_valid)
X_test_processed = preprocessor.transform(X_test)

print("\nPREPROCESSING RESULTS")

print("Training data shape:", X_train_processed.shape)
print("Validation data shape:", X_valid_processed.shape)
print("Testing data shape:", X_test_processed.shape)

print("Missing values after preprocessing:",
      np.isnan(X_train_processed).sum())

# Check the median age learned from training data
age_position = numeric_features.index("age")
age_median = preprocessor.named_transformers_[
    "numeric"
].named_steps["imputer"].statistics_[age_position]

print("Median age used for imputation:", age_median)

# Check the average tenure learned by the scaler
tenure_position = numeric_features.index("tenure_months")
tenure_mean = preprocessor.named_transformers_[
    "numeric"
].named_steps["scaler"].mean_[tenure_position]

print("Average tenure used for scaling:", round(tenure_mean, 2))


# Create four models for comparison
models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Store validation results for all models
model_results = []

for model_name, model in models.items():

    # Give each model its own copy of the preprocessing pipeline
    model_pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    # Train using only the training data
    model_pipeline.fit(X_train, y_train)

    # Predict churn on validation data
    predictions = model_pipeline.predict(X_valid)

    # Calculate performance scores
    accuracy = accuracy_score(y_valid, predictions)
    precision = precision_score(y_valid, predictions, zero_division=0)
    recall = recall_score(y_valid, predictions, zero_division=0)
    f1 = f1_score(y_valid, predictions, zero_division=0)

    model_results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 3),
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1 Score": round(f1, 3)
    })

# Display the comparison
results_table = pd.DataFrame(model_results)

print("\nBASELINE MODEL COMPARISON")
print(results_table.to_string(index=False))

# Check whether tree models are overfitting
tree_models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

overfitting_results = []

for model_name, model in tree_models.items():

    model_pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    # Train the model
    model_pipeline.fit(X_train, y_train)

    # Predictions on training and validation data
    train_predictions = model_pipeline.predict(X_train)
    valid_predictions = model_pipeline.predict(X_valid)

    # Calculate accuracy and F1 scores
    overfitting_results.append({
        "Model": model_name,
        "Train Accuracy": round(
            accuracy_score(y_train, train_predictions), 3
        ),
        "Validation Accuracy": round(
            accuracy_score(y_valid, valid_predictions), 3
        ),
        "Train F1": round(
            f1_score(y_train, train_predictions), 3
        ),
        "Validation F1": round(
            f1_score(y_valid, valid_predictions), 3
        )
    })

print("\nOVERFITTING CHECK")
print(pd.DataFrame(overfitting_results).to_string(index=False))

# Check how different tree depths affect model performance
depth_results = []

for depth in range(1, 11):

    tree_pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train the decision tree
    tree_pipeline.fit(X_train, y_train)

    # Predict on training and validation data
    train_predictions = tree_pipeline.predict(X_train)
    valid_predictions = tree_pipeline.predict(X_valid)

    depth_results.append({
        "Depth": depth,
        "Train Accuracy": round(
            accuracy_score(y_train, train_predictions), 3
        ),
        "Validation Accuracy": round(
            accuracy_score(y_valid, valid_predictions), 3
        ),
        "Train F1": round(
            f1_score(y_train, train_predictions), 3
        ),
        "Validation F1": round(
            f1_score(y_valid, valid_predictions), 3
        )
    })

print("\nDECISION TREE DEPTH EXPERIMENT")   
print(pd.DataFrame(depth_results).to_string(index=False))


# Use 5-fold stratified cross-validation
# This keeps the churn and non-churn proportions similar in each fold
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

logistic_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

forest_parameters = {
    "model__max_depth": [4, 6, 8, 10, None],
    "model__max_features": [3, 5, 7, "sqrt"],
    "model__n_estimators": [100, 200]
}

# Create pipelines with preprocessing included
logistic_pipeline = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("model", LogisticRegression(max_iter=1000))
])

forest_pipeline = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("model", RandomForestClassifier(random_state=42))
])

# Tune Logistic Regression
logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_parameters,
    scoring="f1",
    cv=cross_validation,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

# Tune Random Forest
forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_parameters,
    scoring="f1",
    cv=cross_validation,
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

print("\nHYPERPARAMETER TUNING RESULTS")

print("\nLogistic Regression")
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 3))

print("\nRandom Forest")
print("Best parameters:", forest_search.best_params_)
print("Best CV F1:", round(forest_search.best_score_, 3))

print("\nTotal parameter combinations:",
      len(logistic_search.cv_results_["params"]) +
      len(forest_search.cv_results_["params"]))

print("Total model fits:",
      len(logistic_search.cv_results_["params"]) * 5 +
      len(forest_search.cv_results_["params"]) * 5)

# ==========================================
# THRESHOLD SELECTION USING VALIDATION DATA
# ==========================================

# Get the best models from hyperparameter tuning
best_logistic_model = logistic_search.best_estimator_
best_forest_model = forest_search.best_estimator_

# Get churn probabilities for validation subscribers
logistic_probabilities = best_logistic_model.predict_proba(X_valid)[:, 1]
forest_probabilities = best_forest_model.predict_proba(X_valid)[:, 1]

# Business costs
missed_churn_cost = 1200
unnecessary_offer_cost = 300

# Thresholds to test
thresholds = np.arange(0.10, 1.00, 0.10)

def check_thresholds(model_name, probabilities):
    results = []

    for threshold in thresholds:

        # Predict churn when probability is at least the threshold
        predictions = (probabilities >= threshold).astype(int)

        # Count false positives and false negatives
        false_positives = ((y_valid == 0) & (predictions == 1)).sum()
        false_negatives = ((y_valid == 1) & (predictions == 0)).sum()

        # Calculate total business cost
        total_cost = (
            false_negatives * missed_churn_cost
            + false_positives * unnecessary_offer_cost
        )

        results.append({
            "Model": model_name,
            "Threshold": round(threshold, 2),
            "False Positives": false_positives,
            "Missed Churners": false_negatives,
            "Total Cost": total_cost
        })

    return pd.DataFrame(results)


logistic_costs = check_thresholds(
    "Logistic Regression", logistic_probabilities
)

forest_costs = check_thresholds(
    "Random Forest", forest_probabilities
)

# Combine both model results
threshold_results = pd.concat(
    [logistic_costs, forest_costs],
    ignore_index=True
)

print("\nVALIDATION THRESHOLD RESULTS")
print(threshold_results.to_string(index=False))

# Find the lowest-cost threshold for each model
best_logistic_threshold = logistic_costs.loc[
    logistic_costs["Total Cost"].idxmin()
]

best_forest_threshold = forest_costs.loc[
    forest_costs["Total Cost"].idxmin()
]

print("\nBEST LOGISTIC REGRESSION THRESHOLD")
print(best_logistic_threshold)

print("\nBEST RANDOM FOREST THRESHOLD")
print(best_forest_threshold)    

# ==========================================
# FINAL TEST SET EVALUATION
# ==========================================

from sklearn.metrics import confusion_matrix

# Use the selected Logistic Regression model
final_model = best_logistic_model
final_threshold = 0.20

# Predict churn probabilities for the test subscribers
test_probabilities = final_model.predict_proba(X_test)[:, 1]

# Classify subscribers using our selected threshold
test_predictions = (test_probabilities >= final_threshold).astype(int)

# Calculate confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

# Calculate evaluation metrics
test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(y_test, test_predictions, zero_division=0)
test_recall = recall_score(y_test, test_predictions, zero_division=0)
test_f1 = f1_score(y_test, test_predictions, zero_division=0)

# Calculate business cost
test_cost = (
    fn * missed_churn_cost
    + fp * unnecessary_offer_cost
)

print("\nFINAL TEST SET RESULTS")
print("Selected Model: Logistic Regression")
print("Selected Threshold:", final_threshold)

print("\nCONFUSION MATRIX")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nTEST METRICS")
print("Accuracy:", round(test_accuracy, 3))
print("Precision:", round(test_precision, 3))
print("Recall:", round(test_recall, 3))
print("F1 Score:", round(test_f1, 3))

print("\nBUSINESS COST")
print("Model Cost: INR", test_cost)

# Compare against simple business strategies
no_action_cost = 103 * missed_churn_cost
offer_everyone_cost = 377 * unnecessary_offer_cost

print("\nBASELINE BUSINESS COST")
print("No Action Cost: INR", no_action_cost)
print("Offer Everyone Cost: INR", offer_everyone_cost)


# Create outputs folder if it does not exist
output_folder = project_folder / "outputs"
output_folder.mkdir(exist_ok=True)

# Save the trained model
model_path = output_folder / "churn_model.joblib"

joblib.dump(final_model, model_path)

print("\nMODEL SAVED")
print(model_path)


# Save test predictions with actual churn values
test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"].values,
    "actual_churn": y_test.values,
    "churn_probability": test_probabilities,
    "predicted_churn": test_predictions
})

test_scores["alert_threshold"] = final_threshold

scores_path = output_folder / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

print("\nTEST SCORES SAVED")
print(scores_path)

print("\nFIRST FIVE TEST PREDICTIONS")
print(test_scores.head())

# ==========================================
# VERIFY SAVED MODEL
# ==========================================

# Load the saved model
loaded_model = joblib.load(model_path)

# Generate predictions using the loaded model
loaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

loaded_predictions = (
    loaded_probabilities >= final_threshold
).astype(int)

# Check whether predictions are identical
same_predictions = np.array_equal(
    test_predictions,
    loaded_predictions
)

print("\nSAVED MODEL VERIFICATION")
print("Predictions match:", same_predictions)

if same_predictions:
    print("Model verification successful!")
else:
    print("Model verification failed!")
    
# ==========================================
# FEATURE IMPORTANCE ANALYSIS
# ==========================================

# Get the feature names after preprocessing
feature_names = best_forest_model.named_steps[
    "preprocessor"
].get_feature_names_out()

# Get Random Forest feature importance values
forest_importance = best_forest_model.named_steps[
    "model"
].feature_importances_

# Create a table of feature importance
importance_table = pd.DataFrame({
    "Feature": feature_names,
    "Importance": forest_importance
})

# Sort features from most important to least important
importance_table = importance_table.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(importance_table.head(5).to_string(index=False))


# ==========================================
# LOGISTIC REGRESSION COEFFICIENTS
# ==========================================

# Get Logistic Regression coefficients
logistic_coefficients = best_logistic_model.named_steps[
    "model"
].coef_[0]

# Create a table of coefficients
coefficient_table = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": logistic_coefficients
})

# Sort by coefficient
coefficient_table = coefficient_table.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nTOP 5 FEATURES INCREASING CHURN")
print(coefficient_table.head(5).to_string(index=False))

print("\nTOP 5 FEATURES REDUCING CHURN")
print(coefficient_table.tail(5).sort_values(
    by="Coefficient"
).to_string(index=False))