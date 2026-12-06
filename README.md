
# Tata Play Copilot

## Project Overview

This project develops a customer analytics and AI-powered support copilot for Tata Play.

It uses data analytics, machine learning and AI techniques to understand customer behaviour, predict churn, identify customer segments and assist with customer support.

The project is divided into four parts:

- **Part A:** Data Foundation
- **Part B:** Churn Prediction
- **Part C:** Customer Segmentation and Spend Prediction
- **Part D:** Support Copilot

---

# Part A: Data Foundation

## 1. Data Cleaning

Cleaned the raw Tata Play datasets to make them suitable for analysis.

**Subscribers Dataset:**
- Removed 15 duplicate rows.
- Converted 6 invalid age values into missing values.
- Standardized city names and auto-renew values.
- Preserved missing values without performing imputation.

**Recharges Dataset:**
- Removed 60 duplicate rows.
- Removed 10 recharge records with invalid subscriber references.
- Standardized recharge status values.
- Converted recharge amounts into numeric format.
- Rebuilt 364 missing recharge amounts using subscriber monthly recharge values.

## 2. Database Creation

Created a SQLite database named `tataplay.db` containing three tables.

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

## 3. SQL Analysis

Created `sql/queries.sql` containing four SQL queries:

1. **Revenue by Plan:** Calculated total revenue, average recharge amount, and unique subscriber count for each plan.
2. **Subscribers Without Successful Recharges:** Used LEFT JOIN to identify subscribers who never completed a successful recharge.
3. **City-wise Subscriber Rankings:** Used RANK(), DENSE_RANK(), and ROW_NUMBER() to compare subscriber spending rankings across cities.
4. **Running Recharge Total:** Calculated the cumulative successful recharge amount for subscriber TP00010.

## 4. Key Results

- Total cleaned subscribers: **2,400**
- Total cleaned recharge records: **12,985**
- Successful recharges: **11,442**
- Failed recharges: **1,422**
- Pending recharges: **121**
- Total successful recharge revenue: **₹64,57,573**
- Subscribers without successful recharges: **76**
- Subscribers with zero tenure among them: **68**
- TP00010 final running recharge total: **₹2,490**

## 5. Files Created

- `clean_data.py` – Cleans subscriber and recharge datasets.
- `create_database.py` – Creates the SQLite database and tables.
- `run_queries.py` – Executes and displays SQL query results.
- `sql/queries.sql` – Contains the four SQL analysis queries.
- `data/clean/` – Stores cleaned CSV files.
- `data/tataplay.db` – Stores the SQLite database.

---

# Part B: Churn Prediction

## 1. Project Objective

Developed a machine learning model to predict which Tata Play subscribers are likely to churn in April 2026.

The objective is to help Tata Play identify customers at risk of leaving and take proactive retention actions.

## 2. Dataset and Target Variable

Used the cleaned subscriber and recharge datasets from Part A.

- Total subscribers: **2,400**
- Non-churners: **1,886**
- Churners: **514**
- Churn rate: **21.42%**

The target variable was `churned`, where:
- 0 represents a subscriber who did not churn.
- 1 represents a subscriber who churned.

## 3. Feature Engineering

Created three additional features using recharge history:

- `n_success_6m` – Number of successful recharges in the previous six months.
- `n_failed_6m` – Number of failed recharges in the previous six months.
- `recency_days` – Number of days since the last successful recharge.

The final dataset contained 16 model features:
- 12 numerical features.
- 4 categorical features.

Subscriber IDs and potential data leakage columns were excluded from the actual model.

## 4. Data Splitting and Preprocessing

Used stratified splitting with random state 42.

| Dataset | Subscribers | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Testing | 480 | 103 |

Applied the following preprocessing techniques:

- Median imputation for numerical features.
- StandardScaler for numerical features.
- Most frequent imputation for categorical features.
- OneHotEncoder for categorical features.

The preprocessing pipeline was fitted using training data only.

After preprocessing, the dataset contained 31 transformed features with no missing values.

## 5. Model Training and Evaluation

Compared four initial models:

- Majority Baseline
- Logistic Regression
- Decision Tree
- Random Forest

Logistic Regression achieved the highest initial validation F1 score of 0.515.

Decision Tree and Random Forest models showed signs of overfitting, with perfect training accuracy but lower validation performance.

A decision tree depth experiment was also performed using depths from 1 to 10.

## 6. Hyperparameter Tuning

Used GridSearchCV with five-fold StratifiedKFold cross-validation and F1 scoring.

The search included 45 parameter combinations and 225 total model fits.

**Best Logistic Regression:**
- C = 100
- Cross-validation F1 = 0.507

**Best Random Forest:**
- Maximum depth = None
- Maximum features = 5
- Number of trees = 100
- Cross-validation F1 = 0.475

## 7. Threshold Selection

Evaluated classification thresholds from 0.10 to 0.90 using validation data.

Business costs:
- Missing an actual churner: ₹1,200
- Making an unnecessary retention offer: ₹300

Selected model comparison:

| Model | Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,100 |
| Random Forest | 0.20 | ₹60,300 |

Logistic Regression was selected because it achieved the lower validation business cost.

The final alert threshold was set to 0.20.

## 8. Final Model Evaluation

Evaluated the selected Logistic Regression model on the reserved test dataset.

**Test Results:**

| Metric | Result |
|---|---:|
| Accuracy | 79.6% |
| Precision | 51.4% |
| Recall | 88.3% |
| F1 Score | 0.650 |
| Business Cost | ₹40,200 |

**Confusion Matrix:**

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 291 | 86 |
| Actual Churn | 12 | 91 |

**Business Cost Comparison:**

| Strategy | Cost |
|---|---:|
| Do Nothing | ₹1,23,600 |
| Offer Everyone | ₹1,13,100 |
| Selected Model | ₹40,200 |

The selected model reduced business cost by ₹83,400 compared with taking no retention action.

## 9. Feature Importance and Interpretation

The Random Forest model identified `support_calls_90d` as the most important feature, with an importance score of approximately 0.136.

Other important features included:
- `tenure_months`
- `recency_days`
- `hours_watched_per_week`
- `hd_hours_per_week`

The Logistic Regression model showed that more support calls, not having auto-renew enabled, longer recharge gaps and failed recharges were associated with higher predicted churn likelihood.

Auto-renew enabled, longer tenure and certain payment categories were associated with lower predicted churn likelihood.

These findings suggest that Tata Play should pay attention to customers with frequent support calls, irregular recharges and declining engagement.

Proactive support and timely retention offers may help reduce customer churn.

These relationships represent model associations and do not establish causation.

## 10. Model Saving and Verification

Saved the selected Logistic Regression model using Joblib.

Generated files:

- `outputs/churn_model.joblib` – Saved churn prediction model.
- `outputs/test_scores.csv` – Contains actual churn values, predicted probabilities, predicted classes and alert thresholds.

Reloaded the saved model and verified that its predictions matched the original predictions.

**Verification Result:** Predictions match: True.

## 11. Conclusion

Developed a churn prediction model that achieved 79.6% test accuracy, 88.3% recall and an F1 score of 0.650.

The model achieved a test business cost of ₹40,200, demonstrating how machine learning can help Tata Play identify potential churners and prioritize retention efforts.

---

# Part C: Customer Segmentation and Spend Prediction

### 1. Customer Segmentation

Applied K-means clustering using:
- Tenure months
- Weekly viewing hours
- Monthly recharge amount

Compared K values from 2 to 8 using inertia and silhouette score.

Selected K=4 to create four meaningful customer segments:

| Segment | Subscribers | Average Tenure | Average Recharge | Churn Rate |
|---|---:|---:|---:|---:|
| Budget Customers | 593 | 23.6 | ₹301.33 | 22.4% |
| Loyal Customers | 543 | 34.2 | ₹559.73 | 13.4% |
| Premium Customers | 480 | 34.2 | ₹942.32 | 10.6% |
| At-Risk Customers | 784 | 6.3 | ₹513.51 | 32.8% |

### 2. New Subscriber Assignment

Assigned a new subscriber with:
- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: ₹520

The subscriber was assigned to the At-Risk Customers segment using Euclidean distance. The manual assignment matched the K-means prediction.

### 3. Correlation and Spend Prediction

Identified five highly correlated feature pairs with correlation above 0.90.

Trained three regression models using non-churned subscribers:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | ₹19.71 | ₹24.18 | 0.9937 |
| Ridge Regression | ₹19.71 | ₹24.18 | 0.9937 |
| Lasso Regression | ₹19.67 | ₹24.14 | 0.9937 |

Lasso reduced the coefficients of `hours_watched_per_week` and `channels_watched` to zero.

The coefficient stability experiment showed standard deviations of 2.220 for Linear Regression and 2.219 for Ridge Regression.

### 4. Revenue at Risk

Calculated revenue at risk using:

Revenue at Risk = Churn Probability × Predicted Next-Cycle Spend

Ranked the 480 Part B test subscribers and saved the top 15 in `outputs/retention_priority.csv`.

14 of the top 15 subscribers were actual churners.

This is a retrospective evaluation because actual churn outcomes were already known for the test subscribers.

---

# Part D: Support Copilot


# Technologies Used

The project uses the following technologies:

- **Python** – Data processing and machine learning.
- **Pandas** – Data cleaning and manipulation.
- **NumPy** – Numerical operations.
- **SQLite** – Database creation and SQL analysis.
- **Scikit-learn** – Data preprocessing, model training and evaluation.
- **Joblib** – Saving and loading trained machine learning models.
- **Git and GitHub** – Version control and project management.

---

# Installation

1. Clone the repository:

   ```bash
   git clone <your-github-repository-url>
   ```

2. Navigate to the project folder:

   ```bash
   cd Tata-Play-Copilot
   ```

3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate the virtual environment on Windows:

   ```powershell
   venv\Scripts\activate
   ```

5. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

# How to Run

Run the project scripts from the root project directory.

**Part A – Data Foundation**

```bash
python generate_data.py
python clean_data.py
python create_database.py
python run_queries.py
```

**Part B – Churn Prediction**

```bash
python train_churn_model.py
```

Parts C and D execution instructions will be added after their implementation.

---

# Results and Evaluation

The project is designed to demonstrate how data analytics and machine learning can support customer retention and customer service operations at Tata Play.

Completed work:

- Part A: Data cleaning, database creation and SQL analysis.
- Part B: Churn prediction, model evaluation and business cost analysis.

Parts C and D will be documented after implementation.

---

# Project Status

| Part | Description | Status |
|---|---|---|
| Part A | Data Foundation | Completed |
| Part B | Churn Prediction | Core model completed; leakage experiment pending |
| Part C | Customer Segmentation and Spend Prediction | Pending |
| Part D | Support Copilot | Pending |
