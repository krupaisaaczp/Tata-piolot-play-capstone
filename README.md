
# Tata Play Copilot

## Project Overview

This project develops a customer analytics and AI-powered support copilot for Tata Play.

It combines data analytics, machine learning, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG) to understand customer behaviour, predict churn, identify customer segments, estimate future spending, and assist customer support teams.

The project is divided into four parts:

- **Part A:** Data Foundation
- **Part B:** Churn Prediction
- **Part C:** Customer Segmentation and Spend Prediction
- **Part D:** AI-Powered Support Copilot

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

## 1. Customer Segmentation

Applied K-means clustering using:
- Tenure months
- Weekly viewing hours
- Monthly recharge amount

Compared K values from 2 to 8 using inertia and silhouette score.

Selected K=4 to create four meaningful customer segments.

| Segment | Subscribers | Average Tenure | Average Recharge | Churn Rate |
|---|---:|---:|---:|---:|
| Budget Customers | 593 | 23.6 | ₹301.33 | 22.4% |
| Loyal Customers | 543 | 34.2 | ₹559.73 | 13.4% |
| Premium Customers | 480 | 34.2 | ₹942.32 | 10.6% |
| At-Risk Customers | 784 | 6.3 | ₹513.51 | 32.8% |

The At-Risk Customers segment had the highest churn rate, while Premium Customers had the lowest churn rate.

## 2. New Subscriber Assignment

Tested the segmentation model using a new subscriber with:

- Tenure: 4 months
- Weekly viewing hours: 15
- Monthly recharge: ₹520

The subscriber was assigned to the At-Risk Customers segment using Euclidean distance.

The manual assignment matched the K-means prediction.

## 3. Correlation and Spend Prediction

Identified five highly correlated feature pairs with correlation above 0.90.

Trained three regression models using non-churned subscribers:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | ₹19.71 | ₹24.18 | 0.9937 |
| Ridge Regression | ₹19.71 | ₹24.18 | 0.9937 |
| Lasso Regression | ₹19.67 | ₹24.14 | 0.9937 |

Lasso reduced the coefficients of `hours_watched_per_week` and `channels_watched` to zero.

The coefficient stability experiment showed standard deviations of:
- Linear Regression: 2.220
- Ridge Regression: 2.219

Ridge Regression provided only a marginal improvement in coefficient stability.

## 4. Revenue at Risk

Calculated revenue at risk using:

**Revenue at Risk = Churn Probability × Predicted Next-Cycle Spend**

Ranked the 480 Part B test subscribers and saved the top 15 in `outputs/retention_priority.csv`.

14 of the top 15 subscribers were actual churners.

This is a retrospective evaluation because actual churn outcomes were already known for the test subscribers.

## 5. Shared Feature Engineering

Created `features.py` to provide a common feature-building function for the churn prediction and retention copilot components.

This ensures that the same feature definitions are used when training the churn model and generating subscriber predictions.

Verified that the shared feature-building function produces exactly the same feature values as the original Part B implementation.

**Verification Result:** All feature values match exactly.

## 6. Files Created

- `customer_segmentation.py` – Performs customer segmentation and spend prediction.
- `features.py` – Contains reusable feature engineering functions.
- `compare_features.py` – Compares the shared features with the original implementation.
- `test_features.py` – Tests the feature-building function.
- `outputs/segments.csv` – Stores subscriber segment assignments.
- `outputs/retention_priority.csv` – Stores the top 15 subscribers ranked by revenue at risk.

---

# Part D: AI-Powered Support Copilot

## 1. Project Objective

Developed an AI-powered support copilot to assist Tata Play customer support teams with ticket classification, information extraction, policy-based question answering and customer retention.

The copilot combines LLMs, prompt engineering, structured output validation, RAG and machine learning predictions.

## 2. LLM Client

Created a reusable LLM client in `llm_client.py`.

Key features:

- Supports mock and live LLM modes.
- Uses OpenRouter-compatible API requests.
- Reads the API key from an environment variable.
- Supports configurable temperature and maximum token limits.
- Handles rate limits using retry logic and exponential backoff.
- Handles authentication and request errors.
- Detects responses that have been cut short because of token limits.

The mock LLM was used for controlled testing without requiring paid API calls.

**Rate Limit Test:**
- Total successful requests: 30
- Total HTTP attempts: 33
- Rate limits recovered: 3

Also tested missing authorization, invalid endpoints, token limits and stateless conversation behaviour.

## 3. Ticket Classification

Created `ticket_classification.py` to classify customer support tickets into four categories:

- Billing
- Signal
- Plan Change
- Cancellation

Used 150 support tickets, of which 146 were readable.

Compared weak prompting, strong zero-shot prompting and few-shot prompting.

| Approach | Valid Classifications | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak Prompt | 0 | 0 | 0% |
| Strong Zero-Shot | 146 | 123 | 84.25% |
| Few-Shot | 146 | 142 | 97.26% |

Few-shot prompting achieved the best result, with 142 correct predictions out of 146 readable tickets.

Four classification errors remained:
- T0041
- T0094
- T0110
- T0136

The experiment demonstrated that providing clear category definitions and relevant examples significantly improves classification quality.

**Output:** `outputs/ticket_classification.csv`

## 4. Structured Ticket Extraction

Created `ticket_extraction.py` to extract structured information from customer support tickets.

Used Pydantic to define and validate the `TicketRecord` model.

Extracted fields:

- Subscriber ID
- Ticket category
- Urgency
- Refund requirement

Validation rules include:
- Ticket category must belong to the allowed categories.
- Urgency must be an integer between 1 and 5.
- Refund requirement must be a boolean.

Processed all 150 tickets using structured output parsing and retry handling.

**Results:**

| Result | Count |
|---|---:|
| Total Tickets | 150 |
| Successfully Extracted | 146 |
| Manual Review Required | 4 |

The four tickets requiring manual review were:
- T0018
- T0059
- T0104
- T0141

Additional results:
- Refund requests extracted: 31
- Missing subscriber IDs: 75

Also tested string-to-integer conversion and validation of invalid urgency values and ticket categories.

**Output:** `outputs/ticket_extractions.jsonl`

## 5. Retrieval-Augmented Generation (RAG)

Created `rag_system.py` to answer customer questions using Tata Play policy documents.

Implemented the following components:

- Loaded five policy documents.
- Split documents into chunks using a 400-character chunk size and 60-character overlap.
- Generated embeddings using HuggingFace `all-MiniLM-L6-v2`.
- Stored embeddings in a Chroma vector database using cosine similarity.
- Retrieved the three most relevant policy chunks for each question.
- Used a grounded prompt to restrict answers to the retrieved context.

A similarity threshold of 0.32 was used to reject questions without sufficient policy support.

**Evaluation Results:**

| Metric | Result |
|---|---:|
| Evaluation Questions | 16 |
| Answerable Questions | 12 |
| Unanswerable Questions | 4 |
| Correct Top-1 Retrieval | 12/12 |
| Correct Top-3 Retrieval | 12/12 |
| Keyword Baseline | 10/12 |
| Grounded Expected Facts | 12/12 |
| Correct Fallback Responses | 4/4 |

The system returned the following fallback response when sufficient information was unavailable:

`I don't have enough information to answer that.`

Also experimented with smaller chunks of 200 characters and 30-character overlap. The smaller chunk experiment produced 25 chunks but did not improve the overall grounded answer results.

**Output:** `outputs/rag_eval.csv`

## 6. Retention Copilot

Created `copilot.py` to combine churn prediction, customer segmentation, policy retrieval and LLM-generated retention recommendations.

The copilot processes the 15 highest-priority subscribers identified in Part C.

### Workflow

1. Loads the trained churn prediction model.
2. Loads subscriber and recharge information from the cleaned datasets and SQLite database.
3. Retrieves subscriber segment information.
4. Rebuilds the shared model features using `features.py`.
5. Generates churn probabilities using the saved model.
6. Verifies that generated probabilities match the Part C retention priority results.
7. Assigns a risk band to each subscriber.
8. Retrieves relevant retention policy information using the RAG pipeline.
9. Generates a structured retention brief using the LLM.
10. Validates the generated brief using Pydantic.
11. Saves the final retention briefs in JSONL format.

### Risk Classification

Used the following risk bands:

| Risk Band | Churn Probability |
|---|---|
| High | 0.40 or above |
| Medium | 0.20 to below 0.40 |
| Low | Below 0.20 |

All 15 selected subscribers were classified as High risk because their churn probabilities were above 0.40.

### Retention Brief Validation

Used Pydantic to validate the generated `RetentionBrief` model.

Each brief contains:

- Subscriber ID
- Risk band
- Recommended retention action
- Policy source

The system also verifies that the subscriber ID and risk band match the calculated values and that the policy source refers to the expected retention policy document.

### Final Results

| Metric | Result |
|---|---:|
| Priority Subscribers Processed | 15 |
| Valid Retention Briefs | 15 |
| High-Risk Subscribers | 15 |
| Valid Policy Sources | 15 |

**Recommended Actions Generated:**

| Recommended Action | Subscribers |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 8 |
| 15% loyalty discount on the next three recharges | 4 |
| Free add-on pack for 2 months | 3 |

All 15 retention briefs were successfully generated and saved.

**Output:** `outputs/retention_briefs.jsonl`

## 7. Part D Files Created

- `llm_client.py` – Reusable mock/live LLM client.
- `test_llm_client.py` – Tests the LLM client.
- `test_rate_limit.py` – Tests rate-limit handling.
- `ticket_classification.py` – Classifies support tickets.
- `ticket_extraction.py` – Extracts structured ticket information.
- `check_extractions.py` – Checks ticket extraction results.
- `rag_system.py` – Implements policy-based RAG.
- `copilot.py` – Implements the end-to-end retention copilot.
- `outputs/ticket_classification.csv` – Classification results.
- `outputs/ticket_extractions.jsonl` – Structured ticket extraction results.
- `outputs/rag_eval.csv` – RAG evaluation results.
- `outputs/retention_briefs.jsonl` – Generated retention briefs.

---

# Technologies Used

- **Python** – Data processing and application development.
- **Pandas** – Data cleaning and manipulation.
- **NumPy** – Numerical operations.
- **SQLite** – Database creation and SQL analysis.
- **Scikit-learn** – Data preprocessing, machine learning and clustering.
- **Joblib** – Saving and loading trained models.
- **Pydantic** – Structured data validation.
- **LangChain** – Prompt templates, output parsers and RAG components.
- **HuggingFace** – Text embeddings.
- **ChromaDB** – Vector storage and similarity search.
- **Requests** – HTTP requests to LLM APIs.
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

# Configuration

The LLM client supports mock and live modes.

**Mock Mode (Default):**

```powershell
$env:LLM_MODE="mock"
```

Mock mode uses the provided `mock_llm.py` implementation and does not require an API key.

**Live Mode:**

```powershell
$env:LLM_MODE="live"
$env:OPENROUTER_API_KEY="your-api-key"
```

Keep API keys private. Never commit API keys or `.env` files to GitHub.

---

# How to Run

Run scripts from the root project directory.

### Part A – Data Foundation

```bash
python generate_data.py
python clean_data.py
python create_database.py
python run_queries.py
```

### Part B – Churn Prediction

```bash
python train_churn_model.py
```

### Part C – Customer Segmentation and Spend Prediction

```bash
python customer_segmentation.py
python test_features.py
python compare_features.py
```

### Part D – Support Copilot

```bash
python test_llm_client.py
python test_rate_limit.py
python ticket_classification.py
python ticket_extraction.py
python check_extractions.py
python rag_system.py
python copilot.py
```

**Note:** Part D uses the cleaned datasets, SQLite database, trained churn model, policy documents and output files generated in earlier parts. Complete the earlier parts before running the full copilot workflow.

---

# Results and Evaluation

The project demonstrates how data analytics, machine learning and LLM-based systems can support customer retention and customer service operations.

Key achievements:

- Cleaned and structured 2,400 subscriber records and 12,985 recharge records.
- Created a relational SQLite database and performed SQL analysis.
- Developed a churn prediction model with 88.3% test recall.
- Reduced test business cost to ₹40,200 compared with ₹1,23,600 for the do-nothing strategy.
- Identified four meaningful customer segments using K-means clustering.
- Built spend prediction models with an R² score of approximately 0.9937.
- Ranked subscribers based on estimated revenue at risk.
- Achieved 97.26% ticket classification accuracy using few-shot prompting.
- Extracted structured information from 146 of 150 support tickets.
- Achieved correct top-1 retrieval for all 12 answerable RAG evaluation questions.
- Generated and validated 15 retention briefs using the end-to-end copilot.

---

# Project Status

| Part | Description | Status |
|---|---|---|
| Part A | Data Foundation | Completed |
| Part B | Churn Prediction | Core model completed; leakage experiment pending |
| Part C | Customer Segmentation and Spend Prediction | Completed |
| Part D | AI-Powered Support Copilot | Core implementation and evaluation completed |

---

# Conclusion

The Tata Play Copilot project brings together customer analytics, machine learning and generative AI into a single workflow.

It can identify subscribers at risk of churning, understand different customer segments, estimate future spending, classify customer support tickets, extract useful ticket information and answer policy-related questions.

The final retention copilot combines these capabilities to generate structured, policy-grounded retention recommendations for high-priority subscribers.

This project demonstrates how data-driven predictions and AI-assisted workflows can help improve customer support and retention decision-making.
