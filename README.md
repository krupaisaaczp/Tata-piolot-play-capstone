# Tata Play Copilot

## Project Overview

This project develops a customer analytics and AI-powered
support copilot for Tata Play.

## Part A: Data Foundation
### 1. Data Cleaning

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

### 2. Database Creation

Created a SQLite database named `tataplay.db` containing three tables.

| Table | Records |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### 3. SQL Analysis

Created `sql/queries.sql` containing four SQL queries:

1. **Revenue by Plan:** Calculated total revenue, average recharge amount, and unique subscriber count for each plan.
2. **Subscribers Without Successful Recharges:** Used LEFT JOIN to identify subscribers who never completed a successful recharge.
3. **City-wise Subscriber Rankings:** Used RANK(), DENSE_RANK(), and ROW_NUMBER() to compare subscriber spending rankings across cities.
4. **Running Recharge Total:** Calculated the cumulative successful recharge amount for subscriber TP00010.

### 4. Key Results

- Total cleaned subscribers: **2,400**
- Total cleaned recharge records: **12,985**
- Successful recharges: **11,442**
- Failed recharges: **1,422**
- Pending recharges: **121**
- Total successful recharge revenue: **₹64,57,573**
- Subscribers without successful recharges: **76**
- Subscribers with zero tenure among them: **68**
- TP00010 final running recharge total: **₹2,490**

### 5. Files Created

- `clean_data.py` – Cleans subscriber and recharge datasets.
- `create_database.py` – Creates the SQLite database and tables.
- `run_queries.py` – Executes and displays SQL query results.
- `sql/queries.sql` – Contains the four SQL analysis queries.
- `data/clean/` – Stores cleaned CSV files.
- `data/tataplay.db` – Stores the SQLite database.

## Part B: Churn Prediction

## Part C: Customer Segmentation and Spend Prediction

## Part D: Support Copilot

## Technologies Used

## Installation

## How to Run

## Results and Evaluation