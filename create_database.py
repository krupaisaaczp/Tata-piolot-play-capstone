
import sqlite3
import pandas as pd
from pathlib import Path


project_folder = Path(__file__).parent

subscribers_file = project_folder / "data" / "clean" / "subscribers_clean.csv"
recharges_file = project_folder / "data" / "clean" / "recharges_clean.csv"
plans_file = project_folder / "data" / "raw" / "plans.csv"

database_file = project_folder / "data" / "tataplay.db"

subscribers = pd.read_csv(subscribers_file)
recharges = pd.read_csv(recharges_file)
plans = pd.read_csv(plans_file)

connection = sqlite3.connect(database_file)

try:
    subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
    recharges.to_sql("recharges", connection, if_exists="replace", index=False)
    plans.to_sql("plans", connection, if_exists="replace", index=False)

    tables = ["subscribers", "recharges", "plans"]

    for table in tables:
        count = pd.read_sql_query(
            f"SELECT COUNT(*) AS total FROM {table}",
            connection
        )

        print(f"{table}: {count.iloc[0]['total']} records")

    print("\nDatabase created successfully.")

finally:
    connection.close()
