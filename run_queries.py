
import sqlite3
import pandas as pd
from pathlib import Path


base_path = Path(__file__).parent
db_path = base_path / "data" / "tataplay.db"
query_path = base_path / "sql" / "queries.sql"

conn = sqlite3.connect(db_path)

try:
    with open(query_path, "r", encoding="utf-8") as file:
        sql_text = file.read()

    queries = [q.strip() for q in sql_text.split(";") if q.strip()]

    print("TATA PLAY QUERY RESULTS\n")

    for i, query in enumerate(queries, 1):
        print(f"\nQuery {i}")
        print()

        df = pd.read_sql_query(query, conn)

        print(df.to_string(index=False))

        if i == 2:
            print("\nSubscribers who never recharged:", len(df))

            if "tenure_months" in df.columns:
                zero_tenure = (df["tenure_months"] == 0).sum()
                print("Subscribers with zero tenure:", zero_tenure)

        elif i == 3:
            if {"city", "row_number_rank"}.issubset(df.columns):
                print("\nTop spender count in each city:")
                print(
                    df[df["row_number_rank"] == 1]
                    .groupby("city")
                    .size()
                )

                print("\nFirst four Kolkata rankings:")
                print(
                    df[df["city"] == "Kolkata"]
                    .head(4)
                    .to_string(index=False)
                )

        elif i == 4:
            print("\nTotal rows:", len(df))

            if not df.empty and "running_total" in df.columns:
                print("Final running total:", df["running_total"].iloc[-1])

finally:
    conn.close()

print("\nCompleted.")
