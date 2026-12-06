
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).parent
raw_folder = project_folder / "data" / "raw"

# Load the ticket data and few-shot examples
tickets = pd.read_csv(raw_folder / "tickets.csv")
examples = pd.read_csv(raw_folder / "few_shot_examples.csv")

print("TICKETS DATA")
print("Shape:", tickets.shape)
print("Columns:", tickets.columns.tolist())
print(tickets.head(3).to_string(index=False))

print("\nFEW-SHOT EXAMPLES")
print("Shape:", examples.shape)
print("Columns:", examples.columns.tolist())
print(examples.head(5).to_string(index=False))
