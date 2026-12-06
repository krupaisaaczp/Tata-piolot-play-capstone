
import json
from pathlib import Path

project_folder = Path(__file__).parent
output_file = project_folder / "outputs" / "ticket_extractions.jsonl"

# Read all extracted ticket records
with open(output_file, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]

# Keep only successfully extracted records
successful_records = [
    result["extracted"]
    for result in results
    if result["status"] == "success"
]

# Calculate extraction statistics
refund_count = sum(
    record["wants_refund"] is True
    for record in successful_records
)

missing_id_count = sum(
    record["subscriber_id"] is None
    for record in successful_records
)

manual_review_ids = [
    result["ticket_id"]
    for result in results
    if result["status"] == "manual_review"
]

print("\nEXTRACTION QUALITY CHECK")
print("------------------------")
print("Total tickets:", len(results))
print("Successful extractions:", len(successful_records))
print("Manual review:", len(manual_review_ids))
print("Wants refund:", refund_count)
print("Missing subscriber IDs:", missing_id_count)
print("Manual review ticket IDs:", manual_review_ids)
