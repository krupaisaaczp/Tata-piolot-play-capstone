
import pandas as pd
import mock_llm

from pathlib import Path
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from llm_client import call_llm


# Find the project folders
project_folder = Path(__file__).parent
raw_folder = project_folder / "data" / "raw"
output_folder = project_folder / "outputs"

output_folder.mkdir(exist_ok=True)


# Define the structure of extracted ticket information
class TicketRecord(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


print("TICKET RECORD MODEL CREATED SUCCESSFULLY")



print("\nTEST 1: STRING TO INTEGER CONVERSION")

try:
    record = TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print("Converted urgency:", record.urgency)
    print("Data type:", type(record.urgency).__name__)

except ValidationError as error:
    print(error)


print("\nTEST 2: INVALID URGENCY")

try:
    record = TicketRecord(
        subscriber_id="TP00123",
        category="billing",
        urgency=9,
        wants_refund=True
    )

except ValidationError as error:
    print("Validation failed!")
    print("Error type:", error.errors()[0]["type"])


print("\nTEST 3: INVALID CATEGORY")

try:
    record = TicketRecord(
        subscriber_id="TP00123",
        category="refund",
        urgency=3,
        wants_refund=True
    )

except ValidationError as error:
    print("Validation failed!")
    print("Error type:", error.errors()[0]["type"])



# Create a parser that validates the LLM response
parser = PydanticOutputParser(pydantic_object=TicketRecord)


# Create the system prompt for ticket extraction
extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        TICKET EXTRACTOR

        Extract the required information from the customer support ticket.

        Follow these rules:
        - Extract the subscriber ID if it is available.
        - If no subscriber ID is present, use null.
        - Select the correct category from the allowed categories.
        - Assign urgency from 1 to 5.
        - Set wants_refund to true only when the customer wants a refund.
        - Do not invent information.

        {format_instructions}
        """
    ),
    ("human", "{ticket_text}")
])


# Insert the Pydantic format instructions into the prompt
extraction_prompt = extraction_prompt.partial(
    format_instructions=parser.get_format_instructions()
)


print("\nEXTRACTION PROMPT CREATED SUCCESSFULLY")


def run_extraction(prompt_value):
    """
    Convert LangChain messages into API messages and call the LLM.
    """

    formatted_messages = prompt_value.to_messages()

    api_messages = []

    for message in formatted_messages:

        if message.type == "system":
            role = "system"
        elif message.type == "human":
            role = "user"
        elif message.type == "ai":
            role = "assistant"
        else:
            continue

        api_messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(api_messages)


# Connect the extraction prompt to the LLM and Pydantic parser
extraction_chain = extraction_prompt | run_extraction | parser

print("\nEXTRACTION CHAIN CREATED SUCCESSFULLY")



# Load the support tickets
tickets = pd.read_csv(raw_folder / "tickets.csv")


# Select the first ticket for testing
sample_ticket = tickets.iloc[0]["text"]

print("\nSAMPLE TICKET:")
print(sample_ticket)


# Reset the mock before this independent test
mock_llm.reset()


# Extract structured information
try:
    extracted_record = extraction_chain.invoke({
        "ticket_text": sample_ticket
    })

    print("\nEXTRACTED TICKET INFORMATION")
    print(extracted_record.model_dump())

except Exception as error:
    print("\nEXTRACTION FAILED:")
    print(error)


import json
from pydantic import ValidationError


# Load all support tickets
tickets = pd.read_csv(raw_folder / "tickets.csv")


def extract_ticket_with_retry(ticket_text):
    """
    Extract ticket information and retry if validation fails.
    """

    # Start with the original extraction prompt
    messages = extraction_prompt.format_messages(
        ticket_text=ticket_text
    )

    # Convert LangChain messages into API message dictionaries
    api_messages = []

    for message in messages:

        if message.type == "system":
            role = "system"
        elif message.type == "human":
            role = "user"
        else:
            continue

        api_messages.append({
            "role": role,
            "content": message.content
        })

    # Try the extraction up to three times
    for attempt in range(3):

        try:
            response = call_llm(api_messages)

            # Validate the response using Pydantic
            record = parser.parse(response)

            return record.model_dump(), "success"

        except Exception as error:

            print(
                f"Extraction failed on attempt {attempt + 1}: {error}"
            )

            # Stop if both retries have been used
            if attempt == 2:
                break

            # Add the failed response and validation error
            api_messages.append({
                "role": "assistant",
                "content": response if "response" in locals() else ""
            })

            api_messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + "\nPlease correct the previous response."
                )
            })

    return None, "manual_review"


# Reset the mock once before the full extraction run
mock_llm.reset()

extraction_results = []

for index, ticket in tickets.iterrows():

    ticket_id = ticket["ticket_id"]
    ticket_text = ticket["text"]

    print(f"Processing ticket {index + 1}/150: {ticket_id}")

    if pd.isna(ticket_text) or not str(ticket_text).strip() or str(ticket_text).strip() == "...":
        result = {
            "ticket_id": ticket_id,
            "status": "manual_review",
            "extracted": None
        }

    else:
        extracted_data, status = extract_ticket_with_retry(
            str(ticket_text)
        )

        result = {
            "ticket_id": ticket_id,
            "status": status,
            "extracted": extracted_data
        }

    extraction_results.append(result)


# Save all extraction results as JSON Lines
output_file = output_folder / "ticket_extractions.jsonl"

with open(output_file, "w", encoding="utf-8") as file:
    for result in extraction_results:
        file.write(json.dumps(result) + "\n")


# Display final extraction summary
successful = sum(
    result["status"] == "success"
    for result in extraction_results
)

manual_review = sum(
    result["status"] == "manual_review"
    for result in extraction_results
)

print("\nTICKET EXTRACTION COMPLETED")
print("Total tickets:", len(extraction_results))
print("Successfully extracted:", successful)
print("Manual review:", manual_review)
print("Saved to:", output_file)
