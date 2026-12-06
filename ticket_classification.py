
import pandas as pd
import mock_llm

from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


# Find the project folders
project_folder = Path(__file__).parent
raw_folder = project_folder / "data" / "raw"
output_folder = project_folder / "outputs"

output_folder.mkdir(exist_ok=True)


# Load tickets and few-shot examples
tickets = pd.read_csv(raw_folder / "tickets.csv")
examples = pd.read_csv(raw_folder / "few_shot_examples.csv")


# Keep only readable tickets
# Exclude missing, blank and unreadable ticket text
readable_tickets = tickets[
    tickets["text"].notna()
    & tickets["text"].str.strip().ne("")
    & tickets["text"].str.strip().ne("...")
].copy()


print("Total tickets:", len(tickets))
print("Readable tickets:", len(readable_tickets))
print("Few-shot examples:", len(examples))


# Weak prompt
# This prompt intentionally has very little guidance
weak_prompt = "TICKET CLASSIFIER. Classify the ticket."


# Strong zero-shot prompt
strong_prompt = """
TICKET CLASSIFIER

ROLE:
You are a Tata Play customer support ticket classifier.

TASK:
Read the customer support ticket and identify its main category.

Choose exactly one category from these four labels:
- billing
- signal
- plan_change
- cancellation

Return only the label.
Do not explain your answer.
Do not create new labels.
"""


# Build the few-shot prompt using all 13 examples
few_shot_prompt = strong_prompt + "\n\nHere are examples:\n"

for _, example in examples.iterrows():
    few_shot_prompt += (
        f"Ticket: {example['text']}\n"
        f"Label: {example['label']}\n\n"
    )


# Create LangChain prompt templates
weak_template = ChatPromptTemplate.from_messages([
    ("system", weak_prompt),
    ("human", "{ticket_text}")
])

zero_shot_template = ChatPromptTemplate.from_messages([
    ("system", strong_prompt),
    ("human", "{ticket_text}")
])

few_shot_template = ChatPromptTemplate.from_messages([
    ("system", few_shot_prompt),
    ("human", "{ticket_text}")
])


print("\nPROMPT TEMPLATES CREATED SUCCESSFULLY")


def run_classification(prompt_value):
    """
    Convert a LangChain prompt into API messages and call the LLM.
    """

    formatted_messages = prompt_value.to_messages()

    api_messages = []

    for message in formatted_messages:

        # Convert LangChain roles into API roles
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


# Connect the prompt templates to the LLM function
weak_chain = weak_template | run_classification | StrOutputParser()
zero_shot_chain = zero_shot_template | run_classification | StrOutputParser()
few_shot_chain = few_shot_template | run_classification | StrOutputParser()


print("\nCLASSIFICATION CHAINS CREATED SUCCESSFULLY")


# Run the weak prompt on all readable tickets
mock_llm.reset()

weak_results = []

for ticket in readable_tickets["text"]:
    result = weak_chain.invoke({"ticket_text": ticket})
    weak_results.append(result)


# Run the zero-shot prompt on all readable tickets
mock_llm.reset()

zero_shot_results = []

for ticket in readable_tickets["text"]:
    result = zero_shot_chain.invoke({"ticket_text": ticket})
    zero_shot_results.append(result)


# Run the few-shot prompt on all readable tickets
mock_llm.reset()

few_shot_results = []

for ticket in readable_tickets["text"]:
    result = few_shot_chain.invoke({"ticket_text": ticket})
    few_shot_results.append(result)


# Create the final classification results
classification_results = pd.DataFrame({
    "ticket_id": readable_tickets["ticket_id"].values,
    "true_category": readable_tickets["true_category"].values,
    "zero_shot": zero_shot_results,
    "few_shot": few_shot_results
})


# Save the classification results
classification_results.to_csv(
    output_folder / "ticket_classification.csv",
    index=False
)


print("\nCLASSIFICATION RESULTS")
print("Total tickets classified:", len(classification_results))
print("Results saved to outputs/ticket_classification.csv")


# Calculate classification accuracy
zero_shot_correct = (
    classification_results["zero_shot"]
    == classification_results["true_category"]
).sum()

few_shot_correct = (
    classification_results["few_shot"]
    == classification_results["true_category"]
).sum()


print("\nZERO-SHOT ACCURACY:")
print(zero_shot_correct, "correct out of", len(classification_results))

print("\nFEW-SHOT ACCURACY:")
print(few_shot_correct, "correct out of", len(classification_results))


# Check how many predictions are valid category labels
valid_labels = {"billing", "signal", "plan_change", "cancellation"}

weak_valid = sum(
    result.strip() in valid_labels for result in weak_results
)

zero_shot_valid = sum(
    result.strip() in valid_labels for result in zero_shot_results
)

few_shot_valid = sum(
    result.strip() in valid_labels for result in few_shot_results
)


print("\nVALID LABEL COUNTS")
print("Weak prompt:", weak_valid, "out of 146")
print("Zero-shot:", zero_shot_valid, "out of 146")
print("Few-shot:", few_shot_valid, "out of 146")


# Find tickets where few-shot classification was incorrect
few_shot_errors = classification_results[
    classification_results["few_shot"]
    != classification_results["true_category"]
]


print("\nFEW-SHOT CLASSIFICATION ERRORS")
print(few_shot_errors.to_string(index=False))


# Display the original text of incorrectly classified tickets
print("\nORIGINAL TEXT OF INCORRECT TICKETS")

for ticket_id in few_shot_errors["ticket_id"]:

    ticket_text = tickets.loc[
        tickets["ticket_id"] == ticket_id, "text"
    ].iloc[0]

    print(f"\n{ticket_id}: {ticket_text}")
