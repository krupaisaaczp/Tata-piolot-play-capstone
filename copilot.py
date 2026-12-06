import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import mock_llm

from pydantic import BaseModel, ValidationError
from typing import Literal

from features import build_model_features
from llm_client import call_llm

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

project_folder = Path(__file__).parent

database_path = project_folder / "data" / "tataplay.db"

subscribers_path = (
    project_folder / "data" / "clean" / "subscribers_clean.csv"
)

recharges_path = (
    project_folder / "data" / "clean" / "recharges_clean.csv"
)

priority_path = (
    project_folder / "outputs" / "retention_priority.csv"
)

segments_path = (
    project_folder / "outputs" / "segments.csv"
)

model_path = (
    project_folder / "outputs" / "churn_model.joblib"
)

policies_folder = project_folder / "data" / "policies"

output_path = (
    project_folder / "outputs" / "retention_briefs.jsonl"
)


# --------------------------------------------------
# RETENTION BRIEF VALIDATION MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    """Validate the retention brief returned by the LLM."""

    subscriber_id: str

    risk_band: Literal["High", "Medium", "Low"]

    recommended_action: str

    policy_source: str


# --------------------------------------------------
# LOAD THE SAVED CHURN MODEL
# --------------------------------------------------

def load_churn_model():
    """Load the saved churn prediction model."""

    saved_model = joblib.load(model_path)

    # The saved file may contain the model directly
    # or a dictionary containing the model.
    if hasattr(saved_model, "predict_proba"):
        return saved_model

    if isinstance(saved_model, dict):
        for key in ["model", "best_model", "pipeline", "classifier"]:
            possible_model = saved_model.get(key)

            if hasattr(possible_model, "predict_proba"):
                return possible_model

    raise ValueError(
        "Could not find a prediction model in churn_model.joblib."
    )


# --------------------------------------------------
# FIND CSV COLUMNS
# --------------------------------------------------

def find_column(data, possible_names):
    """Find a column using a list of possible column names."""

    for name in possible_names:
        if name in data.columns:
            return name

    raise ValueError(
        f"Could not find any of these columns: {possible_names}. "
        f"Available columns: {data.columns.tolist()}"
    )


# --------------------------------------------------
# READ SUBSCRIBER INFORMATION FROM SQLITE
# --------------------------------------------------

def get_subscriber_database_details(connection, subscriber_id):
    """
    Read tenure and failed recharge count from SQLite.

    Failed recharges are counted over the six months
    ending on 31 March 2026.
    """

    query = """
        SELECT
            s.tenure_months,
            COUNT(r.recharge_id) AS failed_recharges_6m

        FROM subscribers AS s

        LEFT JOIN recharges AS r
            ON s.subscriber_id = r.subscriber_id
            AND LOWER(TRIM(r.status)) = 'failed'
            AND DATE(r.recharge_date)
                BETWEEN DATE('2025-10-01')
                AND DATE('2026-03-31')

        WHERE s.subscriber_id = ?

        GROUP BY s.subscriber_id, s.tenure_months
    """

    result = pd.read_sql_query(
        query,
        connection,
        params=(subscriber_id,)
    )

    if result.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} was not found in SQLite."
        )

    # Convert missing database values into NaN.
    result = result.replace({None: np.nan})

    tenure = result.loc[0, "tenure_months"]

    failed_recharges = result.loc[0, "failed_recharges_6m"]

    if pd.isna(tenure):
        raise ValueError(
            f"Tenure is missing for subscriber {subscriber_id}."
        )

    # The prompt requires integer values.
    tenure = int(tenure)

    failed_recharges = int(failed_recharges)

    return tenure, failed_recharges


# --------------------------------------------------
# ASSIGN CHURN RISK BANDS
# --------------------------------------------------

def get_risk_band(probability):
    """Assign a risk band using the churn probability."""

    if probability >= 0.40:
        return "High"

    elif probability >= 0.20:
        return "Medium"

    return "Low"


# --------------------------------------------------
# BUILD THE POLICY RETRIEVER
# --------------------------------------------------

def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""

    chunks = []

    start = 0

    while start + overlap < len(text):

        chunk = text[start:start + size]

        chunks.append(chunk)

        start += size - overlap

    return chunks


def build_policy_retriever():
    """Load policy files and create an in-memory Chroma database."""

    documents = []
    document_ids = []

    policy_files = sorted(policies_folder.glob("*.txt"))

    if not policy_files:
        raise FileNotFoundError(
            "No policy files were found in data/policies."
        )

    for policy_file in policy_files:

        text = policy_file.read_text(encoding="utf-8")

        chunks = chunk_text(text)

        for chunk_number, chunk in enumerate(chunks):

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "source": policy_file.name,
                        "chunk": chunk_number
                    }
                )
            )

            document_ids.append(
                f"{policy_file.stem}_{chunk_number}"
            )

    print("\nPOLICY DOCUMENTS LOADED")
    print("Number of policy chunks:", len(documents))

    # Use the same MiniLM embedding model as the RAG task.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Explicitly use cosine distance.
    vector_database = Chroma(
        collection_name="retention_copilot_policies",
        embedding_function=embeddings,
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    vector_database.add_documents(
        documents=documents,
        ids=document_ids
    )

    return vector_database


# --------------------------------------------------
# RETRIEVE RELEVANT POLICY CHUNKS
# --------------------------------------------------

def retrieve_policy_context(
    vector_database,
    segment,
    risk_band,
    tenure,
    failed_recharges
):
    """Retrieve the three most relevant policy chunks."""

    # Include subscriber details in the retrieval query.
    query = (
        f"Retention offers and eligibility for a {segment} subscriber. "
        f"Churn risk band: {risk_band}. "
        f"Tenure: {tenure} months. "
        f"Failed recharges in the last six months: {failed_recharges}. "
        f"Auto-renew setup call, 7 day grace extension, "
        f"15 percent loyalty discount, free add-on pack for 2 months."
    )

    results = vector_database.similarity_search_with_score(
        query,
        k=3
    )

    policy_context = []

    for document, distance in results:

        source = document.metadata["source"]

        policy_context.append(
            f"[{source}]\n{document.page_content}"
        )

    return "\n\n".join(policy_context)


# --------------------------------------------------
# BUILD THE LLM PROMPT
# --------------------------------------------------

def build_retention_prompt(
    subscriber_id,
    risk_band,
    tenure,
    failed_recharges,
    segment,
    policy_context
):
    """Create the exact facts and policy context message."""

    system_message = """
RETENTION BRIEF

You are a Tata Play customer retention assistant.

Use the subscriber facts and retrieved policy context
to prepare a short retention recommendation.

Follow the retention policy exactly.

Rules:

1. High risk with 3 or more failed recharges:
   Recommend an auto-renew setup call and a 7 day grace extension.

2. High risk with tenure of 12 months or more:
   Recommend a loyalty discount of 15 percent.

3. Other High risk subscribers:
   Recommend a free add-on pack for 2 months.

4. Medium or Low risk:
   Do not recommend a retention offer.

Use only the supplied policy context.

Return a valid JSON object with exactly these fields:

subscriber_id
risk_band
recommended_action
policy_source

The policy_source must be the name of a real policy file
included in the supplied context.

Do not include markdown or additional explanations.
"""

    user_message = f"""
FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed_recharges}
segment: {segment}

POLICY CONTEXT:
{policy_context}
"""

    return [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]


# --------------------------------------------------
# GENERATE AND VALIDATE A RETENTION BRIEF
# --------------------------------------------------

def generate_retention_brief(
    messages,
    subscriber_id,
    risk_band,
    valid_policy_files
):
    """Generate a brief and retry if its response is invalid."""

    for attempt in range(2):

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        try:
            # Parse the JSON response.
            response_data = json.loads(response)

            # Validate the response with Pydantic.
            brief = RetentionBrief(**response_data)

            # Confirm the subscriber ID is correct.
            if brief.subscriber_id != subscriber_id:
                raise ValueError(
                    "Returned subscriber ID does not match."
                )

            # Confirm the risk band is correct.
            if brief.risk_band != risk_band:
                raise ValueError(
                    "Returned risk band does not match."
                )

            # Confirm that the policy source exists.
            if brief.policy_source not in valid_policy_files:
                raise ValueError(
                    "The returned policy source is invalid."
                )

            # Every retention recommendation must be supported
            # by the retention offers policy.
            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError(
                    "The recommendation must cite the retention offers policy."
                )

            return brief

        except (json.JSONDecodeError, ValidationError, ValueError) as error:

            if attempt == 0:

                print(
                    f"Validation failed for {subscriber_id}. "
                    f"Retrying: {error}"
                )

                # Add the validation error to the next request.
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "VALIDATION ERROR: "
                            f"{error}. Please return a corrected JSON response."
                        )
                    }
                )

            else:
                raise ValueError(
                    f"Could not create a valid brief for {subscriber_id}: {error}"
                )


# --------------------------------------------------
# MAIN RETENTION COPILOT
# --------------------------------------------------

def main():
    """Generate retention briefs for the 15 priority subscribers."""

    print("=" * 55)
    print("TATA PLAY RETENTION COPILOT")
    print("=" * 55)

    # Load the input files.
    subscribers = pd.read_csv(subscribers_path)

    recharges = pd.read_csv(recharges_path)

    priority = pd.read_csv(priority_path)

    segments = pd.read_csv(segments_path)

    # Build the same model features used in Part B.
    model_features = build_model_features(
        subscribers,
        recharges
    )

    # Find the required columns.
    probability_column = find_column(
        priority,
        [
            "churn_probability",
            "predicted_churn_probability",
            "churn_prob",
            "probability"
        ]
    )

    priority_id_column = find_column(
        priority,
        ["subscriber_id"]
    )

    segment_id_column = find_column(
        segments,
        ["subscriber_id"]
    )

    segment_name_column = find_column(
        segments,
        ["segment", "segment_name", "cluster_name"]
    )

    # Load the saved churn model.
    churn_model = load_churn_model()

    feature_columns = [
        column
        for column in model_features.columns
        if column != "subscriber_id"
    ]

    # Connect to SQLite.
    connection = sqlite3.connect(database_path)

    # Build the policy retriever once.
    vector_database = build_policy_retriever()

    valid_policy_files = {
        path.name for path in policies_folder.glob("*.txt")
    }

    # Reset the mock once before this independent run.
    # Do not reset it between subscribers.
    mock_llm.reset()

    retention_briefs = []

    print("\nPROCESSING PRIORITY SUBSCRIBERS")
    print("-" * 55)

    try:

        for _, priority_row in priority.iterrows():

            subscriber_id = str(
                priority_row[priority_id_column]
            )

            # Get the probability already saved in Part C.
            file_probability = float(
                priority_row[probability_column]
            )

            if file_probability > 1:
                file_probability = file_probability / 100

            # Find this subscriber's complete feature row.
            subscriber_features = model_features[
                model_features["subscriber_id"] == subscriber_id
            ].copy()

            if subscriber_features.empty:
                raise ValueError(
                    f"No features found for {subscriber_id}."
                )

            # Convert missing values into NaN.
            subscriber_features = subscriber_features.replace(
                {None: np.nan}
            )

            # Read tenure and failed recharges from SQLite.
            tenure, failed_recharges = get_subscriber_database_details(
                connection,
                subscriber_id
            )

            # Find the subscriber's segment.
            segment_record = segments[
                segments[segment_id_column] == subscriber_id
            ]

            if segment_record.empty:
                raise ValueError(
                    f"No segment found for {subscriber_id}."
                )

            segment = str(
                segment_record.iloc[0][segment_name_column]
            )

            # Use database values in the feature row.
            subscriber_features.loc[
                subscriber_features.index[0],
                "tenure_months"
            ] = tenure

            subscriber_features.loc[
                subscriber_features.index[0],
                "n_failed_6m"
            ] = failed_recharges

            # Cast the two requested values to integers.
            subscriber_features["tenure_months"] = (
                subscriber_features["tenure_months"].astype(int)
            )

            subscriber_features["n_failed_6m"] = (
                subscriber_features["n_failed_6m"].astype(int)
            )

            # Re-score the subscriber with the saved model.
            model_probability = float(
                churn_model.predict_proba(
                    subscriber_features[feature_columns]
                )[0][1]
            )

            # The saved Part C probability must agree with Part B.
            assert round(file_probability, 4) == round(
                model_probability, 4
            ), (
                f"Probability mismatch for {subscriber_id}: "
                f"file={file_probability:.4f}, "
                f"model={model_probability:.4f}"
            )

            # Assign the risk band.
            risk_band = get_risk_band(model_probability)

            # Retrieve the top three policy chunks.
            policy_context = retrieve_policy_context(
                vector_database,
                segment,
                risk_band,
                tenure,
                failed_recharges
            )

            # Build the LLM prompt.
            messages = build_retention_prompt(
                subscriber_id,
                risk_band,
                tenure,
                failed_recharges,
                segment,
                policy_context
            )

            # Generate and validate the retention brief.
            brief = generate_retention_brief(
                messages,
                subscriber_id,
                risk_band,
                valid_policy_files
            )

            retention_briefs.append(brief.model_dump())

            print(
                f"{subscriber_id} | "
                f"Probability: {model_probability:.4f} | "
                f"Risk: {risk_band} | "
                f"Segment: {segment}"
            )

    finally:
        connection.close()

    # Save all validated briefs as JSON Lines.
    with open(output_path, "w", encoding="utf-8") as output_file:

        for brief in retention_briefs:

            output_file.write(
                json.dumps(brief) + "\n"
            )

    # Display the final results.
    print("\n" + "=" * 55)
    print("RETENTION COPILOT RESULTS")
    print("=" * 55)

    print("Total priority subscribers:", len(priority))

    print("Valid retention briefs:", len(retention_briefs))

    risk_counts = pd.Series(
        [brief["risk_band"] for brief in retention_briefs]
    ).value_counts()

    print("\nRISK BAND COUNTS")
    print(risk_counts.to_string())

    offer_counts = pd.Series(
        [brief["recommended_action"] for brief in retention_briefs]
    ).value_counts()

    print("\nRECOMMENDED ACTIONS")

    for action, count in offer_counts.items():
        print(f"{action}: {count}")

    print("\nOutput saved to:", output_path)

    print("\nRETENTION COPILOT COMPLETED SUCCESSFULLY")


# --------------------------------------------------
# RUN THE PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()