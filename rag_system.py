
import pandas as pd
import mock_llm

from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer

from langchain_core.documents import Document
from langchain_chroma import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from llm_client import call_llm




project_folder = Path(__file__).parent
policy_folder = project_folder / "data" / "policies"
raw_folder = project_folder / "data" / "raw"
output_folder = project_folder / "outputs"

output_folder.mkdir(exist_ok=True)

evaluation_file = raw_folder / "policy_eval.csv"




policy_documents = {}

for file_path in sorted(policy_folder.glob("*.txt")):

    with open(file_path, "r", encoding="utf-8") as file:
        policy_documents[file_path.name] = file.read().strip()

print("POLICY DOCUMENTS LOADED")
print("Number of documents:", len(policy_documents))

for file_name in policy_documents:
    print("-", file_name)




def chunk_text(text, size=400, overlap=60):
    """
    Split text into overlapping character chunks.

    With size 400 and overlap 60, each new chunk
    starts 340 characters after the previous one.
    """

    chunks = []
    start = 0

    while start + overlap < len(text):

        chunk = text[start:start + size]

        if chunk.strip():
            chunks.append(chunk)

        start += size - overlap

    return chunks


def create_documents(policy_documents, size=400, overlap=60):
    """
    Create LangChain documents with source and chunk metadata.
    """

    documents = []

    for source, text in policy_documents.items():

        chunks = chunk_text(
            text,
            size=size,
            overlap=overlap
        )

        for chunk_number, chunk in enumerate(chunks):

            document = Document(
                page_content=chunk,
                metadata={
                    "source": source,
                    "chunk": chunk_number
                }
            )

            documents.append(document)

    return documents


documents = create_documents(
    policy_documents,
    size=400,
    overlap=60
)

print("\nCHUNKING RESULTS")

chunk_counts = Counter(
    document.metadata["source"]
    for document in documents
)

for source, count in sorted(chunk_counts.items()):
    print(f"{source}: {count} chunks")

print("Total chunks:", len(documents))



print("\nLOADING MINI LM EMBEDDING MODEL...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("EMBEDDING MODEL LOADED SUCCESSFULLY")


def create_vector_store(documents, collection_name):
    """
    Create an in-memory Chroma collection using cosine distance.
    """

    document_ids = [
        f"{document.metadata['source']}_{document.metadata['chunk']}"
        for document in documents
    ]

    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        ids=document_ids,
        collection_name=collection_name,
        collection_metadata={
            "hnsw:space": "cosine"
        }
    )

    return vector_store


vector_store = create_vector_store(
    documents,
    "tataplay_policy_400"
)

print("\nCHROMA DATABASE CREATED")
print("Stored chunks:", vector_store._collection.count())




def retrieve(query, k=3, store=None):
    """
    Retrieve the top k relevant policy chunks.

    Chroma returns cosine distance.
    Similarity is calculated as 1 minus distance.
    """

    if store is None:
        store = vector_store

    results = store.similarity_search_with_score(
        query,
        k=k
    )

    retrieved_documents = []

    for document, distance in results:

        similarity = 1 - distance

        retrieved_documents.append({
            "text": document.page_content,
            "source": document.metadata["source"],
            "chunk": document.metadata["chunk"],
            "distance": float(distance),
            "similarity": float(similarity)
        })

    return retrieved_documents


FALLBACK_ANSWER = "I don't have enough information to answer that."

GROUNDED_SYSTEM_PROMPT = """
POLICY ASSISTANT

You are a Tata Play customer support policy assistant.

Answer the question using only the information provided
in the context.

Do not invent policy details.

If the answer is not available in the context, respond
exactly with:

I don't have enough information to answer that.
"""

UNGROUNDED_SYSTEM_PROMPT = """
POLICY ASSISTANT

You are a helpful assistant.
Answer the customer's question confidently.
"""


def build_context(retrieved_documents):
    """
    Format retrieved chunks with their source file names.
    """

    context = ""

    for document in retrieved_documents:

        context += (
            f"\n[{document['source']}]\n"
            f"{document['text']}\n"
        )

    return context


def answer(
    question,
    store=None,
    threshold=0.32,
    k=3
):
    """
    Answer a question only when retrieval similarity
    reaches the selected threshold.

    Below the threshold, return the fallback without
    making an LLM call.
    """

    retrieved_documents = retrieve(
        question,
        k=k,
        store=store
    )

    if not retrieved_documents:
        return FALLBACK_ANSWER

    best_similarity = retrieved_documents[0]["similarity"]

    if best_similarity < threshold:
        return FALLBACK_ANSWER

    context = build_context(retrieved_documents)

    user_message = (
        f"CONTEXT:\n{context}\n"
        f"QUESTION:\n{question}"
    )

    messages = [
        {
            "role": "system",
            "content": GROUNDED_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    return call_llm(messages)


def answer_without_grounding(question, retrieved_documents):
    """
    Demonstrate an ungrounded prompt that does not
    restrict the model to policy context.
    """

    context = build_context(retrieved_documents)

    user_message = (
        f"CONTEXT:\n{context}\n"
        f"QUESTION:\n{question}"
    )

    messages = [
        {
            "role": "system",
            "content": UNGROUNDED_SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    return call_llm(messages)



def keyword_search(question):
    """
    Find the most relevant policy using TF-IDF keyword matching.
    """

    file_names = list(policy_documents.keys())
    policy_texts = [
        policy_documents[file_name]
        for file_name in file_names
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    policy_vectors = vectorizer.fit_transform(policy_texts)
    question_vector = vectorizer.transform([question])

    scores = (policy_vectors @ question_vector.T).toarray().flatten()

    best_position = scores.argmax()

    return file_names[best_position]


evaluation_data = pd.read_csv(evaluation_file)

print("\nEVALUATION DATA")
print("Total questions:", len(evaluation_data))

answerable_questions = evaluation_data[
    evaluation_data["expected_file"].notna()
    & (evaluation_data["expected_file"] != "")
]

unanswerable_questions = evaluation_data[
    evaluation_data["expected_file"].isna()
    | (evaluation_data["expected_file"] == "")
]

print("Answerable questions:", len(answerable_questions))
print("Unanswerable questions:", len(unanswerable_questions))



# Reset once before this independent RAG experiment.
mock_llm.reset()

evaluation_results = []

answerable_similarities = []
unanswerable_similarities = []

top_three_hits = 0
top_one_hits = 0
keyword_hits = 0

grounded_fact_hits = 0
fallback_count = 0
ungrounded_inventions = 0

print("\nSTARTING RAG EVALUATION")

for index, row in evaluation_data.iterrows():

    question = row["question"]
    expected_file = row["expected_file"]
    expected_fact = row["expected_fact"]

    is_answerable = (
        pd.notna(expected_file)
        and str(expected_file).strip() != ""
    )

    print(
        f"Question {index + 1}/{len(evaluation_data)}"
    )

    # Retrieve the top 3 chunks
    retrieved = retrieve(
        question,
        k=3
    )

    retrieved_sources = [
        item["source"]
        for item in retrieved
    ]

    top_one_source = (
        retrieved_sources[0]
        if retrieved_sources
        else ""
    )

    top_one_similarity = (
        retrieved[0]["similarity"]
        if retrieved
        else 0.0
    )

    # Check whether the correct file was retrieved
    top_one_hit = (
        is_answerable
        and top_one_source == expected_file
    )

    top_three_hit = (
        is_answerable
        and expected_file in retrieved_sources
    )

    if top_one_hit:
        top_one_hits += 1

    if top_three_hit:
        top_three_hits += 1

    # Keyword baseline
    keyword_source = keyword_search(question)

    keyword_hit = (
        is_answerable
        and keyword_source == expected_file
    )

    if keyword_hit:
        keyword_hits += 1

    # Generate a grounded answer
    grounded_answer = answer(
        question,
        threshold=0.32,
        k=3
    )

    grounded_contains_fact = (
        is_answerable
        and str(expected_fact).lower() in grounded_answer.lower()
    )

    if grounded_contains_fact:
        grounded_fact_hits += 1

    if grounded_answer == FALLBACK_ANSWER:
        fallback_count += 1

    # Generate an ungrounded answer for comparison
    ungrounded_answer = answer_without_grounding(
        question,
        retrieved
    )

    ungrounded_invented = (
        ungrounded_answer != FALLBACK_ANSWER
    )

    if not is_answerable and ungrounded_invented:
        ungrounded_inventions += 1

    # Record similarity separately for answerable and
    # unanswerable questions.
    if is_answerable:
        answerable_similarities.append(
            top_one_similarity
        )
    else:
        unanswerable_similarities.append(
            top_one_similarity
        )

    evaluation_results.append({
        "question": question,
        "expected_file": expected_file,
        "expected_fact": expected_fact,
        "top1_source": top_one_source,
        "top1_similarity": round(top_one_similarity, 4),
        "top3_sources": " | ".join(retrieved_sources),
        "top1_hit": top_one_hit,
        "top3_hit": top_three_hit,
        "keyword_top1_source": keyword_source,
        "keyword_top1_hit": keyword_hit,
        "grounded_answer": grounded_answer,
        "grounded_contains_fact": grounded_contains_fact,
        "ungrounded_answer": ungrounded_answer,
        "ungrounded_invented": ungrounded_invented
    })


print("\nRETRIEVAL EVALUATION RESULTS")

print(
    f"Top-3 correct file hits: "
    f"{top_three_hits}/{len(answerable_questions)}"
)

print(
    f"Top-1 correct file hits: "
    f"{top_one_hits}/{len(answerable_questions)}"
)

print(
    f"Keyword baseline top-1 hits: "
    f"{keyword_hits}/{len(answerable_questions)}"
)

print("\nANSWERABLE QUESTION SIMILARITIES")

print(
    "Minimum:",
    round(min(answerable_similarities), 4)
)

print(
    "Maximum:",
    round(max(answerable_similarities), 4)
)

print(
    "Mean:",
    round(
        sum(answerable_similarities)
        / len(answerable_similarities),
        4
    )
)

print("\nUNANSWERABLE QUESTION SIMILARITIES")

for similarity in unanswerable_similarities:
    print(round(similarity, 4))

print("\nGROUNDED ANSWER RESULTS")

print(
    "Answers containing expected fact:",
    grounded_fact_hits,
    "/",
    len(answerable_questions)
)

print(
    "Fallback responses:",
    fallback_count,
    "/",
    len(evaluation_data)
)

print("\nUNGROUNDED ANSWER RESULTS")

print(
    "Invented answers for unanswerable questions:",
    ungrounded_inventions,
    "/",
    len(unanswerable_questions)
)



print("\nSTARTING SMALLER CHUNK EXPERIMENT")

small_documents = create_documents(
    policy_documents,
    size=200,
    overlap=30
)

print("Smaller chunk count:", len(small_documents))

small_vector_store = create_vector_store(
    small_documents,
    "tataplay_policy_200"
)

small_fact_hits = 0
small_answer_fact_hits = 0

for index, row in answerable_questions.iterrows():

    question = row["question"]
    expected_fact = str(row["expected_fact"])

    # Retrieve the top 3 smaller chunks
    small_retrieved = retrieve(
        question,
        k=3,
        store=small_vector_store
    )

    # Check whether the expected fact exists in the
    # combined text of the top 3 retrieved chunks.
    small_context = " ".join(
        item["text"]
        for item in small_retrieved
    )

    fact_found = (
        expected_fact.lower() in small_context.lower()
    )

    if fact_found:
        small_fact_hits += 1

    # Generate a grounded answer using smaller chunks
    small_answer = answer(
        question,
        store=small_vector_store,
        threshold=0.32,
        k=3
    )

    answer_contains_fact = (
        expected_fact.lower() in small_answer.lower()
    )

    if answer_contains_fact:
        small_answer_fact_hits += 1


print("\nSMALLER CHUNK RESULTS")

print(
    "Facts found in top 3 chunks:",
    small_fact_hits,
    "/",
    len(answerable_questions)
)

print(
    "Grounded answers containing expected fact:",
    small_answer_fact_hits,
    "/",
    len(answerable_questions)
)




evaluation_dataframe = pd.DataFrame(
    evaluation_results
)

output_file = output_folder / "rag_eval.csv"

evaluation_dataframe.to_csv(
    output_file,
    index=False
)

print("\nRAG EVALUATION COMPLETED")
print("Total evaluation questions:", len(evaluation_dataframe))
print("Evaluation file saved to:", output_file)
