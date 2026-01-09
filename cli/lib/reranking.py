import os, json
from typing import Optional
from time import sleep 
from dotenv import load_dotenv
from google import genai
from sentence_transformers import CrossEncoder

load_dotenv()
api_key = os.getenv("gemini_api_key")
client = genai.Client(api_key=api_key)
model =os.getenv("GEMINI_MODEL")

INDEVIDUAL_RERANK_PROMPT = """Rate how well this movie matches the search query.

Query: "{query}"
Movie: {title} - {document}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Give me ONLY the number in your response, no other text or explanation.

Score:"""
BATCH_RERANKING_PROMPT = """Rank these movies by relevance to the search query.

Query: "{query}"

Movies:
{doc_list_str}

Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

[75, 12, 34, 2, 1]
"""

def individual_reranking( query: str, documents: list[dict], limit: int = 5
) -> list[dict]:
    scored_docs = []

    for doc in documents:
        prompt = INDEVIDUAL_RERANK_PROMPT.format(query=query, title=doc.get("title", ""), document = doc.get("document", ""))

        response = client.models.generate_content(model=model, contents=prompt)
        score_text = (response.text or "").strip()
        score = int(score_text)
        scored_docs.append({**doc, "individual_score": score})
        sleep(3)
    print(f"Completed reranking {len(scored_docs)} documents.")
    scored_docs.sort(key=lambda x: x["individual_score"], reverse=True)
    return scored_docs[:limit]

def batch_reranking(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    prompt = BATCH_RERANKING_PROMPT.format(
        query=query,
        doc_list_str="\n".join(
            [f"{doc['id']}: {doc['title']} - {doc['document']}" for doc in documents]
        ),
    )

    response = client.models.generate_content(model=model, contents=prompt)
    try:
        ids = json.loads(response.text.strip())
        id_to_doc = {doc["id"]: doc for doc in documents}
        scored_docs = [id_to_doc[doc_id] for doc_id in ids if doc_id in id_to_doc]
        print(scored_docs)
    except (json.JSONDecodeError, KeyError):
        scored_docs = documents[:limit]
    return scored_docs[:limit]

def cross_encoder_reranking(query: str, documents: list[dict], limit: int = 5) -> list[dict]:
    pairs= []
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
    for doc in documents:
        pairs.append([query, f"{doc.get('title', '')} - {doc.get('document', '')}"])
    scores = cross_encoder.predict(pairs)

    scored_docs = []
    for i, doc in enumerate(documents):
        scored_docs.append({**doc, "cross_encoder_score": scores[i]})
    scored_docs.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
    return scored_docs[:limit]

def rerank_query(
    query: str, documents: list[dict], method: str = "batch", limit: int = 5
) -> list[dict]:
    match method:
        case "individual":
            return individual_reranking(query, documents, limit)
        case "batch":
            return batch_reranking(query, documents, limit)
        case "cross_encoder":
            return cross_encoder_reranking(query, documents, limit)
        case _:
            return documents[:limit]