import os
from typing import Optional
from .keyword_search import InvertedIndex
from .semantic_search import (
    ChunkedSemanticSearch,
    DEFAULT_SEARCH_LIMIT,
    RRF_K,

)
from .query_enhancement import enhance_query
from .reranking import rerank_query 


from .search_utils import (
    DEFAULT_ALPHA, SEARCH_MULTIPLIER,
    format_search_result,
    load_movies,
)


class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        combined = combine_search_results(bm25_results, semantic_results, alpha)
        return combined[:limit]
    
    def rrf_search(self, query, k, limit=10):
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)
        combined = combine_with_rrf(bm25_results, semantic_results, k)
        return combined[:limit]

def combine_with_rrf(bm25_results, semantic_results, k: int = RRF_K) -> list[dict]:
    """
    Combine BM25 and semantic search results using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    bm25_results : list[dict]
        Ranked BM25 results (best first), each with at least 'doc_id'
    semantic_results : list[dict]
        Ranked semantic results (best first), each with at least 'doc_id'
    k : int
        RRF constant

    Returns
    -------
    list[dict]
        Documents sorted by combined RRF score (descending)
    """
    def rrf_score(rank, k=k):
        return 1 / (k + rank)
    def normalize_rank(results: list[dict], docs: dict) -> list[dict]:
        for rank, result in enumerate(results, start=1):
            doc_id = result["id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "title": result["title"],
                    "document": result["document"],
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "semantic_rank": None,
                }
            if docs[doc_id]["bm25_rank"] is None:
                docs[doc_id]["bm25_rank"] = rank
                docs[doc_id]["rrf_score"] += rrf_score(rank, k)
    
    docs = {}  # doc_id -> document info + ranks + rrf_score
    # -------------------------
    # Process BM25 results
    # -------------------------
    normalize_rank(bm25_results, docs)
    # -------------------------
    # Process semantic results
    # -------------------------
    normalize_rank(semantic_results, docs)
    # -------------------------
    # Sort by RRF score (descending)
    # -------------------------
    fused_results = sorted(
        docs.values(),
        key=lambda x: x["rrf_score"],
        reverse=True,
    )

    return fused_results

def combine_search_results(bm25_results: list[dict], semantic_results: list[dict], alpha: float = DEFAULT_ALPHA) -> list[dict]:
    
    bm25_normalized = normalize_search_results(bm25_results)
    semantic_normalized = normalize_search_results(semantic_results)

    combined_scores = {}
    for result in bm25_normalized:
        doc_id = result["id"]
        if doc_id not in combined_scores:
            combined_scores[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["bm25_score"]:
            combined_scores[doc_id]["bm25_score"] = result["normalized_score"]
    for result in semantic_normalized: 
        doc_id = result["id"]
        if doc_id not in combined_scores: 
            combined_scores[doc_id] = {
                "title": result["title"], 
                "document": result["document"], 
                "bm25_score": 0.0,
                "semantic_score": 0.0,
            }
        if result["normalized_score"] > combined_scores[doc_id]["semantic_score"]:
            combined_scores[doc_id]["semantic_score"] = result["normalized_score"]
    hybrid_results = []
    for doc_id, data in combined_scores.items(): 
        score_value = hybrid_score(data["bm25_score"], data["semantic_score"], alpha)
        result = format_search_result(
            doc_id=doc_id,
            title=data["title"],
            document=data["document"],
            score=score_value,
            bm25_score=data["bm25_score"],
            semantic_score=data["semantic_score"],
        )
        hybrid_results.append(result)

    return sorted(hybrid_results, key=lambda x: x["score"], reverse=True)




def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        return [1.0] * len(scores)

    normalized_scores = []
    for s in scores:
        normalized_scores.append((s - min_score) / (max_score - min_score))

    return normalized_scores

def normalize_search_results(results: list[dict]) -> list[dict]:
    scores: list[float] = []
    for result in results:
        scores.append(result["score"])

    normalized: list[float] = normalize_scores(scores)
    for i, result in enumerate(results):
        result["normalized_score"] = normalized[i]

    return results



def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_search_command(query: str, k: int = RRF_K, rerank_method: Optional[str] = None, limit: int = DEFAULT_SEARCH_LIMIT, enhance: str = None) -> dict:
    movies = load_movies()
    searcher = HybridSearch(movies)
    original_query = query
    
    if enhance:
        enhanced_query = enhance_query(query, method=enhance)
        print(f"Enhanced query ({enhance}): '{query}' -> '{enhanced_query}'\n")
        query = enhanced_query
    
    search_limit = limit * SEARCH_MULTIPLIER if rerank_method else limit
    results = searcher.rrf_search(query, k, search_limit)

    reranked = False
    if rerank_method:
        results = rerank_query(query, results, method=rerank_method, limit=limit)
        reranked = True

    return {
        "original_query": original_query,
        "enhanced_query": enhanced_query if enhance else None,
        "enhance_method": enhance,
        "query": query,
        "k": k,
        "rerank_method": rerank_method,
        "reranked": reranked,
        "results": results,
    }
def weighted_search_command(query: str, alpha: float = DEFAULT_ALPHA, limit: int = DEFAULT_SEARCH_LIMIT) -> dict:
    movies = load_movies()
    searcher = HybridSearch(movies)
    original_query = query

    search_limit = limit
    results = searcher.weighted_search(query, alpha, search_limit)

    return {
        "original_query": original_query,
        "query": query,
        "alpha": alpha,
        "results": results,
    }