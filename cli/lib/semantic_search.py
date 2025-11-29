

import os
from sentence_transformers import SentenceTransformer
import numpy as np
from .search_utils import (
    CACHE_DIR, 
    load_movies,
)

MODEL = "all-MiniLM-L6-v2"


class SemanticSearch():
    def __init__(self, model_name=MODEL):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}
        self.movie_embeddings = os.path.join(CACHE_DIR, "movie_embeddings.npy")


    def generate_embedding(self, text):
        if not isinstance(text, str) or len(text.strip()) == 0:
            raise ValueError("Input text must be a string.")
        embedding = self.model.encode([text])
        return embedding[0]
    def build_embeddings(self, documents): 
        self.documents = documents
        movie_strings = []
        for doc in documents:
            self.document_map[doc["id"]] = doc
            movie_strings.append(f"{doc['title']}: {doc['description']}")
        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)
        np.save(self.movie_embeddings, self.embeddings)
        return self.embeddings
    def load_or_create_embeddings(self, documents): 
        self.documents = documents
        self.document_map = {i: doc for i, doc in enumerate(documents)}
        if os.path.exists(self.movie_embeddings):
            self.embeddings = np.load(self.movie_embeddings)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        
        return self.build_embeddings(documents)
def embed_query_text(query):
    search_instance = SemanticSearch()
    query_embedding = search_instance.generate_embedding(query)
    
    print(f"Query: {query}")
    print(f"First 5 dimensions: {query_embedding[:5]}")
    print(f"Shape: {query_embedding.shape}")


def verify_model(): 
    search_instance = SemanticSearch()

    print(f"Model loaded: {search_instance.model}")
    print(f"Max sequence length: {search_instance.model.max_seq_length}")

def embed_text(text):
    search_instance = SemanticSearch()
    embedding = search_instance.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings(): 
    documents = load_movies()
    search_instance = SemanticSearch()
    embeddings = search_instance.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")