from collections import defaultdict
import os
from .search_utils import (
    DEFAULT_SEARCH_LIMIT,CACHE_DIR, 
    load_movies,
    load_stopwords,
    
    
    )
import string   
from nltk.stem import PorterStemmer
import pickle

class InvertedIndex(): 
    def __init__(self):
        self.index = defaultdict(set)
        self.docmap: dict[int, dict] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")

    def build(self):
        movies = load_movies()
        for movie in movies: 
            doc_id = movie["id"]
            doc_description = f"{movie['title']} {movie['description']}"
            self.docmap[doc_id] = movie
            self.__add_document(doc_id, doc_description)    
    def save(self) -> None: 
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)

    def __add_document(self, doc_id:int, text:str) -> None: 
        tokens = tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)

    def get_documents(self, term: str) -> list:
        doc_ids = self.index.get(term, set())
        return sorted(list(doc_ids))

def build_command() -> None:
    index = InvertedIndex()
    index.build()
    index.save()
    docs = index.get_documents("merida")
    print(f"First document for token 'merida' = {docs[0]}")



def search_command(query: str, limit:int = DEFAULT_SEARCH_LIMIT) -> list[dict]:
    movies = load_movies()
    results = [] 
    for movie in movies: 
        query_tokens = tokenize_text(query)
        title_tokens = tokenize_text(movie["title"])
        if has_matching_token(query_tokens, title_tokens):
            results.append(movie)
            if len(results) >= limit: 
                break

    return results

def has_matching_token(query_tokens: list[str], title_tokens: list[str]) -> bool:
    for query_token in query_tokens:
        for title_token in title_tokens: 
            if query_token in title_token:
                return True
    return False

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split()
    valid_tokens = []
    for token in tokens:
        if token:
            valid_tokens.append(token)

    stop_words = load_stopwords()
    filtered_tokens = []
    for word in valid_tokens: 
        if word not in stop_words: 
            filtered_tokens.append(word)
    stemmer = PorterStemmer()
    stemmed_words = []
    for word in filtered_tokens:
        stemmed_words.append(stemmer.stem(word))


    return stemmed_words