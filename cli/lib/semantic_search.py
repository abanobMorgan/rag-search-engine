

from sentence_transformers import SentenceTransformer

MODEL = "all-MiniLM-L6-v2"


class SemanticSearch():
    def __init__(self, model_name=MODEL):
        self.model = SentenceTransformer(model_name)

    def generate_embedding(self, text):
        if not isinstance(text, str) or len(text.strip()) == 0:
            raise ValueError("Input text must be a string.")
        embedding = self.model.encode([text])
        return embedding[0]
    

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