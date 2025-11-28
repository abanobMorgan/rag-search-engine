

from sentence_transformers import SentenceTransformer

MODEL = "all-MiniLM-L6-v2"


class SemanticSearch():
    def __init__(self, model_name=MODEL):
        self.model = SentenceTransformer(model_name)


def verify_model(): 
    search_instance = SemanticSearch()

    print(f"Model loaded: {search_instance.model}")
    print(f"Max sequence length: {search_instance.model.max_seq_length}")

