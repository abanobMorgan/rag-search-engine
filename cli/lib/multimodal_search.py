import torch
from PIL import Image
from sentence_transformers import SentenceTransformer



class MultimodalSearch:
    def __init__(self, model_name: str = "sentence-transformers/clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)

    def embed_image(self, image_path: str):
        image = Image.open(image_path)
        embedding = self.model.encode([image])[0]
        return embedding

    
def verify_image_embedding(image_path: str):
    """
    Load a CLIP model, generate an image embedding,
    and print its dimensionality.
    """
    search = MultimodalSearch()
    embedding = search.embed_image(image_path)
    print(f"Embedding shape: {embedding.shape[0]} dimensions")