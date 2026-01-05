from PIL import Image
import os
from .embeddings import CLIPEmbedder


class ImageIndexer:
    def __init__(self, clip_model=None):
        self.clip = clip_model or CLIPEmbedder()

    def index_image(self, image_path):
        emb = self.clip.embed_image(image_path)
        return emb[0]

    def embed_query(self, text_query):
        emb = self.clip.embed_text(text_query)
        return emb[0]
