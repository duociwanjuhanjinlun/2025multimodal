from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image


class TextEmbedder:
    def __init__(self, model_name='all-MiniLM-L6-v2', device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SentenceTransformer(model_name, device=self.device)

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        embs = self.model.encode(texts, show_progress_bar=False)
        return embs


class CLIPEmbedder:
    """Use CLIP (openai/clip-vit-base-patch32) for joint text/image embeddings."""
    def __init__(self, model_name='openai/clip-vit-base-patch32', device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(self.device)
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def embed_text(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        inputs = self.proc(text=texts, return_tensors='pt', padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.get_text_features(**inputs)
        return out.cpu().numpy()

    def embed_image(self, image_path_or_pil):
        if isinstance(image_path_or_pil, str):
            img = Image.open(image_path_or_pil).convert('RGB')
        else:
            img = image_path_or_pil
        inputs = self.proc(images=img, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self.model.get_image_features(**inputs)
        return out.cpu().numpy()
