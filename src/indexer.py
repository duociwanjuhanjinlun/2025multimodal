import os
import uuid
import chromadb
from chromadb.config import Settings


class Indexer:
    def __init__(self, persist_dir='chroma_db'):
        os.makedirs(persist_dir, exist_ok=True)
        # Try legacy-style Settings client first; if Chroma raises a deprecation
        # ValueError, fall back to the newer client constructor and attempt to
        # create/get collections in a flexible way.
        # Try new-style keyword argument for settings first (less likely to trigger
        # the deprecated-settings path). If that fails, fall back to a default
        # client and attempt to create/get collections in a version-tolerant way.
        try:
            self.client = chromadb.Client(settings=Settings(chroma_db_impl='duckdb+parquet', persist_directory=persist_dir))
            self.papers = self.client.get_or_create_collection(name='papers')
            self.images = self.client.get_or_create_collection(name='images')
        except Exception:
            # Avoid printing long migration text from chromadb; provide concise guidance.
            print('注意：检测到 Chroma 配置不兼容，已使用默认客户端回退（若需保留旧数据，请运行 chroma-migrate）。')
            self.client = chromadb.Client()
            # Try different collection APIs to be compatible across versions.
            if hasattr(self.client, 'get_or_create_collection'):
                self.papers = self.client.get_or_create_collection(name='papers')
                self.images = self.client.get_or_create_collection(name='images')
            else:
                # Newer API: create_collection / get_collection
                try:
                    if hasattr(self.client, 'create_collection'):
                        try:
                            self.papers = self.client.create_collection(name='papers')
                        except Exception:
                            self.papers = self.client.get_collection(name='papers')
                        try:
                            self.images = self.client.create_collection(name='images')
                        except Exception:
                            self.images = self.client.get_collection(name='images')
                    else:
                        raise RuntimeError('Unrecognized Chroma client API; please upgrade chromadb or follow migration docs.')
                except Exception as ee:
                    raise RuntimeError('Failed to initialize Chroma collections: ' + str(ee))

    def add_paper(self, doc_text, embedding, metadata=None):
        _id = str(uuid.uuid4())
        emb = self._normalize_embedding(embedding)
        self.papers.add(ids=[_id], embeddings=emb, documents=[doc_text], metadatas=[metadata or {}])
        # persist may not exist on all client versions; ignore if not present.
        try:
            self.client.persist()
        except Exception:
            pass
        return _id

    def search_paper(self, query_embedding, n=5):
        qe = self._normalize_query_embedding(query_embedding)
        res = self.papers.query(query_embeddings=qe, n_results=n)
        return res

    def add_image(self, image_path, embedding, metadata=None):
        _id = str(uuid.uuid4())
        emb = self._normalize_embedding(embedding)
        self.images.add(ids=[_id], embeddings=emb, documents=[image_path], metadatas=[metadata or {}])
        try:
            self.client.persist()
        except Exception:
            pass
        return _id

    def _normalize_embedding(self, embedding):
        """Normalize embedding into a form accepted by chromadb:
        - If embedding is a numpy array or list of lists with shape (1, dim),
          return a single list [dim floats] by unwrapping one level.
        - If embedding is already a list of lists (multiple vectors), return as-is.
        - If embedding is a 1D list/array, return as single-item list of floats.
        """
        # convert numpy arrays to lists if possible
        try:
            if hasattr(embedding, 'tolist'):
                emb_list = embedding.tolist()
            else:
                emb_list = embedding
        except Exception:
            emb_list = embedding

        # If it's a nested list like [[...]] (single vector wrapped), unwrap one level
        if isinstance(emb_list, list) and len(emb_list) == 1 and isinstance(emb_list[0], list):
            return emb_list  # chroma expects a list of vectors for embeddings param

        # If it's a 1D list (floats), wrap into list-of-vectors
        if isinstance(emb_list, list) and len(emb_list) > 0 and not isinstance(emb_list[0], list):
            return [emb_list]

        # If already list of lists, return as-is
        return emb_list

    def search_image(self, query_embedding, n=6):
        qe = self._normalize_query_embedding(query_embedding)
        res = self.images.query(query_embeddings=qe, n_results=n)
        return res

    def _normalize_query_embedding(self, query_embedding):
        # Convert numpy arrays to lists
        try:
            if hasattr(query_embedding, 'tolist'):
                q = query_embedding.tolist()
            else:
                q = query_embedding
        except Exception:
            q = query_embedding

        # q could be a single vector (list of floats) or [[...]] or [[[...]]]
        # Chroma expects a list of vectors: [[...], [...]]
        # If q is nested one or two extra levels, unwrap to obtain list-of-vectors.
        # If q is a 1D list, wrap into [q].
        # If q is already list-of-vectors, return as-is.
        if isinstance(q, list) and len(q) > 0:
            # If first element is not a list (1D vector), wrap
            if not isinstance(q[0], list):
                return [q]
            # If q is [[...]] (single vector), return as-is
            if isinstance(q[0], list) and not isinstance(q[0][0], list):
                return q
            # If q is [[[...]]], unwrap one level
            if isinstance(q[0], list) and isinstance(q[0][0], list):
                return q[0]

        # Fallback: wrap into list
        return [q]
