import os
import json
import uuid
import numpy as np
from pathlib import Path


class SimpleIndexer:
    def __init__(self, data_dir='local_index'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.papers_file = self.data_dir / 'papers.json'
        self.images_file = self.data_dir / 'images.json'
        self.papers = self._load(self.papers_file)
        self.images = self._load(self.images_file)

    def _load(self, path):
        if path.exists():
            try:
                return json.loads(path.read_text(encoding='utf-8'))
            except Exception:
                return []
        return []

    def _save(self, path, data):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')

    def add_paper(self, doc_text, embedding, metadata=None):
        eid = str(uuid.uuid4())
        emb = self._ensure_vector(embedding)
        entry = {'id': eid, 'embedding': emb, 'document': doc_text, 'metadata': metadata or {}}
        self.papers.append(entry)
        self._save(self.papers_file, self.papers)
        return eid

    def add_image(self, image_path, embedding, metadata=None):
        eid = str(uuid.uuid4())
        emb = self._ensure_vector(embedding)
        entry = {'id': eid, 'embedding': emb, 'document': image_path, 'metadata': metadata or {}}
        self.images.append(entry)
        self._save(self.images_file, self.images)
        return eid

    def _ensure_vector(self, embedding):
        if hasattr(embedding, 'tolist'):
            emb = embedding.tolist()
        else:
            emb = embedding
        # unwrap if nested like [[...]]
        if isinstance(emb, list) and len(emb) == 1 and isinstance(emb[0], list):
            return emb[0]
        if isinstance(emb, list) and len(emb) > 0 and not isinstance(emb[0], list):
            return emb
        return emb

    def _search(self, qvec, entries, n=5):
        if len(entries) == 0:
            return {'documents': [], 'metadatas': []}
        mat = np.array([e['embedding'] for e in entries], dtype=float)
        q = np.array(qvec, dtype=float)
        # cosine similarity
        dot = mat @ q
        mats = np.linalg.norm(mat, axis=1)
        qn = np.linalg.norm(q)
        sims = dot / (mats * qn + 1e-10)
        idxs = np.argsort(-sims)[:n]
        docs = [entries[i]['document'] for i in idxs]
        metas = [entries[i].get('metadata', {}) for i in idxs]
        return {'documents': docs, 'metadatas': metas}

    def search_paper(self, query_embedding, n=5):
        q = self._ensure_vector(query_embedding)
        return self._search(q, self.papers, n=n)

    def search_image(self, query_embedding, n=6):
        q = self._ensure_vector(query_embedding)
        return self._search(q, self.images, n=n)
