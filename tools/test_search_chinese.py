import sys
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.simple_index import SimpleIndexer
from src.embeddings import TextEmbedder

def main():
    s = SimpleIndexer()
    print('paper count:', len(s.papers))
    te = TextEmbedder()
    q = 'Transformer 的核心架构是什么？'
    emb = te.embed(q)
    vec = emb.tolist()[0] if hasattr(emb, 'tolist') else emb
    res = s.search_paper(vec)
    print('search result keys:', res.keys())
    print('documents:', res.get('documents'))

if __name__ == '__main__':
    main()
