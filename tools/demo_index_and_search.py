import sys
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.embeddings import TextEmbedder, CLIPEmbedder
from src.simple_index import SimpleIndexer
from src.image_search import ImageIndexer
import os

def main():
    sidx = SimpleIndexer()

    # Index image
    img_path = 'images/R-C.jpg'
    clip = CLIPEmbedder()
    img_idx = ImageIndexer(clip)
    img_emb = img_idx.index_image(img_path)
    sidx.add_image(img_path, img_emb, metadata={'tags': 'sunset,beach'})
    print('本地索引图片完成:', img_path)

    # Index a paper if exists
    pdf_path = r'D:\LLMtoKG\多模态文章\2019NeurIPS-vilbert.pdf'
    if os.path.exists(pdf_path):
        te = TextEmbedder()
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        text = '\n'.join([p.extract_text() or '' for p in reader.pages])
        emb = te.embed(text)
        sidx.add_paper(pdf_path, emb, metadata={'topics': 'CV,NLP'})
        print('本地索引论文完成:', pdf_path)
    else:
        print('未找到示例 PDF，跳过论文索引')

    # Search image
    q = 'sunset'
    q_emb = img_idx.embed_query(q)
    res = sidx.search_image(q_emb)
    print('以文搜图结果:', res)

    # Search paper
    q2 = 'Transformer architecture'
    te = TextEmbedder()
    q2_emb = te.embed(q2)
    pres = sidx.search_paper(q2_emb)
    print('论文检索结果:', list(pres.get('documents', []) )[:3])

if __name__ == '__main__':
    main()
