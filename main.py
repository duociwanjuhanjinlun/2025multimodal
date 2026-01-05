import argparse
import os
from src.embeddings import TextEmbedder, CLIPEmbedder
from src.indexer import Indexer
from src.simple_index import SimpleIndexer
from src.image_search import ImageIndexer
from pypdf import PdfReader


def extract_text_from_pdf(path):
    reader = PdfReader(path)
    texts = []
    for p in reader.pages:
        texts.append(p.extract_text() or '')
    return '\n'.join(texts)


def cmd_add_paper(args):
    text = extract_text_from_pdf(args.path)
    te = TextEmbedder()
    emb = te.embed(text)
    # Try Chroma-based indexer first; fall back to simple local indexer for persistence
    sidx = SimpleIndexer()
    try:
        idx = Indexer()
        idx.add_paper(text, emb.tolist() if hasattr(emb, 'tolist') else emb, metadata={'path': args.path, 'topics': args.topics})
        print('已索引论文（Chroma）：', args.path)
    except Exception:
        print('Chroma 索引失败，已改为仅本地索引')
    # Always also add to local index for reliable fallback and persistence
    sidx.add_paper(text, emb.tolist() if hasattr(emb, 'tolist') else emb, metadata={'path': args.path, 'topics': args.topics})
    print('已索引论文（本地）：', args.path)


def cmd_search_paper(args):
    te = TextEmbedder()
    qemb = te.embed(args.query)
    # Try Chroma first, then fallback to local index
    try:
        idx = Indexer()
        res = idx.search_paper(qemb.tolist()[0] if hasattr(qemb, 'tolist') else qemb, n=5)
        # If no results, try local
        if not res.get('documents'):
            raise RuntimeError('empty chroma result')
    except Exception:
        sidx = SimpleIndexer()
        res = sidx.search_paper(qemb.tolist()[0] if hasattr(qemb, 'tolist') else qemb, n=5)
    print('搜索到的文件：')
    docs = res.get('documents')
    # Chroma may return nested lists (one result per query); normalize to flat list
    if isinstance(docs, list) and len(docs) > 0 and isinstance(docs[0], list):
        docs = docs[0]
    if not docs:
        print('  （无匹配结果）')
        return
    for doc in docs:
        print('-', doc)


def cmd_add_image(args):
    clip = CLIPEmbedder()
    img_idx = ImageIndexer(clip)
    emb = img_idx.index_image(args.path)
    sidx = SimpleIndexer()
    try:
        idx = Indexer()
        idx.add_image(args.path, emb.tolist(), metadata={'path': args.path, 'tags': args.tags})
        print('已索引图片（Chroma）：', args.path)
    except Exception:
        print('Chroma 索引失败，已改为仅本地索引')
    sidx.add_image(args.path, emb.tolist(), metadata={'path': args.path, 'tags': args.tags})
    print('已索引图片（本地）：', args.path)


def cmd_search_image(args):
    clip = CLIPEmbedder()
    img_idx = ImageIndexer(clip)
    qemb = img_idx.embed_query(args.query)
    try:
        idx = Indexer()
        res = idx.search_image(qemb.tolist(), n=8)
        if not res.get('documents'):
            raise RuntimeError('empty chroma result')
    except Exception:
        sidx = SimpleIndexer()
        res = sidx.search_image(qemb.tolist(), n=8)
    print('检索到的图片：')
    documents = res.get('documents')
    metadatas = res.get('metadatas')
    if isinstance(documents, list) and len(documents) > 0 and isinstance(documents[0], list):
        documents = documents[0]
    if isinstance(metadatas, list) and len(metadatas) > 0 and isinstance(metadatas[0], list):
        metadatas = metadatas[0]
    if not documents:
        print('  （无匹配结果）')
        return
    # Ensure metadatas aligns
    if not metadatas or len(metadatas) != len(documents):
        metadatas = [{}] * len(documents)
    for m, d in zip(metadatas, documents):
        print('-', d, m)


def cmd_organize_folder(args):
    # 扫描文件夹，尝试基于 topics 将 PDF 移动到子目录（朴素实现）
    topics = [t.strip() for t in args.topics.split(',')] if args.topics else []
    for root, _, files in os.walk(args.path):
        for f in files:
            if f.lower().endswith('.pdf'):
                full = os.path.join(root, f)
                # 简单按文件名匹配 topics
                moved = False
                for t in topics:
                    if t.lower() in f.lower():
                        dest_dir = os.path.join(args.path, t)
                        os.makedirs(dest_dir, exist_ok=True)
                        os.rename(full, os.path.join(dest_dir, f))
                        print('移动', f, '->', dest_dir)
                        moved = True
                        break
                if not moved:
                    print('未分类：', f)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd')

    p = sub.add_parser('add_paper')
    p.add_argument('path')
    p.add_argument('--topics', default='')

    p2 = sub.add_parser('search_paper')
    p2.add_argument('query')

    p3 = sub.add_parser('add_image')
    p3.add_argument('path')
    p3.add_argument('--tags', default='')

    p4 = sub.add_parser('search_image')
    p4.add_argument('query')

    p5 = sub.add_parser('organize_folder')
    p5.add_argument('path')
    p5.add_argument('--topics', default='')

    args = parser.parse_args()
    if args.cmd == 'add_paper':
        cmd_add_paper(args)
    elif args.cmd == 'search_paper':
        cmd_search_paper(args)
    elif args.cmd == 'add_image':
        cmd_add_image(args)
    elif args.cmd == 'search_image':
        cmd_search_image(args)
    elif args.cmd == 'organize_folder':
        cmd_organize_folder(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
