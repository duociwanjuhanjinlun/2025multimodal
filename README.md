# 本地 AI 智能文献与图像管理助手

快速启动：

```powershell
pip install -r requirements.txt
```

- 支持命令：

```powershell
python main.py add_paper <pdf_path> --topics "CV,NLP"
python main.py search_paper "Transformer 核心架构"
python main.py add_image <image_path> --tags "sunset,beach"
python main.py search_image "海边的日落"
python main.py organize_folder <folder_path> --topics "CV,NLP,RL"
```

实现要点：

- 文本嵌入：使用 `sentence-transformers`（轻量模型）。
- 图像与文本共同向量：使用 `transformers` 中的 CLIP (`openai/clip-vit-base-patch32`) 以实现以文搜图。
- 向量数据库：`chromadb`（持久化到 `./chroma_db`）。

文件：

- `main.py`：统一入口。
- `src/embeddings.py`：封装文本与 CLIP 嵌入。
- `src/indexer.py`：封装 Chroma 增删查。
- `src/image_search.py`：图像索引/搜索辅助。
