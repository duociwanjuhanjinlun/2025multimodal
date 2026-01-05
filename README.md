# 本地 AI 智能文献与图像管理助手

快速启动：

```powershell
git clone https://github.com/duociwanjuhanjinlun/2025multimodal.git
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

索引示例图片：

```python
python main.py add_image images/R-C.jpg --tags "sunset,beach"
```

索引示例文献：

```python
python main.py add_paper papers\transformer.pdf --topics "NLP"
```

建议直接使用以下命令快速初始化上述示例：

```python
python tools\demo_index_and_search.py
```

索引和搜索结果：

![2044c01c-e5af-4acb-a7e8-ad258373f2e7](file:///D:/LLMtoKG/%E6%8A%A5%E5%91%8A%E6%96%87%E6%A1%A3/images/2044c01c-e5af-4acb-a7e8-ad258373f2e7.png)

本地索引将储存在：

![47db330c-1450-45a0-a2f9-0234afca8ad2](file:///D:/LLMtoKG/%E6%8A%A5%E5%91%8A%E6%96%87%E6%A1%A3/images/47db330c-1450-45a0-a2f9-0234afca8ad2.png)

可以查阅paper_id对应的嵌入结果：

![47877aee-68a0-4384-a0ac-299580a68b25](file:///D:/LLMtoKG/%E6%8A%A5%E5%91%8A%E6%96%87%E6%A1%A3/images/47877aee-68a0-4384-a0ac-299580a68b25.png)
