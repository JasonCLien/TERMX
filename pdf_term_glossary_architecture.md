# PDF 论文术语表与本地检索系统设计

## 1. 项目目标

构建一个可本地运行的论文处理系统，完成以下任务：

1. 输入多篇 PDF 论文。
2. 提取全文文本信息。
3. 进行词频、关键词、短语和轻量语义统计。
4. 生成结构化术语表。
5. 提供一个本地可执行检索程序，支持输入中文词语，返回最接近的英文术语、上下文和来源论文。

系统应尽量离线运行，并复用本地已有能力：

- `PaddleOCR`
- `Qwen3 8B`
- 多语言 embedding 模型，优先 `bge-m3`

## 2. 总体架构

系统分为两部分：

1. **离线构建端**
   - 负责 PDF 解析、OCR、清洗、统计、术语生成、向量索引构建。
   - 产出术语库和检索索引。

2. **本地检索端**
   - 负责输入中文词语后，检索最接近的英文术语。
   - 打包为本地 `.exe` 可执行程序。

总体数据流如下：

```text
PDF论文
-> PDF文本提取 / OCR
-> 文本清洗与结构切分
-> 分词与统计分析
-> 术语候选抽取
-> 术语归并与补全
-> 术语表
-> embedding向量化
-> FAISS索引
-> 本地检索程序
```

## 3. 核心模块设计

### 3.1 PDF 提取模块

目标：从论文中提取尽可能完整、可分析的文本。

技术方案：

- 文本型 PDF：`PyMuPDF`
- 扫描型 PDF：`PaddleOCR`

处理策略：

1. 先判断 PDF 是否可直接提取文本。
2. 可提取则直接读取。
3. 不可提取则逐页渲染为图片并交给 `PaddleOCR`。

输出结构建议：

```json
{
  "paper_id": "paper_001",
  "page": 3,
  "section": "Introduction",
  "paragraph_id": "paper_001_p3_02",
  "text": "..."
}
```

说明：

- `PaddleOCR` 负责扫描页转文本，是 OCR 主模块。
- 不建议让大模型承担原始文本提取任务。

### 3.2 文本清洗与结构化模块

目标：去除噪声，保留适合统计分析的正文。

技术方案：

- 正则规则
- 标题模式识别
- 章节名识别

清洗内容：

- 页眉页脚
- 页码
- 参考文献区
- 图表标题
- 版权声明
- 换行断词

结构化内容：

- 标题
- 摘要
- 引言
- 方法
- 结果
- 结论

说明：

- 这一层应以规则为主。
- `Qwen3 8B` 可以辅助修复严重 OCR 错乱文本，但不应成为主清洗逻辑。

### 3.3 分词与统计分析模块

目标：形成术语候选集合和统计基础。

技术方案：

- 英文分词：`spaCy`
- 中文分词：`jieba`
- 统计分析：`scikit-learn`

核心统计项：

- 词频 `TF`
- 文档频率 `DF`
- `TF-IDF`
- `unigram / bigram / trigram`
- 共现统计

输出结果示例：

```json
{
  "term": "large language model",
  "tf": 32,
  "df": 5,
  "tfidf": 0.812
}
```

说明：

- 这一层应由传统 NLP 和统计方法完成。
- `PaddleOCR` 和 `Qwen3 8B` 都不适合作为主统计引擎。

### 3.4 术语抽取与归并模块

目标：生成高质量英文术语表。

候选来源：

- 高频词和高频短语
- `TF-IDF` 高值项
- 标题和摘要中的术语
- 命名实体

归并策略：

- 大小写统一
- 单复数合并
- 缩写与全称映射
- 同义短语合并

技术分工：

- 规则层负责基础归并。
- `Qwen3 8B` 负责补充判断，例如：
  - 缩写与全称是否等价
  - 两个近义术语是否应合并
  - 为术语生成简要中文解释

术语表字段建议：

```text
term_id
term_en
aliases_en
term_zh_optional
frequency
document_count
tfidf_score
topic_cluster
example_sentence
source_papers
notes
```

### 3.5 embedding 与向量索引模块

目标：支持“中文词 -> 最接近英文术语”的跨语言检索。

推荐模型：

- 首选：`bge-m3`
- 备选：`multilingual-e5-base`

选择原因：

- 需要处理中英文跨语言语义对齐。
- 需要支持短词、术语、短句的相似度检索。
- `bge-m3` 更适合后续扩展多语言术语检索。

索引方案：

- 向量库：`FAISS`

索引对象：

- `term_en`
- `aliases_en`
- `example_sentence`
- 必要时拼接上下文说明

向量化输入建议：

```text
term_en + aliases_en + short_context
```

说明：

- 中文查询词和英文术语都使用同一 embedding 模型编码。
- 这是跨语言检索的核心，不应只靠字符串匹配。

### 3.6 检索与重排模块

目标：输入中文词，返回最接近的英文术语。

处理流程：

1. 用户输入中文词。
2. 使用 embedding 模型编码中文查询。
3. 在 `FAISS` 中检索 top-k 英文术语。
4. 根据规则重排候选结果。
5. 可选调用 `Qwen3 8B` 做最终解释或轻量判别。

重排规则建议：

- 频次高的术语优先
- 完整术语优先于碎片词
- 标题/摘要中出现的术语优先
- 示例上下文更清晰的术语优先

输出结果建议：

```json
{
  "query_zh": "车路协同",
  "best_term_en": "vehicle-infrastructure cooperation",
  "score": 0.87,
  "aliases_en": ["V2I coordination"],
  "example_sentence": "...",
  "source_papers": ["paper_001", "paper_004"]
}
```

说明：

- `Qwen3 8B` 适合做结果解释。
- 不建议让 `Qwen3 8B` 直接承担主检索链路，否则速度会明显下降。

## 4. 本地可执行程序设计

建议拆分为两个程序：

### 4.1 `builder.exe`

用途：离线构建术语库和检索索引。

输入：

- PDF 文件夹

输出：

- `terms.csv`
- `terms.json`
- `faiss.index`
- `embeddings.npy`
- `meta.db`

职责：

- PDF 提取
- OCR
- 文本清洗
- 术语分析
- 术语表生成
- embedding 编码
- FAISS 索引构建

### 4.2 `query.exe`

用途：本地中文术语检索。

输入：

- 中文词或短语

输出：

- 最接近英文术语
- 相似度分数
- 英文别名
- 示例句
- 来源论文

可选功能：

- 显示中文解释
- 显示 top-k 结果
- 导出检索结果

## 5. 推荐目录结构

```text
project/
  app/
    builder/
    query/
    common/
  data/
    papers/
    extracted/
    cleaned/
    glossary/
    index/
    db/
  models/
    paddleocr/
    embedding/
    qwen3/
  outputs/
  requirements.txt
```

细化建议：

```text
data/
  papers/           原始PDF
  extracted/        原始抽取结果
  cleaned/          清洗后文本
  glossary/
    terms.csv
    terms.json
  index/
    faiss.index
    embeddings.npy
  db/
    meta.db
```

## 6. 数据库与文件设计

### 6.1 SQLite 数据库

建议使用 `SQLite` 保存结构化元数据。

建议表：

1. `papers`
   - `paper_id`
   - `title`
   - `authors`
   - `year`
   - `file_path`

2. `paragraphs`
   - `paragraph_id`
   - `paper_id`
   - `page`
   - `section`
   - `text`

3. `terms`
   - `term_id`
   - `term_en`
   - `aliases_en`
   - `term_zh_optional`
   - `frequency`
   - `document_count`
   - `tfidf_score`
   - `topic_cluster`

4. `term_examples`
   - `term_id`
   - `paragraph_id`
   - `example_sentence`

### 6.2 文件产物

- `terms.csv`：便于查看和导出
- `terms.json`：便于程序读取
- `faiss.index`：向量索引
- `embeddings.npy`：原始向量备份

## 7. 模型与技术选型建议

### 7.1 OCR

- `PaddleOCR`

适用：

- 扫描版论文
- 图片型 PDF

### 7.2 统计分析

- `spaCy`
- `jieba`
- `scikit-learn`

适用：

- 词频
- `TF-IDF`
- n-gram
- 共现

### 7.3 embedding

- 首选：`bge-m3`
- 备选：`multilingual-e5-base`

适用：

- 中文查英文
- 术语相似度
- 术语聚类

### 7.4 大模型

- `Qwen3 8B`

适用：

- 术语归并辅助
- 缩写和全称判断
- 中文解释生成
- 检索结果解释

不适用：

- 大批量全文向量化主流程
- 词频与统计计算
- OCR 主任务

## 8. 针对本机配置的可行性评估

已知设备情况：

- CPU：`i7-12700KF`
- RAM：`32GB`
- GPU：`RTX 4060`

结论：

1. `PaddleOCR` 可本地运行，适合扫描版 PDF。
2. `spaCy/jieba/sklearn` 的统计流程可稳定运行。
3. `bge-m3` 可用于中等规模术语向量化和检索。
4. `Qwen3 8B` 适合做辅助归并和解释，不适合承担主计算链路。
5. 离线构建阶段耗时会明显高于检索阶段，这是正常设计。

建议运行策略：

- 构建阶段离线批处理
- 检索阶段实时响应

## 9. 打包方案

推荐技术：

- 开发语言：`Python`
- GUI：`PySide6`
- 打包工具：`PyInstaller`

打包目标：

1. `builder.exe`
2. `query.exe`

打包时需一并处理：

- 模型路径配置
- `FAISS` 动态库
- `PaddleOCR` 依赖
- 本地配置文件

配置文件建议：

```yaml
paths:
  papers_dir: data/papers
  glossary_dir: data/glossary
  index_dir: data/index
models:
  ocr: models/paddleocr
  embedding: models/embedding/bge-m3
  llm: models/qwen3
retrieval:
  top_k: 5
  enable_llm_rerank: true
```

本机环境可按实际安装位置配置：

- OCR Python 入口：`<ocr-venv>/Scripts/python.exe`
- OCR 推荐启动方式：`<ocr-venv>/Scripts/python.exe run.py doc_parser -i 输入文件 --save_path ./output`
- OCR 直接可执行入口：`<ocr-venv>/Scripts/paddleocr.exe`
- 说明：优先通过 `run.py` 启动，可绕过 Baidu CDN 的 SSL 证书问题。
- Ollama 可执行路径：`ollama`（需加入系统 PATH）
- Qwen3 8B 调用方式：`ollama run qwen3:8b`
- 模型目录由 Ollama 管理；无需将模型文件纳入仓库。

## 10. 最小可落地版本

建议先做 MVP，再逐步增强。

### MVP 范围

1. PDF 文本提取
2. OCR 支持
3. 基础清洗
4. 词频与 `TF-IDF`
5. 英文术语表导出
6. `bge-m3 + FAISS` 中文检索英文
7. 本地 `query.exe`

### 第二阶段增强

1. `Qwen3 8B` 术语归并
2. 中文释义生成
3. 更强的章节识别
4. 多结果解释与导出
5. 术语主题聚类

## 11. 最终建议

最合理的落地路线是：

```text
PaddleOCR / PyMuPDF
-> 规则清洗
-> spaCy / jieba / scikit-learn
-> 术语抽取与归并
-> bge-m3 向量化
-> FAISS 检索
-> Qwen3 8B 解释增强
-> query.exe 本地检索程序
```

这套方案的关键原则是：

1. OCR、统计、检索、大模型各司其职。
2. 重任务前置到离线构建阶段。
3. 最终检索程序保持轻量、快速、可执行。
4. 中文到英文术语映射依赖多语言 embedding，而不是关键词硬匹配。
