import json
import os
from pathlib import Path
from typing import Any, Dict
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

BASE_DIR = Path(__file__).parent

# Directories for processed data
DATA_PDF_DIR = BASE_DIR / "data_pdf"
DATA_MARKDOWN_DIR = BASE_DIR / "data_markdown"
DATA_IMAGES_DIR = BASE_DIR / "data_images"
INDEX_DIR = BASE_DIR / "indexes"

for _d in (DATA_PDF_DIR, DATA_MARKDOWN_DIR, DATA_IMAGES_DIR, INDEX_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _load_mineru_config() -> Dict[str, Any]:
    """
    Load MinerU config from magic-pdf-online.json if present.

    Expected structure (example):
    {
      "use-online-api": false,  # Set to false to use local MinerU
      "api-key": "...",
      "api-endpoint": "https://api.mineru.ai/v2/pdf2md",
      "ocr-language": "ch",
      "timeout": 600
    }
    """
    cfg_path = BASE_DIR / "magic-pdf-online.json"
    if not cfg_path.exists():
        return {}

    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        # Fallback silently to env vars if JSON is invalid
        return {}

    return data


_mineru_json_cfg = _load_mineru_config()


# --- MinerU settings (you need to fill in your own info) ---
# Priority: magic-pdf-online.json  >  environment variables  >  hard-coded default
USE_MINERU_ONLINE = _mineru_json_cfg.get("use-online-api", os.getenv("USE_MINERU_ONLINE", "false").lower() == "true")

MINERU_API_URL = _mineru_json_cfg.get(
    "api-endpoint", os.getenv("MINERU_API_URL", "https://YOUR_MINERU_ENDPOINT")
)
MINERU_API_KEY = _mineru_json_cfg.get("api-key", os.getenv("MINERU_API_KEY", ""))

# Optional: OCR language & timeout for MinerU
MINERU_OCR_LANGUAGE = _mineru_json_cfg.get(
    "ocr-language", os.getenv("MINERU_OCR_LANGUAGE", "ch")
)
MINERU_TIMEOUT = int(_mineru_json_cfg.get("timeout", os.getenv("MINERU_TIMEOUT", "600")))


# --- Model settings: Online API or Local Models ---
# 可以独立配置每个组件使用本地模型还是在线API

# Embedding模型：true=本地模型, false=在线API
USE_LOCAL_EMBEDDING = os.getenv("USE_LOCAL_EMBEDDING", "true").lower() == "true"

# Rerank模型：true=本地模型, false=在线API
USE_LOCAL_RERANK = os.getenv("USE_LOCAL_RERANK", "true").lower() == "true"

# LLM模型：true=本地模型, false=在线API（默认使用在线API）
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "false").lower() == "true"

# 向后兼容：如果设置了USE_LOCAL_MODELS，则所有组件都使用本地模型
USE_LOCAL_MODELS = os.getenv("USE_LOCAL_MODELS", "false").lower() == "true"
if USE_LOCAL_MODELS:
    USE_LOCAL_EMBEDDING = True
    USE_LOCAL_RERANK = True
    USE_LOCAL_LLM = True

# --- LLM API Provider Settings ---
# Supported providers: "openai", "deepseek", "qwen" (DashScope)
LLM_API_PROVIDER = os.getenv("LLM_API_PROVIDER", "openai").lower()

# OpenAI API settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # gpt-4o-mini, gpt-4o, gpt-3.5-turbo

# DeepSeek API settings
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")  # deepseek-chat, deepseek-coder

# LLM temperature (for all online providers; recommended by scenario):
# - 0.0: 代码生成/数学解题
# - 1.0: 数据抽取/分析（本项目默认）
# - 1.3: 通用对话 / 翻译
# - 1.5: 创意写作/诗歌创作
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "1.0"))

# Qwen/DashScope API settings (backward compatibility)
QWEN_API_BASE = os.getenv("QWEN_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_CHAT_MODEL = os.getenv("QWEN_CHAT_MODEL", "qwen-turbo")

# Embedding model name (for online API, if not using local)
QWEN_EMBED_MODEL = os.getenv("QWEN_EMBED_MODEL", "text-embedding-v2")

# --- Local model settings (when USE_LOCAL_MODELS=true) ---
# Local embedding model (sentence-transformers compatible or local path)
# Examples: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (multilingual)
#           "sentence-transformers/all-MiniLM-L6-v2" (English)
#           "shibing624/text2vec-base-chinese" (Chinese)
#           "/autodl-pub/data/models/Qwen3-Embedding-4B" (local path on data disk)
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "/autodl-pub/data/models/Qwen3-Embedding-4B")

# Local LLM model (HuggingFace compatible or local path)
# Examples: "Qwen/Qwen2-0.5B-Instruct" (small, fast)
#           "Qwen/Qwen2-1.5B-Instruct"
#           "Qwen/Qwen2-7B-Instruct" (larger, better quality, requires more GPU memory)
#           "/autodl-pub/data/models/Qwen3-Reranker-4B" (local path on data disk)
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "/autodl-pub/data/models/Qwen3-Reranker-4B")


# Retrieval / chunking hyper-parameters
CHUNK_SIZE = 800           # characters per chunk (after semantic split)
CHUNK_OVERLAP = 200        # overlap between chunks
TOP_K_DOCS = 8             # how many chunks to retrieve
MAX_REWRITE_ROUNDS = 3     # max multi-round query rewrite loops

# --- PaddleOCR settings ---
# OCR language: 'ch' for Chinese, 'en' for English, 'ch+en' for both
PADDLE_OCR_LANG = os.getenv("PADDLE_OCR_LANG", "ch+en")
# Whether to use GPU for OCR (requires paddlepaddle-gpu)
PADDLE_OCR_USE_GPU = os.getenv("PADDLE_OCR_USE_GPU", "false").lower() == "true"
# Whether to enable OCR processing for extracted images
ENABLE_OCR = os.getenv("ENABLE_OCR", "true").lower() == "true"

# --- HuggingFace settings (for model downloading) ---
# HuggingFace mirror endpoint (useful for users in China)
# Examples: https://hf-mirror.com (recommended for China)
HF_ENDPOINT = os.getenv("HF_ENDPOINT", "")
# HuggingFace cache directory (default to data disk if available)
HF_HOME = os.getenv("HF_HOME", "/autodl-pub/data/.cache/huggingface")
# ModelScope cache directory
MODELSCOPE_CACHE = os.getenv("MODELSCOPE_CACHE", "/autodl-pub/data/.cache/modelscope")


